"""
Production RAG Service – FastAPI application.

Endpoints:
  POST /documents/upload
  GET  /documents
  GET  /documents/{id}
  DELETE /documents/{id}
  POST /query
  GET  /health
  GET  / (serves frontend)
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from config import get_settings
from generation.answer import AnswerGenerator
from guardrails.checks import GuardrailChecker
from ingestion.chunker import chunk_text
from ingestion.embedder import Embedder
from ingestion.loader import compute_file_hash, load_document
from retrieval.hybrid import HybridRetriever
from retrieval.vector_store import VectorStore
from schemas import (
    DeleteResponse,
    DocumentListResponse,
    DocumentMeta,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    UploadResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("rag")

settings = get_settings()

# Global components (initialized in lifespan)
store: Optional[VectorStore] = None
embedder: Optional[Embedder] = None
retriever: Optional[HybridRetriever] = None
generator: Optional[AnswerGenerator] = None
guard: GuardrailChecker = GuardrailChecker()


def require_api_key(x_api_key: str | None) -> None:
    """If API_KEY is configured, require matching X-API-Key header on write routes."""
    expected = settings.api_key
    if not expected:
        return
    if not x_api_key or x_api_key != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header",
        )



def ensure_components() -> None:
    """Lazy init for serverless (Vercel) and normal startup."""
    global store, embedder, retriever, generator
    if store is not None:
        return
    logger.info("Initializing RAG components…")
    store = VectorStore()
    try:
        store.ensure_schema()
    except Exception as e:
        logger.warning("Could not ensure schema (run scripts/schema.sql manually): %s", e)

    embedder = Embedder()
    retriever = HybridRetriever(store, embedder)
    try:
        retriever.rebuild_bm25()
    except Exception as e:
        logger.warning("BM25 rebuild skipped: %s", e)

    generator = AnswerGenerator()
    logger.info(
        "Ready. embedding=%s llm_configured=%s",
        settings.embedding_provider,
        settings.has_llm_key,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    ensure_components()
    yield
    logger.info("Shutting down")


app = FastAPI(
    title="Production RAG Service",
    description="Portfolio RAG API – upload documents, ask grounded questions with citations.",
    version="1.0.0",
    lifespan=lifespan,
)

# credentials + "*" is invalid in browsers; disable credentials when open CORS is used
_cors_origins = settings.cors_origin_list
_cors_credentials = _cors_origins != ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_credentials,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).parent / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")


# ---------- Routes ----------

@app.get("/", include_in_schema=False)
async def root():
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        return FileResponse(index)
    return {"message": "RAG API is running. See /docs"}


@app.get("/health", response_model=HealthResponse)
async def health():
    ensure_components()
    db_ok = store.health_check() if store else False
    return HealthResponse(
        status="ok" if db_ok else "degraded",
        database="connected" if db_ok else "unreachable",
        embedding_provider=settings.embedding_provider,
        llm_configured=settings.has_llm_key,
    )


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    responses={
        400: {"description": "Bad request / empty or unsupported file"},
        409: {"description": "Duplicate document"},
        415: {"description": "Unsupported media type"},
    },
)
async def upload_document(
    file: UploadFile = File(...),
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    require_api_key(x_api_key)
    ensure_components()
    data = await file.read()
    filename = file.filename or "upload.bin"

    ok, err = guard.check_upload(filename, len(data), file.content_type)
    if not ok:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err)

    try:
        text, file_type, _ = load_document(data, filename)
    except ValueError as e:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))

    file_hash = compute_file_hash(data)
    existing = store.get_document_by_hash(file_hash)
    if existing:
        return UploadResponse(
            document_id=str(existing["id"]),
            filename=existing["filename"],
            num_chunks=existing["num_chunks"],
            message="Document already exists (duplicate detected by content hash)",
            already_existed=True,
        )

    chunks = chunk_text(
        text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    if not chunks:
        raise HTTPException(status_code=400, detail="No chunks produced from document")

    embeddings = embedder.embed_documents([c.content for c in chunks])

    doc_id = store.insert_document(
        filename=filename,
        file_type=file_type,
        file_hash=file_hash,
        size_bytes=len(data),
        num_chunks=len(chunks),
    )
    store.insert_chunks(doc_id, chunks, embeddings)
    retriever.rebuild_bm25()

    return UploadResponse(
        document_id=doc_id,
        filename=filename,
        num_chunks=len(chunks),
        message="Document ingested successfully",
        already_existed=False,
    )


@app.get("/documents", response_model=DocumentListResponse)
async def list_documents():
    ensure_components()
    docs = store.list_documents()
    items = [
        DocumentMeta(
            id=str(d["id"]),
            filename=d["filename"],
            file_type=d["file_type"],
            file_hash=d["file_hash"],
            num_chunks=d["num_chunks"],
            uploaded_at=d["uploaded_at"],
            size_bytes=d.get("size_bytes"),
        )
        for d in docs
    ]
    return DocumentListResponse(documents=items, total=len(items))


@app.get("/documents/{document_id}", response_model=DocumentMeta)
async def get_document(document_id: str):
    ensure_components()
    d = store.get_document(document_id)
    if not d:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    return DocumentMeta(
        id=str(d["id"]),
        filename=d["filename"],
        file_type=d["file_type"],
        file_hash=d["file_hash"],
        num_chunks=d["num_chunks"],
        uploaded_at=d["uploaded_at"],
        size_bytes=d.get("size_bytes"),
    )


@app.delete("/documents/{document_id}", response_model=DeleteResponse)
async def delete_document(
    document_id: str,
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
):
    require_api_key(x_api_key)
    ensure_components()
    deleted = store.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found")
    retriever.rebuild_bm25()
    return DeleteResponse(
        document_id=document_id,
        deleted=True,
        message="Document and its chunks deleted",
    )


@app.post(
    "/query",
    response_model=QueryResponse,
    responses={
        400: {"description": "Invalid question / guardrail triggered"},
        503: {"description": "LLM or DB unavailable"},
    },
)
async def query(req: QueryRequest):
    ensure_components()
    ok, err = guard.check_question(req.question)
    if not ok:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=err)

    try:
        hits = retriever.retrieve(
            req.question,
            top_k=req.top_k,
            threshold=req.similarity_threshold,
        )
    except Exception as e:
        logger.exception("Retrieval failed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Retrieval backend error: {type(e).__name__}",
        )

    result = generator.generate(req.question, hits)
    result.answer = guard.sanitize_output(result.answer)
    return result


# Custom exception handlers for consistent error shape
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "code": status.HTTPStatus(exc.status_code).phrase},
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=False,
    )
