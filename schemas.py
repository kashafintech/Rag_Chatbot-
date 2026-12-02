"""
Pydantic request / response models for the API.
"""
from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, Field, HttpUrl


# ---------- Documents ----------

class DocumentMeta(BaseModel):
    id: str
    filename: str
    file_type: str
    file_hash: str
    num_chunks: int
    uploaded_at: datetime
    size_bytes: Optional[int] = None


class DocumentListResponse(BaseModel):
    documents: List[DocumentMeta]
    total: int


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    num_chunks: int
    message: str
    already_existed: bool = False


class DeleteResponse(BaseModel):
    document_id: str
    deleted: bool
    message: str


# ---------- Query / Answer ----------

class Citation(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page: Optional[int] = None
    text: str
    score: float = Field(..., description="Similarity / relevance score")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)
    top_k: Optional[int] = Field(None, ge=1, le=20)
    similarity_threshold: Optional[float] = Field(None, ge=0.0, le=1.0)


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieved_count: int
    refused: bool = False
    refusal_reason: Optional[str] = None
    latency_ms: Optional[float] = None


# ---------- Health / Meta ----------

class HealthResponse(BaseModel):
    status: str
    database: str
    embedding_provider: str
    llm_configured: bool
    version: str = "1.0.0"


class ErrorResponse(BaseModel):
    detail: str
    code: Optional[str] = None
