"""
Postgres + pgvector store (Supabase).

Uses the connection string from settings.
All SQL is parameterized.
"""
from __future__ import annotations

import json
import logging
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, Generator, List, Optional, Tuple
from uuid import UUID

import psycopg2
import psycopg2.extras
from psycopg2.extras import RealDictCursor, register_uuid

from config import get_settings
from ingestion.chunker import Chunk

logger = logging.getLogger(__name__)
register_uuid()
psycopg2.extras.register_uuid()


class VectorStore:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._conn_str = self.settings.database_url

    @contextmanager
    def _conn(self) -> Generator:
        conn = psycopg2.connect(self._conn_str, sslmode="require")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def health_check(self) -> bool:
        try:
            with self._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
                    cur.fetchone()
            return True
        except Exception as e:
            logger.error("DB health check failed: %s", e)
            return False

    def ensure_schema(self) -> None:
        """Idempotent schema bootstrap (safe to call on startup)."""
        from pathlib import Path

        sql_path = Path(__file__).resolve().parent.parent / "scripts" / "schema.sql"
        if not sql_path.exists():
            logger.warning("schema.sql not found, skipping ensure_schema")
            return
        sql = sql_path.read_text()
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql)
        logger.info("Schema ensured")

    # ---------- Documents ----------

    def get_document_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT id, filename, file_type, file_hash, num_chunks, uploaded_at, size_bytes "
                    "FROM documents WHERE file_hash = %s",
                    (file_hash,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    def insert_document(
        self,
        filename: str,
        file_type: str,
        file_hash: str,
        size_bytes: int,
        num_chunks: int,
        metadata: Optional[Dict] = None,
    ) -> str:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO documents (filename, file_type, file_hash, size_bytes, num_chunks, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    RETURNING id
                    """,
                    (
                        filename,
                        file_type,
                        file_hash,
                        size_bytes,
                        num_chunks,
                        json.dumps(metadata or {}),
                    ),
                )
                doc_id = str(cur.fetchone()[0])
        return doc_id

    def list_documents(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT id, filename, file_type, file_hash, num_chunks, uploaded_at, size_bytes
                    FROM documents
                    ORDER BY uploaded_at DESC
                    """
                )
                return [dict(r) for r in cur.fetchall()]

    def delete_document(self, document_id: str) -> bool:
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DELETE FROM documents WHERE id = %s RETURNING id", (document_id,))
                return cur.fetchone() is not None

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    "SELECT id, filename, file_type, file_hash, num_chunks, uploaded_at, size_bytes "
                    "FROM documents WHERE id = %s",
                    (document_id,),
                )
                row = cur.fetchone()
                return dict(row) if row else None

    # ---------- Chunks ----------

    def insert_chunks(
        self,
        document_id: str,
        chunks: List[Chunk],
        embeddings: List[List[float]],
    ) -> int:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")

        with self._conn() as conn:
            with conn.cursor() as cur:
                for ch, emb in zip(chunks, embeddings):
                    # pgvector accepts string representation '[1,2,3]'
                    emb_str = "[" + ",".join(f"{x:.8f}" for x in emb) + "]"
                    cur.execute(
                        """
                        INSERT INTO chunks
                            (document_id, chunk_index, content, page_number, token_count, embedding, metadata)
                        VALUES (%s, %s, %s, %s, %s, %s::vector, %s)
                        ON CONFLICT (document_id, chunk_index) DO NOTHING
                        """,
                        (
                            document_id,
                            ch.chunk_index,
                            ch.content,
                            ch.page_number,
                            ch.token_count,
                            emb_str,
                            json.dumps({}),
                        ),
                    )
        return len(chunks)

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        threshold: float = 0.0,
    ) -> List[Dict[str, Any]]:
        emb_str = "[" + ",".join(f"{x:.8f}" for x in query_embedding) + "]"
        with self._conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT * FROM match_chunks(%s::vector, %s, %s)
                    """,
                    (emb_str, top_k, threshold),
                )
                rows = cur.fetchall()
                return [dict(r) for r in rows]

    def get_all_chunk_texts(self) -> List[Tuple[str, str, str]]:
        """Return (chunk_id, document_id, content) for BM25 corpus building."""
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT id, document_id, content FROM chunks")
                return [(str(r[0]), str(r[1]), r[2]) for r in cur.fetchall()]

    def get_chunks_by_ids(self, chunk_ids: List[str]) -> List[Dict[str, Any]]:
        if not chunk_ids:
            return []
        with self._conn() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute(
                    """
                    SELECT c.id, c.document_id, c.content, c.page_number, c.chunk_index, d.filename
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.id = ANY(%s::uuid[])
                    """,
                    (chunk_ids,),
                )
                return [dict(r) for r in cur.fetchall()]
