-- Run this in the Supabase SQL Editor (or via psql) once.
-- Enables pgvector and creates the tables used by the RAG service.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- Documents metadata
CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    filename        TEXT NOT NULL,
    file_type       TEXT NOT NULL,
    file_hash       TEXT NOT NULL UNIQUE,          -- SHA-256 for duplicate detection
    size_bytes      BIGINT,
    num_chunks      INTEGER NOT NULL DEFAULT 0,
    uploaded_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata        JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(file_hash);
CREATE INDEX IF NOT EXISTS idx_documents_uploaded ON documents(uploaded_at DESC);

-- Chunks with embeddings (384-dim for all-MiniLM-L6-v2)
CREATE TABLE IF NOT EXISTS chunks (
    id              UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    document_id     UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    content         TEXT NOT NULL,
    page_number     INTEGER,
    token_count     INTEGER,
    embedding       vector(384),
    metadata        JSONB DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE(document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);

-- HNSW index for fast approximate nearest-neighbor search
-- (created after some data exists is also fine; run once)
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);

-- Optional: simple rate-limit / request log (bonus observability)
CREATE TABLE IF NOT EXISTS request_logs (
    id              BIGSERIAL PRIMARY KEY,
    endpoint        TEXT,
    latency_ms      REAL,
    status_code     INTEGER,
    error           TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Helper function for cosine similarity search
CREATE OR REPLACE FUNCTION match_chunks(
    query_embedding vector(384),
    match_count     INT DEFAULT 5,
    match_threshold FLOAT DEFAULT 0.0
)
RETURNS TABLE (
    id              UUID,
    document_id     UUID,
    content         TEXT,
    page_number     INTEGER,
    chunk_index     INTEGER,
    filename        TEXT,
    similarity      FLOAT
)
LANGUAGE sql STABLE
AS $$
    SELECT
        c.id,
        c.document_id,
        c.content,
        c.page_number,
        c.chunk_index,
        d.filename,
        1 - (c.embedding <=> query_embedding) AS similarity
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.embedding IS NOT NULL
      AND 1 - (c.embedding <=> query_embedding) >= match_threshold
    ORDER BY c.embedding <=> query_embedding
    LIMIT match_count;
$$;
