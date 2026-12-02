"""
Embedding providers.

Default: local fastembed (all-MiniLM-L6-v2, 384-dim) — free, offline, good quality.
Optional: OpenAI text-embedding-3-small when EMBEDDING_PROVIDER=openai.
"""
from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from config import get_settings

logger = logging.getLogger(__name__)


class Embedder:
    def __init__(self) -> None:
        self.settings = get_settings()
        self._local_model = None
        self._openai_client = None

        if self.settings.embedding_provider == "openai":
            self._init_openai()
        else:
            self._init_local()

    def _init_local(self) -> None:
        try:
            from fastembed import TextEmbedding

            logger.info("Loading local embedding model: %s", self.settings.local_embedding_model)
            self._local_model = TextEmbedding(model_name=self.settings.local_embedding_model)
            logger.info("Local embedder ready (dim=%s)", self.settings.embedding_dim)
        except Exception as e:
            logger.error("Failed to load fastembed: %s", e)
            raise RuntimeError(
                "Local embeddings unavailable. Install fastembed or set EMBEDDING_PROVIDER=openai"
            ) from e

    def _init_openai(self) -> None:
        from openai import OpenAI

        if not self.settings.openai_api_key:
            raise RuntimeError("OPENAI_API_KEY required when EMBEDDING_PROVIDER=openai")
        self._openai_client = OpenAI(api_key=self.settings.openai_api_key)
        # OpenAI text-embedding-3-small is 1536-dim; we keep config.embedding_dim for local
        logger.info("OpenAI embedder ready: %s", self.settings.openai_embedding_model)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        if self.settings.embedding_provider == "openai":
            return self._embed_openai(texts)
        return self._embed_local(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.embed_documents([text])[0]

    def _embed_local(self, texts: List[str]) -> List[List[float]]:
        # fastembed returns a generator of numpy arrays
        embeddings = list(self._local_model.embed(texts))
        return [e.tolist() if isinstance(e, np.ndarray) else list(e) for e in embeddings]

    def _embed_openai(self, texts: List[str]) -> List[List[float]]:
        # Batch in chunks of 100
        out: List[List[float]] = []
        batch_size = 100
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            # Force 384 dims so vectors match schema.sql (vector(384))
            # and stay compatible with local MiniLM when switching providers.
            resp = self._openai_client.embeddings.create(
                model=self.settings.openai_embedding_model,
                input=batch,
                dimensions=self.settings.embedding_dim,
            )
            # Preserve order
            sorted_data = sorted(resp.data, key=lambda x: x.index)
            out.extend([d.embedding for d in sorted_data])
        return out
