"""
Hybrid retrieval: dense (pgvector cosine) + sparse (BM25).

Final score = alpha * dense_score + (1 - alpha) * bm25_score (both normalized).
"""
from __future__ import annotations

import logging
import re
from typing import Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from config import get_settings
from ingestion.embedder import Embedder
from retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HybridRetriever:
    def __init__(self, store: VectorStore, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self.settings = get_settings()
        self._bm25: Optional[BM25Okapi] = None
        self._bm25_ids: List[str] = []  # chunk ids aligned with corpus
        self._bm25_meta: List[Dict] = []

    def rebuild_bm25(self) -> None:
        rows = self.store.get_all_chunk_texts()
        if not rows:
            self._bm25 = None
            self._bm25_ids = []
            self._bm25_meta = []
            return
        corpus = [_tokenize(content) for _, _, content in rows]
        self._bm25 = BM25Okapi(corpus)
        self._bm25_ids = [cid for cid, _, _ in rows]
        self._bm25_meta = [{"document_id": did, "content": content} for _, did, content in rows]
        logger.info("BM25 index rebuilt with %d chunks", len(self._bm25_ids))

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        alpha: Optional[float] = None,
    ) -> List[Dict]:
        top_k = top_k or self.settings.top_k
        threshold = threshold if threshold is not None else self.settings.similarity_threshold
        alpha = alpha if alpha is not None else self.settings.hybrid_alpha

        # Dense
        q_emb = self.embedder.embed_query(query)
        dense_hits = self.store.similarity_search(q_emb, top_k=top_k * 2, threshold=0.0)

        dense_scores: Dict[str, float] = {}
        dense_data: Dict[str, Dict] = {}
        for h in dense_hits:
            cid = str(h["id"])
            dense_scores[cid] = float(h["similarity"])
            dense_data[cid] = h

        # Sparse
        bm25_scores: Dict[str, float] = {}
        if self._bm25 is not None and self._bm25_ids:
            tokens = _tokenize(query)
            raw = self._bm25.get_scores(tokens)
            # Normalize BM25 to [0, 1]
            max_s = float(max(raw)) if len(raw) else 1.0
            if max_s <= 0:
                max_s = 1.0
            for i, score in enumerate(raw):
                if score > 0:
                    bm25_scores[self._bm25_ids[i]] = float(score) / max_s

        # Fuse
        all_ids = set(dense_scores) | set(bm25_scores)
        fused: List[Tuple[str, float]] = []
        for cid in all_ids:
            d = dense_scores.get(cid, 0.0)
            b = bm25_scores.get(cid, 0.0)
            score = alpha * d + (1.0 - alpha) * b
            if score >= threshold:
                fused.append((cid, score))

        fused.sort(key=lambda x: x[1], reverse=True)
        fused = fused[:top_k]

        results: List[Dict] = []
        for cid, score in fused:
            if cid in dense_data:
                item = dict(dense_data[cid])
                item["score"] = score
                item["dense_score"] = dense_scores.get(cid, 0.0)
                item["bm25_score"] = bm25_scores.get(cid, 0.0)
                results.append(item)
            else:
                # Only in BM25 – fetch metadata
                meta = next((m for i, m in enumerate(self._bm25_meta) if self._bm25_ids[i] == cid), None)
                if meta:
                    results.append(
                        {
                            "id": cid,
                            "document_id": meta["document_id"],
                            "content": meta["content"],
                            "page_number": None,
                            "chunk_index": None,
                            "filename": "unknown",
                            "score": score,
                            "dense_score": 0.0,
                            "bm25_score": bm25_scores.get(cid, 0.0),
                        }
                    )
        return results
