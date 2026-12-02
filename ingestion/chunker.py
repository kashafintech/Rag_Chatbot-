"""
Text chunking strategy.

Design choice (justified in DESIGN.md):
- Recursive character-based splitting with overlap.
- Target ~512 characters (~100-150 tokens) with 64-char overlap.
- Prefer splitting on paragraph / sentence boundaries when possible.
- Preserve page markers when present.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class Chunk:
    content: str
    chunk_index: int
    page_number: Optional[int] = None
    token_count: Optional[int] = None


def _estimate_tokens(text: str) -> int:
    # Rough approximation: 1 token ≈ 4 chars for English
    return max(1, len(text) // 4)


def _extract_page(text: str) -> tuple[str, Optional[int]]:
    """Pull leading [PAGE N] marker if present."""
    m = re.match(r"^\[PAGE\s+(\d+)\]\s*", text)
    if m:
        return text[m.end() :].lstrip(), int(m.group(1))
    return text, None


def chunk_text(
    text: str,
    chunk_size: int = 512,
    chunk_overlap: int = 64,
) -> List[Chunk]:
    """
    Split text into overlapping chunks.

    Strategy:
    1. Split on double newlines (paragraphs) first.
    2. If a paragraph is still too long, split on sentences.
    3. Fall back to hard character cuts with overlap.
    """
    if not text or not text.strip():
        return []

    # Normalize whitespace a bit
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    paragraphs = re.split(r"\n\s*\n", text)
    raw_pieces: List[tuple[str, Optional[int]]] = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        clean, page = _extract_page(para)
        if not clean:
            continue
        if len(clean) <= chunk_size:
            raw_pieces.append((clean, page))
        else:
            # Sentence-level split
            sentences = re.split(r"(?<=[.!?])\s+", clean)
            buf = ""
            for sent in sentences:
                if len(buf) + len(sent) + 1 <= chunk_size:
                    buf = (buf + " " + sent).strip()
                else:
                    if buf:
                        raw_pieces.append((buf, page))
                    if len(sent) > chunk_size:
                        # Hard split
                        for i in range(0, len(sent), chunk_size - chunk_overlap):
                            piece = sent[i : i + chunk_size]
                            if piece.strip():
                                raw_pieces.append((piece.strip(), page))
                        buf = ""
                    else:
                        buf = sent
            if buf:
                raw_pieces.append((buf, page))

    # Apply overlap between consecutive pieces when they are adjacent
    chunks: List[Chunk] = []
    for idx, (content, page) in enumerate(raw_pieces):
        chunks.append(
            Chunk(
                content=content,
                chunk_index=idx,
                page_number=page,
                token_count=_estimate_tokens(content),
            )
        )

    # Optional: re-merge very small trailing chunks
    if len(chunks) >= 2 and chunks[-1].token_count and chunks[-1].token_count < 20:
        prev = chunks[-2]
        merged = prev.content + " " + chunks[-1].content
        chunks[-2] = Chunk(
            content=merged,
            chunk_index=prev.chunk_index,
            page_number=prev.page_number,
            token_count=_estimate_tokens(merged),
        )
        chunks.pop()
        # Re-index
        for i, c in enumerate(chunks):
            c.chunk_index = i

    return chunks
