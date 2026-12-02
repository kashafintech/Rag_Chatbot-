"""
Document loaders for PDF and DOCX (mandatory file types).
Returns plain text + optional page markers.
"""
from __future__ import annotations

import hashlib
import io
import logging
from pathlib import Path
from typing import List, Optional, Tuple

from pypdf import PdfReader
from docx import Document as DocxDocument

logger = logging.getLogger(__name__)

SUPPORTED_TYPES = {".pdf", ".docx", ".txt", ".md"}


def compute_file_hash(data: bytes) -> str:
    """SHA-256 hex digest used for duplicate detection."""
    return hashlib.sha256(data).hexdigest()


def _load_pdf(data: bytes) -> Tuple[str, List[Optional[int]]]:
    """Extract text page by page. Returns full text and per-character page map (approx)."""
    reader = PdfReader(io.BytesIO(data))
    pages_text: List[str] = []
    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            logger.warning("Failed to extract page %s: %s", i, e)
            text = ""
        pages_text.append(text)
    # Build a simple page-aware string with markers we can strip later if needed
    full = "\n\n".join(f"[PAGE {i+1}]\n{t}" for i, t in enumerate(pages_text) if t.strip())
    return full, list(range(1, len(pages_text) + 1))


def _load_docx(data: bytes) -> Tuple[str, List[Optional[int]]]:
    doc = DocxDocument(io.BytesIO(data))
    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    full = "\n\n".join(paragraphs)
    return full, [None]


def _load_plain(data: bytes) -> Tuple[str, List[Optional[int]]]:
    text = data.decode("utf-8", errors="replace")
    return text, [None]


def load_document(
    data: bytes,
    filename: str,
) -> Tuple[str, str, List[Optional[int]]]:
    """
    Load a document into plain text.

    Returns:
        text, file_type, page_hints
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: {sorted(SUPPORTED_TYPES)}")

    if not data or len(data) == 0:
        raise ValueError("Empty file")

    if suffix == ".pdf":
        text, pages = _load_pdf(data)
        file_type = "pdf"
    elif suffix == ".docx":
        text, pages = _load_docx(data)
        file_type = "docx"
    else:
        text, pages = _load_plain(data)
        file_type = suffix.lstrip(".")

    if not text or not text.strip():
        raise ValueError("No extractable text found in document (scanned/empty PDF?)")

    return text.strip(), file_type, pages
