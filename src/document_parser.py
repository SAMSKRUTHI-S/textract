"""Page-by-page PDF text parser for ResearchTable AI Version 2."""

from __future__ import annotations

import re
from typing import Any

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24
except ImportError:  # pragma: no cover
    import fitz  # type: ignore


def extract_document_pages(pdf_bytes: bytes) -> list[dict[str, Any]]:
    """Extract clean text page-by-page from PDF bytes preserving page numbers."""
    pages: list[dict[str, Any]] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            raw_text = page.get_text("text") or ""
            # Normalize excessive blank lines while preserving paragraph breaks
            text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
            text = re.sub(r"[ \t]+", " ", text)
            text = re.sub(r"\n{3,}", "\n\n", text).strip()
            words = text.split()
            word_count = len(words)
            is_scanned = word_count < 25 and len(page.get_images(full=True)) > 0
            pages.append(
                {
                    "page_number": idx + 1,
                    "text": text,
                    "word_count": word_count,
                    "is_scanned": is_scanned,
                }
            )
    finally:
        doc.close()
    return pages


def split_into_paragraphs(text: str, min_length: int = 25) -> list[str]:
    """Split page or section text into meaningful paragraphs."""
    if not text:
        return []
    blocks = re.split(r"\n\s*\n", text)
    paragraphs: list[str] = []
    for block in blocks:
        cleaned = re.sub(r"\s+", " ", block).strip()
        if len(cleaned) >= min_length:
            paragraphs.append(cleaned)
    if not paragraphs and text.strip():
        cleaned = re.sub(r"\s+", " ", text).strip()
        if cleaned:
            paragraphs.append(cleaned)
    return paragraphs
