"""Extract bibliographic metadata (title, authors, year, DOI, keywords) from a PDF."""

from __future__ import annotations

import re
from typing import Any

_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
_KEYWORDS_RE = re.compile(
    r"(?im)^\s*(?:keywords|key\s*words|index\s*terms)\s*[:\-–—]\s*(.+)$"
)


def extract_paper_metadata(
    pdf_metadata: dict[str, Any] | None,
    pages: list[dict[str, Any]],
    filename: str = "",
) -> dict[str, str]:
    """Identify title, authors, publication year, DOI, and keywords without inventing data."""
    meta = pdf_metadata or {}
    first_page_text = pages[0].get("text", "") if pages else ""
    lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]

    # Title
    title = str(meta.get("title") or "").strip()
    if not title or len(title) < 4 or title.lower().startswith("microsoft word"):
        title = ""
        for ln in lines[:12]:
            lower = ln.lower()
            if (
                len(ln) >= 12
                and len(ln) <= 220
                and not lower.startswith(("abstract", "doi", "http", "journal", "proceedings", "volume"))
                and not _DOI_RE.search(ln)
            ):
                title = ln
                break
    if not title and filename:
        title = filename.rsplit(".", 1)[0].replace("_", " ").replace("-", " ").strip()

    # Authors
    authors = str(meta.get("author") or "").strip()
    if not authors:
        # Look briefly at lines right after the detected title before Abstract
        for ln in lines[1:10]:
            lower = ln.lower()
            if lower.startswith(("abstract", "keywords", "1.", "introduction")):
                break
            if "," in ln and 5 <= len(ln) <= 180 and not any(
                tok in lower for tok in ("university", "department", "institute", "@", "http")
            ):
                authors = ln
                break

    # Publication year
    year = ""
    creation_date = str(meta.get("creationDate") or meta.get("modDate") or "")
    ym = _YEAR_RE.search(creation_date)
    if ym:
        year = ym.group(1)
    if not year:
        ym = _YEAR_RE.search(first_page_text[:1500])
        if ym:
            year = ym.group(1)

    # DOI
    doi = ""
    dm = _DOI_RE.search(first_page_text)
    if dm:
        doi = dm.group(1).rstrip(".,;)")

    # Keywords
    keywords = str(meta.get("keywords") or "").strip()
    if not keywords:
        km = _KEYWORDS_RE.search(first_page_text)
        if km:
            keywords = km.group(1).strip()

    return {
        "title": title or "Untitled Paper",
        "authors": authors or "Not identified",
        "publication_year": year or "Not identified",
        "doi": doi or "Not identified",
        "keywords": keywords or "",
    }
