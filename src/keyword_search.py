"""Low-level keyword and section search helpers for ResearchTable AI V2."""

from __future__ import annotations

import re
from typing import Any

from src.document_parser import split_into_paragraphs


def search_section_in_paper(
    sections: list[dict[str, Any]],
    section_query: str,
) -> list[dict[str, Any]]:
    """Retrieve matching paper sections by canonical name or heading text."""
    q = (section_query or "").strip().lower()
    if not q:
        return []
    matches: list[dict[str, Any]] = []
    for sec in sections:
        canon = sec.get("canonical_name", "").lower()
        name = sec.get("section_name", "").lower()
        if q == canon or q in canon or q in name:
            content = sec.get("content", "").strip()
            if content:
                matches.append(
                    {
                        "match_type": "Section Match",
                        "matched_section": sec.get("section_name") or sec.get("canonical_name"),
                        "page_number": int(sec.get("page_start", 1)),
                        "page_end": int(sec.get("page_end", sec.get("page_start", 1))),
                        "excerpt": content[:1800] + ("..." if len(content) > 1800 else ""),
                        "relevance_score": 100.0 if q == canon else 90.0,
                    }
                )
    return matches


def search_keyword_in_pages(
    pages: list[dict[str, Any]],
    keyword: str,
    sections: list[dict[str, Any]] | None = None,
    max_matches: int = 8,
) -> list[dict[str, Any]]:
    """Search literal keyword/phrase occurrences across page paragraphs with context."""
    q = (keyword or "").strip()
    if not q:
        return []

    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", q) if len(t) >= 2]
    phrase_re = re.compile(re.escape(q), re.I)
    matches: list[dict[str, Any]] = []

    def _section_for_page(page_num: int) -> str:
        if not sections:
            return "Document Body"
        for sec in sections:
            if int(sec.get("page_start", 1)) <= page_num <= int(sec.get("page_end", 1)):
                return sec.get("section_name") or sec.get("canonical_name") or "Document Body"
        return "Document Body"

    for page in pages:
        pnum = int(page.get("page_number", 1))
        text = page.get("text", "")
        if not text:
            continue
        for para in split_into_paragraphs(text, min_length=20):
            plower = para.lower()
            exact_hits = len(phrase_re.findall(para))
            token_hits = sum(1 for t in tokens if t in plower) if tokens else 0

            if exact_hits == 0 and (len(tokens) <= 1 or token_hits < len(tokens)):
                continue

            # Relevance score: exact phrase strongly prioritized
            score = min(99.0, 60.0 + exact_hits * 12.0 + (token_hits / max(len(tokens), 1)) * 15.0)
            if exact_hits == 0:
                score = min(75.0, 40.0 + (token_hits / max(len(tokens), 1)) * 30.0)

            matches.append(
                {
                    "match_type": "Keyword Match",
                    "matched_section": _section_for_page(pnum),
                    "page_number": pnum,
                    "page_end": pnum,
                    "excerpt": para[:1200] + ("..." if len(para) > 1200 else ""),
                    "relevance_score": round(score, 1),
                }
            )

    matches.sort(key=lambda m: (-m["relevance_score"], m["page_number"]))
    return matches[:max_matches]


def search_tables_for_keyword(
    tables: list[Any],
    keyword: str,
) -> list[Any]:
    """Return tables whose caption, ID, column headers, or cell values match the keyword."""
    q = (keyword or "").strip().lower()
    if not q:
        return []
    matched = []
    for tbl in tables:
        if q in (tbl.caption or "").lower() or q in (tbl.table_id or "").lower():
            matched.append(tbl)
            continue
        col_text = " ".join(str(c) for c in tbl.dataframe.columns).lower()
        if q in col_text:
            matched.append(tbl)
            continue
        # Check cell values
        found = False
        for row in tbl.dataframe.values.tolist():
            if any(q in str(cell).lower() for cell in row):
                found = True
                break
        if found:
            matched.append(tbl)
    return matched
