"""High-level multi-paper search engine for ResearchTable AI V2.

Distinguishes between:
  - 'section': retrieving the identified document section (e.g. Results section)
  - 'literal': searching literal keyword/phrase occurrences in paragraphs & tables
  - 'both': returning matching sections first, then literal paragraph/table matches
"""

from __future__ import annotations

from typing import Any

from src.database import ResearchDatabase
from src.keyword_search import (
    search_keyword_in_pages,
    search_section_in_paper,
    search_tables_for_keyword,
)


def run_search(
    db: ResearchDatabase,
    query: str,
    mode: str = "both",
    paper_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Search across all or selected papers in the SQLite collection."""
    cleaned = (query or "").strip()
    if not cleaned:
        return {"query": "", "mode": mode, "total_matches": 0, "results": []}

    all_papers = db.list_papers()
    if paper_ids is not None:
        selected = set(paper_ids)
        papers = [p for p in all_papers if p["paper_id"] in selected]
    else:
        papers = all_papers

    grouped_results: list[dict[str, Any]] = []
    total_matches = 0

    for paper in papers:
        if paper.get("processing_status") != "completed":
            continue
        pid = paper["paper_id"]
        pages = db.get_pages(pid)
        sections = db.get_sections(pid)
        tables = db.get_tables(pid)

        hits: list[dict[str, Any]] = []
        if mode in ("section", "both"):
            hits.extend(search_section_in_paper(sections, cleaned))
        if mode in ("literal", "both"):
            hits.extend(search_keyword_in_pages(pages, cleaned, sections=sections))

        relevant_tables = search_tables_for_keyword(tables, cleaned)

        if hits or relevant_tables:
            total_matches += len(hits) + len(relevant_tables)
            grouped_results.append(
                {
                    "paper_id": pid,
                    "title": paper.get("title") or paper.get("filename", "Untitled"),
                    "filename": paper.get("filename", ""),
                    "keyword": cleaned,
                    "matches": hits,
                    "tables": relevant_tables,
                }
            )

    return {
        "query": cleaned,
        "mode": mode,
        "total_matches": total_matches,
        "results": grouped_results,
    }
