"""High-level paper collection manager for ResearchTable AI Version 2."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from src.comparative_summarizer import generate_combined_summary
from src.database import ResearchDatabase
from src.models import ExtractionConfig
from src.multi_pdf_processor import (
    BatchProgressCallback,
    process_multiple_papers,
    process_single_paper_to_db,
)
from src.search_engine import run_search


class PaperManager:
    """Facade coordinating SQLite storage, batch processing, search, and summarization."""

    def __init__(self, db_path: Optional[Path | str] = None) -> None:
        self.db = ResearchDatabase(db_path=db_path)

    def process_batch(
        self,
        files: list[tuple[str, bytes]],
        config: Optional[ExtractionConfig] = None,
        progress_callback: Optional[BatchProgressCallback] = None,
    ) -> list[dict[str, Any]]:
        outcomes = process_multiple_papers(self.db, files, config=config, progress_callback=progress_callback)
        if any(o["status"] == "completed" for o in outcomes):
            self.rebuild_combined_summary()
        return outcomes

    def reprocess_paper(self, paper_id: str, config: Optional[ExtractionConfig] = None) -> dict[str, Any]:
        paper = self.db.get_paper(paper_id)
        if not paper:
            return {"paper_id": paper_id, "status": "failed", "message": "Paper not found."}
        pdf_bytes = self.db.load_pdf_bytes(paper_id)
        if not pdf_bytes:
            return {
                "paper_id": paper_id,
                "status": "failed",
                "message": "Stored PDF bytes not found on disk. Please re-upload this paper.",
            }
        outcome = process_single_paper_to_db(
            self.db,
            filename=paper["filename"],
            pdf_bytes=pdf_bytes,
            config=config,
            force_reprocess=True,
            existing_paper_id=paper_id,
        )
        if outcome["status"] == "completed":
            self.rebuild_combined_summary()
        return outcome

    def remove_paper(self, paper_id: str) -> bool:
        deleted = self.db.delete_paper(paper_id)
        if deleted:
            self.rebuild_combined_summary()
        return deleted

    def list_papers(self) -> list[dict[str, Any]]:
        return self.db.list_papers()

    def get_stats(self) -> dict[str, int]:
        return self.db.get_stats()

    def search(
        self,
        query: str,
        mode: str = "both",
        paper_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        return run_search(self.db, query=query, mode=mode, paper_ids=paper_ids)

    def rebuild_combined_summary(self) -> dict[str, Any]:
        completed = [p for p in self.db.list_papers() if p.get("processing_status") == "completed"]
        bundles = []
        paper_ids = []
        for p in completed:
            pid = p["paper_id"]
            paper_ids.append(pid)
            bundles.append(
                {
                    "paper": p,
                    "summary": self.db.get_summary(pid) or {},
                    "pages": self.db.get_pages(pid),
                    "tables_count": len(self.db.get_tables(pid)),
                }
            )
        combined = generate_combined_summary(bundles)
        if paper_ids:
            self.db.save_combined_summary(paper_ids, combined)
        return combined

    def get_combined_summary(self) -> dict[str, Any]:
        latest = self.db.get_latest_combined_summary()
        if latest and latest.get("summary"):
            return latest["summary"]
        return self.rebuild_combined_summary()
