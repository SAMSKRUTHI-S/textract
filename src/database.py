"""SQLite persistence layer for ResearchTable AI Version 2.

Stores paper metadata, extracted page text, detected sections, extracted tables,
individual summaries, and combined multi-paper summaries so processed papers
survive application restarts without needing to be re-extracted.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.models import ExtractedTable

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "researchtable_v2.db"
DEFAULT_PDF_DIR = Path(__file__).resolve().parent.parent / "data" / "pdfs"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ResearchDatabase:
    """Thread-safe lightweight SQLite wrapper for managing multiple research papers."""

    def __init__(self, db_path: Optional[Path | str] = None, pdf_dir: Optional[Path | str] = None) -> None:
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self.pdf_dir = Path(pdf_dir) if pdf_dir else self.db_path.parent / "pdfs"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.pdf_dir.mkdir(parents=True, exist_ok=True)
        self._init_schema()
        self.cleanup_duplicates()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS papers (
                    paper_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    file_hash TEXT NOT NULL,
                    file_size_bytes INTEGER NOT NULL DEFAULT 0,
                    total_pages INTEGER NOT NULL DEFAULT 0,
                    title TEXT NOT NULL DEFAULT '',
                    authors TEXT NOT NULL DEFAULT '',
                    publication_year TEXT NOT NULL DEFAULT '',
                    doi TEXT NOT NULL DEFAULT '',
                    keywords TEXT NOT NULL DEFAULT '',
                    processing_status TEXT NOT NULL DEFAULT 'pending',
                    error_message TEXT NOT NULL DEFAULT '',
                    extraction_time_seconds REAL NOT NULL DEFAULT 0.0,
                    stored_pdf_path TEXT NOT NULL DEFAULT '',
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_papers_hash ON papers(file_hash);

                CREATE TABLE IF NOT EXISTS paper_pages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL,
                    page_number INTEGER NOT NULL,
                    text TEXT NOT NULL DEFAULT '',
                    word_count INTEGER NOT NULL DEFAULT 0,
                    is_scanned INTEGER NOT NULL DEFAULT 0,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_pages_paper ON paper_pages(paper_id, page_number);

                CREATE TABLE IF NOT EXISTS paper_sections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL,
                    section_name TEXT NOT NULL,
                    canonical_name TEXT NOT NULL,
                    page_start INTEGER NOT NULL DEFAULT 1,
                    page_end INTEGER NOT NULL DEFAULT 1,
                    content TEXT NOT NULL DEFAULT '',
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_sections_paper ON paper_sections(paper_id);

                CREATE TABLE IF NOT EXISTS paper_tables (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_id TEXT NOT NULL,
                    table_id TEXT NOT NULL,
                    table_number TEXT,
                    caption TEXT NOT NULL DEFAULT '',
                    page_numbers_json TEXT NOT NULL DEFAULT '[]',
                    columns_json TEXT NOT NULL DEFAULT '[]',
                    rows_json TEXT NOT NULL DEFAULT '[]',
                    extraction_method TEXT NOT NULL DEFAULT '',
                    validation_status TEXT NOT NULL DEFAULT 'Needs Review',
                    estimated_confidence REAL NOT NULL DEFAULT 0.0,
                    ocr_used INTEGER NOT NULL DEFAULT 0,
                    is_multipage INTEGER NOT NULL DEFAULT 0,
                    empty_cell_count INTEGER NOT NULL DEFAULT 0,
                    warnings_json TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_tables_paper ON paper_tables(paper_id);

                CREATE TABLE IF NOT EXISTS paper_summaries (
                    paper_id TEXT PRIMARY KEY,
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    generated_at TEXT NOT NULL,
                    FOREIGN KEY (paper_id) REFERENCES papers(paper_id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS combined_summaries (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    paper_ids_json TEXT NOT NULL DEFAULT '[]',
                    summary_json TEXT NOT NULL DEFAULT '{}',
                    generated_at TEXT NOT NULL
                );
                """
            )

    @staticmethod
    def generate_paper_id() -> str:
        return f"p_{uuid.uuid4().hex[:12]}"

    def save_pdf_bytes(self, paper_id: str, pdf_bytes: bytes) -> str:
        path = self.pdf_dir / f"{paper_id}.pdf"
        path.write_bytes(pdf_bytes)
        return str(path)

    def load_pdf_bytes(self, paper_id: str) -> Optional[bytes]:
        paper = self.get_paper(paper_id)
        if not paper or not paper.get("stored_pdf_path"):
            return None
        path = Path(paper["stored_pdf_path"])
        if path.exists() and path.is_file():
            return path.read_bytes()
        return None

    def get_paper_by_hash(self, file_hash: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM papers WHERE file_hash = ? LIMIT 1",
                (file_hash,),
            ).fetchone()
            return dict(row) if row else None

    def upsert_paper(self, paper: dict[str, Any]) -> None:
        now = _utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO papers (
                    paper_id, filename, file_hash, file_size_bytes, total_pages,
                    title, authors, publication_year, doi, keywords,
                    processing_status, error_message, extraction_time_seconds,
                    stored_pdf_path, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    filename = excluded.filename,
                    file_hash = excluded.file_hash,
                    file_size_bytes = excluded.file_size_bytes,
                    total_pages = excluded.total_pages,
                    title = excluded.title,
                    authors = excluded.authors,
                    publication_year = excluded.publication_year,
                    doi = excluded.doi,
                    keywords = excluded.keywords,
                    processing_status = excluded.processing_status,
                    error_message = excluded.error_message,
                    extraction_time_seconds = excluded.extraction_time_seconds,
                    stored_pdf_path = excluded.stored_pdf_path,
                    metadata_json = excluded.metadata_json,
                    updated_at = excluded.updated_at
                """,
                (
                    paper["paper_id"],
                    paper["filename"],
                    paper["file_hash"],
                    int(paper.get("file_size_bytes", 0)),
                    int(paper.get("total_pages", 0)),
                    paper.get("title", ""),
                    paper.get("authors", ""),
                    paper.get("publication_year", ""),
                    paper.get("doi", ""),
                    paper.get("keywords", ""),
                    paper.get("processing_status", "pending"),
                    paper.get("error_message", ""),
                    float(paper.get("extraction_time_seconds", 0.0)),
                    paper.get("stored_pdf_path", ""),
                    json.dumps(paper.get("metadata", {}), ensure_ascii=False),
                    paper.get("created_at", now),
                    now,
                ),
            )

    def save_pages(self, paper_id: str, pages: list[dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_pages WHERE paper_id = ?", (paper_id,))
            conn.executemany(
                """
                INSERT INTO paper_pages (paper_id, page_number, text, word_count, is_scanned)
                VALUES (?, ?, ?, ?, ?)
                """,
                [
                    (
                        paper_id,
                        int(p["page_number"]),
                        p.get("text", ""),
                        int(p.get("word_count", 0)),
                        1 if p.get("is_scanned") else 0,
                    )
                    for p in pages
                ],
            )

    def save_sections(self, paper_id: str, sections: list[dict[str, Any]]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_sections WHERE paper_id = ?", (paper_id,))
            conn.executemany(
                """
                INSERT INTO paper_sections (paper_id, section_name, canonical_name, page_start, page_end, content)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        paper_id,
                        s.get("section_name", ""),
                        s.get("canonical_name", "Other"),
                        int(s.get("page_start", 1)),
                        int(s.get("page_end", 1)),
                        s.get("content", ""),
                    )
                    for s in sections
                ],
            )

    def save_tables(self, paper_id: str, tables: list[ExtractedTable]) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM paper_tables WHERE paper_id = ?", (paper_id,))
            seen_keys: set[tuple[str, str, str]] = set()
            for tbl in tables:
                cols = [str(c) for c in tbl.dataframe.columns.tolist()]
                rows = [["" if v is None else str(v) for v in row] for row in tbl.dataframe.values.tolist()]
                dedup_key = (
                    str(tbl.table_id).strip().lower(),
                    json.dumps(tbl.page_numbers),
                    json.dumps(rows, ensure_ascii=False)[:500],
                )
                if dedup_key in seen_keys:
                    continue
                seen_keys.add(dedup_key)
                conn.execute(
                    """
                    INSERT INTO paper_tables (
                        paper_id, table_id, table_number, caption, page_numbers_json,
                        columns_json, rows_json, extraction_method, validation_status,
                        estimated_confidence, ocr_used, is_multipage, empty_cell_count, warnings_json
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        paper_id,
                        tbl.table_id,
                        tbl.table_number,
                        tbl.caption,
                        json.dumps(tbl.page_numbers),
                        json.dumps(cols, ensure_ascii=False),
                        json.dumps(rows, ensure_ascii=False),
                        tbl.extraction_method,
                        tbl.validation_status,
                        float(tbl.estimated_confidence),
                        1 if tbl.ocr_used else 0,
                        1 if tbl.is_multipage else 0,
                        int(tbl.empty_cell_count),
                        json.dumps(tbl.warnings, ensure_ascii=False),
                    ),
                )

    def cleanup_duplicates(self) -> int:
        """Remove duplicate paper rows (same file_hash) and duplicate table rows."""
        removed = 0
        with self._connect() as conn:
            # 1. Deduplicate papers by file_hash (keep newest completed row)
            rows = conn.execute(
                "SELECT paper_id, file_hash, processing_status, updated_at FROM papers ORDER BY updated_at DESC"
            ).fetchall()
            seen_hashes: set[str] = set()
            to_delete: list[str] = []
            for r in rows:
                fh = (r["file_hash"] or "").strip()
                if not fh:
                    continue
                if fh in seen_hashes:
                    to_delete.append(r["paper_id"])
                else:
                    seen_hashes.add(fh)
            for pid in to_delete:
                conn.execute("DELETE FROM papers WHERE paper_id = ?", (pid,))
                removed += 1

            # 2. Deduplicate paper_tables inside each paper
            trows = conn.execute(
                "SELECT id, paper_id, table_id, page_numbers_json, rows_json FROM paper_tables ORDER BY id ASC"
            ).fetchall()
            seen_tbls: set[tuple[str, str, str, str]] = set()
            tbl_del: list[int] = []
            for tr in trows:
                key = (
                    tr["paper_id"],
                    str(tr["table_id"] or "").strip().lower(),
                    tr["page_numbers_json"] or "[]",
                    (tr["rows_json"] or "")[:500],
                )
                if key in seen_tbls:
                    tbl_del.append(int(tr["id"]))
                else:
                    seen_tbls.add(key)
            for tid in tbl_del:
                conn.execute("DELETE FROM paper_tables WHERE id = ?", (tid,))
                removed += 1
        return removed

    def save_summary(self, paper_id: str, summary: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_summaries (paper_id, summary_json, generated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(paper_id) DO UPDATE SET
                    summary_json = excluded.summary_json,
                    generated_at = excluded.generated_at
                """,
                (paper_id, json.dumps(summary, ensure_ascii=False), _utc_now()),
            )

    def save_combined_summary(self, paper_ids: list[str], summary: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO combined_summaries (paper_ids_json, summary_json, generated_at)
                VALUES (?, ?, ?)
                """,
                (json.dumps(sorted(paper_ids)), json.dumps(summary, ensure_ascii=False), _utc_now()),
            )
            return int(cur.lastrowid)

    def get_latest_combined_summary(self) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM combined_summaries ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            return {
                "id": row["id"],
                "paper_ids": json.loads(row["paper_ids_json"]),
                "summary": json.loads(row["summary_json"]),
                "generated_at": row["generated_at"],
            }

    def list_papers(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM papers ORDER BY created_at DESC").fetchall()
            result = []
            for row in rows:
                item = dict(row)
                item["metadata"] = json.loads(item.get("metadata_json") or "{}")
                result.append(item)
            return result

    def get_paper(self, paper_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM papers WHERE paper_id = ?", (paper_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item["metadata"] = json.loads(item.get("metadata_json") or "{}")
            return item

    def get_pages(self, paper_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT page_number, text, word_count, is_scanned FROM paper_pages WHERE paper_id = ? ORDER BY page_number",
                (paper_id,),
            ).fetchall()
            return [dict(r) | {"is_scanned": bool(r["is_scanned"])} for r in rows]

    def get_sections(self, paper_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT section_name, canonical_name, page_start, page_end, content FROM paper_sections WHERE paper_id = ? ORDER BY page_start, id",
                (paper_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_tables(self, paper_id: str) -> list[ExtractedTable]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM paper_tables WHERE paper_id = ? ORDER BY id",
                (paper_id,),
            ).fetchall()
            tables: list[ExtractedTable] = []
            for r in rows:
                cols = json.loads(r["columns_json"] or "[]")
                data = json.loads(r["rows_json"] or "[]")
                df = pd.DataFrame(data, columns=cols) if cols else pd.DataFrame(data)
                tables.append(
                    ExtractedTable(
                        table_id=r["table_id"],
                        table_number=r["table_number"],
                        caption=r["caption"] or "",
                        page_numbers=json.loads(r["page_numbers_json"] or "[]"),
                        dataframe=df,
                        extraction_method=r["extraction_method"] or "",
                        validation_status=r["validation_status"] or "Needs Review",
                        estimated_confidence=float(r["estimated_confidence"] or 0.0),
                        ocr_used=bool(r["ocr_used"]),
                        is_multipage=bool(r["is_multipage"]),
                        empty_cell_count=int(r["empty_cell_count"] or 0),
                        warnings=json.loads(r["warnings_json"] or "[]"),
                    )
                )
            return tables

    def get_all_tables(self) -> list[tuple[dict[str, Any], ExtractedTable]]:
        results: list[tuple[dict[str, Any], ExtractedTable]] = []
        for paper in self.list_papers():
            for tbl in self.get_tables(paper["paper_id"]):
                results.append((paper, tbl))
        return results

    def get_summary(self, paper_id: str) -> Optional[dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT summary_json FROM paper_summaries WHERE paper_id = ?",
                (paper_id,),
            ).fetchone()
            return json.loads(row["summary_json"]) if row else None

    def delete_paper(self, paper_id: str) -> bool:
        paper = self.get_paper(paper_id)
        if not paper:
            return False
        pdf_path = paper.get("stored_pdf_path")
        if pdf_path:
            p = Path(pdf_path)
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass
        with self._connect() as conn:
            conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
        return True

    def clear_all_papers(self) -> int:
        """Delete all papers, stored PDFs, and cascaded tables/sections/summaries."""
        papers = self.list_papers()
        for p in papers:
            pdf_path = p.get("stored_pdf_path")
            if pdf_path:
                fp = Path(pdf_path)
                if fp.exists():
                    try:
                        fp.unlink()
                    except OSError:
                        pass
        with self._connect() as conn:
            conn.execute("DELETE FROM combined_summaries")
            conn.execute("DELETE FROM papers")
        return len(papers)

    def get_stats(self) -> dict[str, int]:
        with self._connect() as conn:
            total_papers = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            processed_papers = conn.execute(
                "SELECT COUNT(*) FROM papers WHERE processing_status = 'completed'"
            ).fetchone()[0]
            failed_papers = conn.execute(
                "SELECT COUNT(*) FROM papers WHERE processing_status = 'failed'"
            ).fetchone()[0]
            total_tables = conn.execute("SELECT COUNT(*) FROM paper_tables").fetchone()[0]
            total_summaries = conn.execute("SELECT COUNT(*) FROM paper_summaries").fetchone()[0]
            return {
                "total_papers": int(total_papers),
                "processed_papers": int(processed_papers),
                "failed_papers": int(failed_papers),
                "total_tables": int(total_tables),
                "total_summaries": int(total_summaries),
            }
