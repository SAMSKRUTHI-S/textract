"""Independent multi-PDF batch processor for ResearchTable AI Version 2.

Processes each uploaded PDF independently:
  1. Validates PDF and computes SHA-256 hash for duplicate detection.
  2. Extracts full page-by-page text.
  3. Extracts bibliographic metadata (title, authors, year, DOI).
  4. Detects document sections.
  5. Extracts tables using the existing V1 `extract_tables_from_pdf` pipeline.
  6. Generates an individual extractive paper summary.
  7. Persists all artifacts to SQLite with original source details.

One failed PDF never stops the processing of the remaining PDFs in a batch.
"""

from __future__ import annotations

import hashlib
import time
from typing import Any, Callable, Optional

from src.database import ResearchDatabase
from src.document_parser import extract_document_pages
from src.metadata_extractor import extract_paper_metadata
from src.models import ExtractionConfig
from src.pdf_processor import validate_pdf
from src.pipeline import extract_tables_from_pdf
from src.section_detector import detect_sections
from src.summarizer import generate_paper_summary

BatchProgressCallback = Callable[[int, int, str, str], None]


def compute_file_hash(pdf_bytes: bytes) -> str:
    return hashlib.sha256(pdf_bytes).hexdigest()


def _fast_extract_tables_pymupdf(pdf_bytes: bytes) -> list[Any]:
    """Ultra-fast in-memory PyMuPDF table extraction (no temp files, no OCR/image rendering)."""
    import pandas as pd
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz  # type: ignore
    from src.models import ExtractedTable
    from src.utils import clean_cell_text, make_unique_headers

    tables: list[ExtractedTable] = []
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            page_no = page_idx + 1
            try:
                finder = page.find_tables()
                found = finder.tables if finder else []
            except Exception:
                continue
            for t_idx, ft in enumerate(found, start=1):
                try:
                    raw_rows = ft.extract()
                except Exception:
                    continue
                if not raw_rows or len(raw_rows) < 2:
                    continue
                cleaned = [[clean_cell_text(c) for c in row] for row in raw_rows]
                max_cols = max((len(r) for r in cleaned), default=0)
                if max_cols < 2:
                    continue
                # Pad ragged rows
                padded = [r + [""] * (max_cols - len(r)) for r in cleaned]
                headers = make_unique_headers(padded[0])
                data_rows = padded[1:]
                if not data_rows:
                    continue
                df = pd.DataFrame(data_rows, columns=headers)
                tables.append(
                    ExtractedTable(
                        table_id=f"Table_P{page_no}_{t_idx}",
                        table_number=None,
                        caption="",
                        page_numbers=[page_no],
                        dataframe=df,
                        extraction_method="PyMuPDF (Fast)",
                        validation_status="Valid",
                        estimated_confidence=0.85,
                    )
                )
    finally:
        doc.close()
    return tables


def process_single_paper_to_db(
    db: ResearchDatabase,
    filename: str,
    pdf_bytes: bytes,
    config: Optional[ExtractionConfig] = None,
    force_reprocess: bool = False,
    existing_paper_id: Optional[str] = None,
) -> dict[str, Any]:
    """Process one PDF and save all extracted data to SQLite."""
    start = time.perf_counter()
    file_hash = compute_file_hash(pdf_bytes) if pdf_bytes else ""

    # Duplicate check (unless explicitly reprocessing an existing paper)
    if not force_reprocess and file_hash:
        dup = db.get_paper_by_hash(file_hash)
        if dup and dup.get("processing_status") == "completed":
            return {
                "paper_id": dup["paper_id"],
                "filename": filename,
                "status": "duplicate",
                "message": f"Skipped duplicate of '{dup['filename']}' (already processed).",
                "tables_count": len(db.get_tables(dup["paper_id"])),
            }

    paper_id = existing_paper_id or db.generate_paper_id()
    validation = validate_pdf(pdf_bytes, filename=filename)
    if not validation.is_valid:
        db.upsert_paper(
            {
                "paper_id": paper_id,
                "filename": filename,
                "file_hash": file_hash,
                "file_size_bytes": len(pdf_bytes) if pdf_bytes else 0,
                "total_pages": 0,
                "title": filename.rsplit(".", 1)[0],
                "processing_status": "failed",
                "error_message": validation.error_message,
                "extraction_time_seconds": round(time.perf_counter() - start, 3),
                "stored_pdf_path": "",
                "metadata": {},
            }
        )
        return {
            "paper_id": paper_id,
            "filename": filename,
            "status": "failed",
            "message": validation.error_message,
            "tables_count": 0,
        }

    stored_path = db.save_pdf_bytes(paper_id, pdf_bytes)
    db.upsert_paper(
        {
            "paper_id": paper_id,
            "filename": filename,
            "file_hash": file_hash,
            "file_size_bytes": len(pdf_bytes),
            "total_pages": validation.page_count,
            "title": filename.rsplit(".", 1)[0],
            "processing_status": "processing",
            "error_message": "",
            "stored_pdf_path": stored_path,
            "metadata": validation.metadata,
        }
    )

    try:
        # 1. Text extraction
        pages = extract_document_pages(pdf_bytes)

        # 2. Metadata extraction
        meta = extract_paper_metadata(validation.metadata, pages, filename=filename)

        # 3. Section detection
        sections = detect_sections(pages)

        # 4. Table extraction (in-memory ultra-fast PyMuPDF path when other engines are off)
        cfg = config or ExtractionConfig(
            use_pymupdf=True,
            use_pdfplumber=False,
            use_camelot=False,
            use_ocr=False,
            ocr_dpi=150,
            detect_table_images=False,
            extract_figures_separately=False,
        )
        if cfg.use_pymupdf and not cfg.use_pdfplumber and not cfg.use_camelot and not cfg.use_ocr:
            extracted_tables = _fast_extract_tables_pymupdf(pdf_bytes)
        else:
            table_result = extract_tables_from_pdf(pdf_bytes, filename=filename, config=cfg)
            extracted_tables = table_result.tables

        # 5. Individual paper summary
        summary = generate_paper_summary(meta, pages, sections)

        elapsed = round(time.perf_counter() - start, 3)

        # 6. Persist everything to SQLite
        db.upsert_paper(
            {
                "paper_id": paper_id,
                "filename": filename,
                "file_hash": file_hash,
                "file_size_bytes": len(pdf_bytes),
                "total_pages": validation.page_count,
                "title": meta["title"],
                "authors": meta["authors"],
                "publication_year": meta["publication_year"],
                "doi": meta["doi"],
                "keywords": meta["keywords"],
                "processing_status": "completed",
                "error_message": "",
                "extraction_time_seconds": elapsed,
                "stored_pdf_path": stored_path,
                "metadata": validation.metadata,
            }
        )
        db.save_pages(paper_id, pages)
        db.save_sections(paper_id, sections)
        db.save_tables(paper_id, extracted_tables)
        db.save_summary(paper_id, summary)

        return {
            "paper_id": paper_id,
            "filename": filename,
            "title": meta["title"],
            "status": "completed",
            "message": f"Processed {validation.page_count} page(s), {len(sections)} section(s), {len(extracted_tables)} table(s) in {elapsed:.2f}s.",
            "tables_count": len(extracted_tables),
            "sections_count": len(sections),
            "elapsed": elapsed,
        }
    except Exception as exc:
        elapsed = round(time.perf_counter() - start, 3)
        db.upsert_paper(
            {
                "paper_id": paper_id,
                "filename": filename,
                "file_hash": file_hash,
                "file_size_bytes": len(pdf_bytes),
                "total_pages": validation.page_count,
                "title": filename.rsplit(".", 1)[0],
                "processing_status": "failed",
                "error_message": str(exc),
                "extraction_time_seconds": elapsed,
                "stored_pdf_path": stored_path,
                "metadata": validation.metadata,
            }
        )
        return {
            "paper_id": paper_id,
            "filename": filename,
            "status": "failed",
            "message": str(exc),
            "tables_count": 0,
        }


def process_multiple_papers(
    db: ResearchDatabase,
    files: list[tuple[str, bytes]],
    config: Optional[ExtractionConfig] = None,
    progress_callback: Optional[BatchProgressCallback] = None,
) -> list[dict[str, Any]]:
    """Process a batch of `(filename, pdf_bytes)` pairs sequentially and reliably."""
    results: list[dict[str, Any]] = []
    total = len(files)
    for idx, (fname, fbytes) in enumerate(files, start=1):
        if progress_callback:
            progress_callback(idx, total, fname, "processing")
        try:
            outcome = process_single_paper_to_db(db, fname, fbytes, config=config)
        except Exception as exc:
            outcome = {
                "paper_id": "",
                "filename": fname,
                "status": "failed",
                "message": str(exc),
                "tables_count": 0,
            }
        results.append(outcome)
        if progress_callback:
            progress_callback(idx, total, fname, outcome["status"])
    return results
