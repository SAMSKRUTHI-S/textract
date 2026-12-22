"""High-level single-paper extraction pipeline for ResearchTable AI.

Designed with clean input/output contracts so future versions can easily
orchestrate multiple papers concurrently (e.g. `extract_tables_from_pdfs(...)`)
without modifying the core single-paper pipeline.
"""

from __future__ import annotations

import time
from typing import Callable, Optional

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 (avoids deprecation warning)
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

from src.models import DetectedFigure, ExtractionConfig, PaperExtractionResult
from src.pdf_processor import PDFInput, analyze_page, load_pdf_bytes, validate_pdf
from src.table_detector import locate_figure_regions_on_page, render_bbox_to_png_bytes
from src.table_extractor import extract_tables_from_page, merge_multipage_tables
from src.table_validator import detect_duplicate_tables
from src.utils import check_available_backends, is_module_installed, temporary_pdf_path

ProgressCallback = Callable[[float, str], None]


def extract_tables_from_pdf(
    source: PDFInput,
    filename: Optional[str] = None,
    config: Optional[ExtractionConfig] = None,
    progress_callback: Optional[ProgressCallback] = None,
) -> PaperExtractionResult:
    """Extract, deduplicate, merge, and validate all tables from ONE research paper PDF.

    Parameters
    ----------
    source : bytes | str | Path
        PDF file content or path on disk. The original file is never modified.
    filename : str, optional
        Display filename when passing raw bytes.
    config : ExtractionConfig, optional
        Extraction options (backends, OCR toggle, page filter, multi-page merge).
    progress_callback : callable, optional
        Function receiving `(fraction_0_to_1, status_message)` for UI progress bars.
    """
    start_time = time.perf_counter()
    cfg = config or ExtractionConfig()
    backends = check_available_backends()

    def _notify(fraction: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(min(1.0, max(0.0, fraction)), message)

    _notify(0.03, "Loading and validating PDF...")
    pdf_bytes, detected_name = load_pdf_bytes(source)
    display_name = filename or detected_name

    validation = validate_pdf(pdf_bytes, filename=display_name, max_file_size_mb=cfg.max_file_size_mb)
    if not validation.is_valid:
        raise ValueError(validation.error_message)

    total_pages = validation.page_count
    if cfg.page_numbers:
        target_pages = sorted({p for p in cfg.page_numbers if 1 <= p <= total_pages})
    else:
        target_pages = list(range(1, total_pages + 1))

    result = PaperExtractionResult(
        source_filename=display_name,
        total_pages=total_pages,
        processed_pages=target_pages,
        warnings=list(validation.warnings),
        metadata=dict(validation.metadata),
        available_backends=backends,
    )

    if not target_pages:
        result.warnings.append("No valid pages selected for extraction.")
        return result

    all_tables = []
    all_figures: list[DetectedFigure] = []
    pages_requiring_ocr: list[int] = []

    use_plumber = cfg.use_pdfplumber and is_module_installed("pdfplumber")
    plumber_mod = None
    if use_plumber:
        import pdfplumber  # type: ignore

        plumber_mod = pdfplumber

    # Write bytes to an isolated temp file (cleaned up automatically) so Camelot can read it
    with temporary_pdf_path(pdf_bytes) as tmp_pdf_path:
        fitz_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        plumber_doc = None
        try:
            if plumber_mod is not None:
                try:
                    plumber_doc = plumber_mod.open(str(tmp_pdf_path))
                except Exception as exc:
                    result.warnings.append(f"pdfplumber could not open PDF (continuing with other engines): {exc}")
                    plumber_doc = None

            num_targets = len(target_pages)
            for idx, page_no in enumerate(target_pages):
                frac = 0.08 + 0.78 * (idx / max(num_targets, 1))
                _notify(frac, f"Analyzing & extracting tables from page {page_no} of {total_pages}...")

                try:
                    fitz_page = fitz_doc.load_page(page_no - 1)
                    page_info = analyze_page(fitz_page, page_no)
                    result.page_infos.append(page_info)

                    if page_info.is_scanned:
                        pages_requiring_ocr.append(page_no)

                    plumber_page = (
                        plumber_doc.pages[page_no - 1]
                        if plumber_doc is not None and page_no <= len(plumber_doc.pages)
                        else None
                    )

                    # Pre-locate Fig. N caption regions (kept separate from tables)
                    fig_regions = (
                        locate_figure_regions_on_page(fitz_page, page_no, table_bboxes=[])
                        if (not page_info.is_scanned and cfg.extract_figures_separately)
                        else []
                    )
                    fig_bboxes = [bb for _, bb in fig_regions]

                    page_tables, page_warnings = extract_tables_from_page(
                        pdf_path=tmp_pdf_path,
                        fitz_page=fitz_page,
                        plumber_page=plumber_page,
                        page_number=page_no,
                        is_scanned=page_info.is_scanned,
                        config=cfg,
                        figure_bboxes_to_skip=fig_bboxes,
                    )
                    all_tables.extend(page_tables)
                    result.warnings.extend(page_warnings)

                    # Collect cropped PNGs for detected non-table figures separately
                    if fig_regions:
                        tbl_bboxes = [t.bbox for t in page_tables if t.bbox is not None]
                        for cap, fbox in locate_figure_regions_on_page(
                            fitz_page, page_no, table_bboxes=tbl_bboxes
                        ):
                            try:
                                fig_png = render_bbox_to_png_bytes(fitz_page, fbox, dpi=180, pad=8.0)
                            except Exception:
                                fig_png = None
                            all_figures.append(
                                DetectedFigure(
                                    figure_id=f"Fig. {cap.table_number}",
                                    caption=cap.full_text,
                                    page_number=page_no,
                                    bbox=fbox,
                                    image_png_bytes=fig_png,
                                )
                            )
                except Exception as exc:
                    result.errors.append(f"Error processing page {page_no}: {exc}")
        finally:
            if plumber_doc is not None:
                try:
                    plumber_doc.close()
                except Exception:
                    pass
            fitz_doc.close()

    _notify(0.88, "Merging multi-page tables...")
    if cfg.merge_multipage_tables and len(all_tables) > 1:
        all_tables = merge_multipage_tables(all_tables)

    _notify(0.93, "Running duplicate detection and final validation...")
    all_tables, duplicates_removed = detect_duplicate_tables(all_tables)

    # Ensure unique table IDs when multiple distinct tables share no caption or identical fallback
    _ensure_unique_table_ids(all_tables)

    result.tables = all_tables
    result.figures = all_figures
    result.table_images_detected = sum(1 for t in all_tables if t.is_table_image)
    result.duplicates_removed = duplicates_removed
    result.pages_requiring_ocr = sorted(set(pages_requiring_ocr))
    result.extraction_time_seconds = round(time.perf_counter() - start_time, 3)

    _notify(1.0, f"Completed! Extracted {len(all_tables)} table(s) in {result.extraction_time_seconds:.2f}s.")
    return result


def _ensure_unique_table_ids(tables) -> None:
    """Guarantee every table in a paper result has a unique display identifier."""
    seen: dict[str, int] = {}
    for tbl in tables:
        base_id = tbl.table_id
        if base_id in seen:
            seen[base_id] += 1
            tbl.table_id = f"{base_id} (p{tbl.primary_page}_{seen[base_id]})"
        else:
            seen[base_id] = 1
