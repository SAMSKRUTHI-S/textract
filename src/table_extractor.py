"""Hybrid research paper table extraction engine.

Combines:
1. PyMuPDF (fitz) `find_tables()`
2. pdfplumber (`lines` for bordered tables, `horizontal+text` for booktabs/borderless)
3. Camelot (`lattice` and `stream` modes when installed)
4. Tesseract OCR (via `src/ocr_processor.py`) for scanned/image-based pages

Rather than blindly concatenating outputs from every library (which creates
duplicates), candidate tables on each page are grouped by overlapping bounding
boxes and scored using deterministic structural quality heuristics so the best
extraction per region is selected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 (avoids deprecation warning)
except ImportError:  # pragma: no cover
    import fitz  # type: ignore
import pandas as pd

from src.models import ExtractionConfig, ExtractedTable
from src.ocr_processor import (
    extract_embedded_table_images_from_page,
    extract_tables_from_scanned_page,
)
from src.table_detector import (
    DetectedCaption,
    bbox_iou,
    bbox_overlap_min_ratio,
    extract_captions_from_page,
    extract_figure_captions_from_page,
    is_bbox_associated_with_figure,
    looks_like_prose_or_layout_box,
    match_caption_to_table,
    render_bbox_to_png_bytes,
)
from src.table_validator import validate_table
from src.utils import clean_cell_text, is_module_installed, make_unique_headers

_NUMERIC_CELL_RE = re.compile(r"^[+\-−±]?\d[\d,.\s]*(?:[eE×x*][+\-−^]?\d+)?(?:\s*\S{0,6})?$")


@dataclass
class RawTableCandidate:
    """Intermediate representation produced by any single extraction backend."""

    rows: list[list[str]]
    page_number: int
    method: str
    bbox: Optional[tuple[float, float, float, float]] = None  # top-left PDF pts
    has_merged_cells_hint: bool = False
    ocr_used: bool = False
    ocr_mean_confidence: Optional[float] = None
    is_table_image: bool = False
    image_png_bytes: Optional[bytes] = None
    warnings: list[str] = field(default_factory=list)


def clean_table_rows(
    raw_rows: list[list[object]],
    preserve_empty: bool = True,
) -> tuple[list[list[str]], list[int], bool]:
    """Normalize a raw extracted 2D table grid without losing empty cells or symbols.

    Returns (rectangular_cleaned_rows, original_row_lengths, merged_cells_hint).
    """
    if not raw_rows:
        return [], [], False

    cleaned_raw: list[list[str]] = []
    raw_lengths: list[int] = []
    merged_hint = False

    for row in raw_rows:
        if row is None:
            continue
        cells = [clean_cell_text(c, preserve_empty=preserve_empty) for c in row]
        # Detect explicit None cells inside interior row positions (common merged-cell artifact)
        if any(c is None for c in row) and any(cells):
            # Track cautiously without fabricating values
            none_count = sum(1 for c in row if c is None)
            if none_count >= 1 and len(row) >= 2:
                merged_hint = True
        # Skip rows that are completely blank across every column
        if not any(c != "" for c in cells):
            continue
        raw_lengths.append(len(cells))
        cleaned_raw.append(cells)

    if not cleaned_raw:
        return [], [], False

    max_cols = max(len(r) for r in cleaned_raw)
    # Pad ragged rows with empty string placeholders (never fabricate data)
    rectangular = [r + [""] * (max_cols - len(r)) for r in cleaned_raw]

    # Remove columns that are 100% empty across every row (common border/margin artifact)
    keep_col_indices = [
        c_idx
        for c_idx in range(max_cols)
        if any(row[c_idx] != "" for row in rectangular)
    ]
    if keep_col_indices and len(keep_col_indices) < max_cols:
        rectangular = [[row[c_idx] for c_idx in keep_col_indices] for row in rectangular]

    return rectangular, raw_lengths, merged_hint


def _score_candidate(candidate: RawTableCandidate, captions: list[DetectedCaption]) -> float:
    """Rank competing candidates covering the same table region."""
    rows = candidate.rows
    if not rows:
        return -1.0
    n_rows = len(rows)
    n_cols = len(rows[0]) if rows[0] else 0
    if n_rows < 2 or n_cols < 2:
        return 0.0

    total = n_rows * n_cols
    non_empty = [c for r in rows for c in r if c.strip()]
    fill_ratio = len(non_empty) / max(total, 1)

    # Prefer candidates with a sensible header row (non-empty strings, mostly non-numeric)
    header = rows[0]
    header_fill = sum(1 for c in header if c.strip()) / max(n_cols, 1)
    header_numeric = sum(1 for c in header if _NUMERIC_CELL_RE.match(c.strip())) / max(n_cols, 1)

    # Prefer structured bordered extractors slightly over stream/text fallback when tied
    method_bonus = {
        "pdfplumber (lines)": 0.25,
        "PyMuPDF": 0.24,
        "Camelot (lattice)": 0.22,
        "pdfplumber (lines+text)": 0.16,
        "Camelot (stream)": 0.14,
        "pdfplumber (text)": 0.08,
        "Tesseract OCR (Grid)": 0.10,
        "Tesseract OCR (Layout)": 0.05,
    }.get(candidate.method, 0.0)

    # Penalize severe fragmentation (e.g. a single column split into 1-char cells)
    avg_cell_len = sum(len(c) for c in non_empty) / max(len(non_empty), 1)
    frag_penalty = 0.25 if avg_cell_len < 1.8 else 0.0

    # Reward tables that sit directly below a valid caption
    cap_match, _ = match_caption_to_table(candidate.bbox, captions, set())
    cap_bonus = 0.35 if cap_match else 0.0

    # Moderate bonus for more data coverage (capped to avoid favoring runaway prose grabs)
    size_bonus = min(0.45, (n_rows * n_cols) / 80.0)

    # Penalize very sparse grids (usually over-split text strategy)
    sparsity_penalty = 0.45 if fill_ratio < 0.35 else 0.0

    # Penalize candidates containing long sentence prose cells
    long_cells = sum(1 for c in non_empty if len(c) > 100 and ". " in c)
    prose_penalty = min(0.6, long_cells * 0.15)

    # Prefer non-empty numeric cells in data rows
    data_cells = [c for r in rows[1:] for c in r if c.strip()]
    numeric_ratio = (
        sum(1 for c in data_cells if _NUMERIC_CELL_RE.match(c.strip())) / max(len(data_cells), 1)
    )
    numeric_bonus = 0.18 * numeric_ratio

    score = (
        fill_ratio * 1.0
        + header_fill * 0.55
        + (1.0 - header_numeric) * 0.20
        + size_bonus
        + method_bonus
        + cap_bonus
        + numeric_bonus
        - frag_penalty
        - sparsity_penalty
        - prose_penalty
    )
    return round(score, 4)


def _is_bordered_or_lined_method(method: str) -> bool:
    """Return True if the extractor relies on real PDF lines/grid or OCR grid."""
    m = method.lower()
    if "(text)" in m or "(stream)" in m or "(layout)" in m:
        return False
    return True


def _is_valid_candidate(
    candidate: RawTableCandidate,
    config: ExtractionConfig,
    table_captions: Optional[list[DetectedCaption]] = None,
    figure_captions: Optional[list[DetectedCaption]] = None,
) -> bool:
    """Strictly filter out prose, emails, references, diagrams, and non-table boxes."""
    # Allow explicit embedded table-image placeholders (when Tesseract is missing)
    if candidate.is_table_image and not candidate.rows:
        return True

    rows = candidate.rows
    if not rows:
        return False
    n_rows = len(rows)
    n_cols = len(rows[0]) if rows[0] else 0
    if n_rows < config.min_rows or n_cols < config.min_cols:
        return False

    non_empty = [c for r in rows for c in r if c.strip()]
    if len(non_empty) < 3:
        return False

    fill_ratio = len(non_empty) / max(n_rows * n_cols, 1)
    if fill_ratio < 0.22:
        return False

    t_caps = table_captions or []
    f_caps = figure_captions or []

    # Reject detections belonging to a Fig. N diagram/chart region
    if config.strict_table_only and f_caps:
        if is_bbox_associated_with_figure(candidate.bbox, f_caps, t_caps):
            return False

    matched_cap, _ = match_caption_to_table(candidate.bbox, t_caps, set())
    is_lined = _is_bordered_or_lined_method(candidate.method)

    if looks_like_prose_or_layout_box(
        rows,
        is_bordered_or_lined=is_lined,
        has_table_caption=(matched_cap is not None),
    ):
        return False

    # Reject tables made of extremely long prose columns typical of two-column academic text
    if n_cols == 2 and n_rows >= 3 and matched_cap is None:
        long_prose = sum(1 for c in non_empty if len(c) > 85 and c.count(" ") >= 12)
        if long_prose / len(non_empty) >= 0.45:
            return False

    return True


def _page_has_booktabs_rules(page: fitz.Page, min_rules: int = 2, min_width: float = 140.0) -> bool:
    """Check if a page contains at least `min_rules` long horizontal rules (booktabs tables)."""
    try:
        drawings = page.get_drawings() or []
    except Exception:
        return False
    h_rules: list[float] = []
    for drw in drawings:
        r = drw.get("rect")
        if r is None:
            continue
        w = float(r.x1 - r.x0)
        h = float(r.y1 - r.y0)
        if w >= min_width and h <= 4.0:
            y_mid = round((float(r.y0) + float(r.y1)) / 2.0, 1)
            if all(abs(y_mid - prev) > 6.0 for prev in h_rules):
                h_rules.append(y_mid)
        else:
            for item in drw.get("items", []):
                if item and item[0] == "l" and len(item) >= 3:
                    p1, p2 = item[1], item[2]
                    if abs(p2.x - p1.x) >= min_width and abs(p2.y - p1.y) <= 2.5:
                        y_mid = round((float(p1.y) + float(p2.y)) / 2.0, 1)
                        if all(abs(y_mid - prev) > 6.0 for prev in h_rules):
                            h_rules.append(y_mid)
    return len(h_rules) >= min_rules


def _extract_with_pymupdf(
    page: fitz.Page,
    page_number: int,
    config: ExtractionConfig,
    table_captions: list[DetectedCaption],
    figure_captions: list[DetectedCaption],
) -> tuple[list[RawTableCandidate], list[str]]:
    """Extract tables from a single page using PyMuPDF's built-in table finder."""
    candidates: list[RawTableCandidate] = []
    warnings: list[str] = []

    if not hasattr(page, "find_tables"):
        return [], ["Installed PyMuPDF version does not support find_tables(). Upgrade to >= 1.23."]

    strategies = [("lines_strict", "PyMuPDF"), ("lines", "PyMuPDF")]
    # Only allow pure 'text' fallback when the page actually has a Table caption
    if config.detect_borderless and (table_captions or not config.strict_table_only):
        strategies.append(("text", "PyMuPDF (text)"))

    found_any_lined = False
    for strategy, label in strategies:
        if strategy == "text" and found_any_lined:
            continue
        try:
            finder = page.find_tables(strategy=strategy)
            tbl_list = getattr(finder, "tables", None) or []
        except Exception as exc:
            warnings.append(f"PyMuPDF ({strategy}) error on page {page_number}: {exc}")
            continue

        for tbl in tbl_list:
            try:
                raw_rows = tbl.extract()
            except Exception as exc:
                warnings.append(f"PyMuPDF extract error on page {page_number}: {exc}")
                continue
            cleaned, _, merged_hint = clean_table_rows(raw_rows, preserve_empty=config.preserve_empty_cells)
            bbox = tuple(float(v) for v in tbl.bbox) if getattr(tbl, "bbox", None) else None
            cand = RawTableCandidate(
                rows=cleaned,
                page_number=page_number,
                method=label,
                bbox=bbox,
                has_merged_cells_hint=merged_hint,
            )
            if _is_valid_candidate(cand, config, table_captions, figure_captions):
                candidates.append(cand)
                if strategy in ("lines_strict", "lines"):
                    found_any_lined = True

    return candidates, warnings


def _extract_with_pdfplumber_page(
    fitz_page: fitz.Page,
    plumber_page,
    page_number: int,
    config: ExtractionConfig,
    table_captions: list[DetectedCaption],
    figure_captions: list[DetectedCaption],
) -> tuple[list[RawTableCandidate], list[str]]:
    """Extract bordered and academic booktabs/borderless tables via pdfplumber."""
    candidates: list[RawTableCandidate] = []
    warnings: list[str] = []

    strategies: list[tuple[str, dict]] = [
        (
            "pdfplumber (lines)",
            {
                "vertical_strategy": "lines",
                "horizontal_strategy": "lines",
                "snap_tolerance": 4,
                "join_tolerance": 4,
            },
        ),
    ]
    if config.detect_borderless:
        # Academic booktabs style — only run if the page actually has >= 2 long horizontal rules
        if _page_has_booktabs_rules(fitz_page) or table_captions:
            strategies.append(
                (
                    "pdfplumber (lines+text)",
                    {
                        "vertical_strategy": "text",
                        "horizontal_strategy": "lines",
                        "snap_tolerance": 4,
                        "text_x_tolerance": 3,
                        "text_y_tolerance": 3,
                    },
                )
            )
        # Pure borderless text fallback — only when page explicitly has a Table caption
        if table_captions or not config.strict_table_only:
            strategies.append(
                (
                    "pdfplumber (text)",
                    {
                        "vertical_strategy": "text",
                        "horizontal_strategy": "text",
                        "text_x_tolerance": 3,
                        "text_y_tolerance": 3,
                        "intersection_tolerance": 5,
                    },
                )
            )

    found_lines_table = False
    for label, settings in strategies:
        if label == "pdfplumber (text)" and found_lines_table:
            continue
        try:
            found_tables = plumber_page.find_tables(table_settings=settings) or []
        except Exception as exc:
            warnings.append(f"{label} error on page {page_number}: {exc}")
            continue

        for tbl in found_tables:
            try:
                raw_rows = tbl.extract()
            except Exception as exc:
                warnings.append(f"{label} cell extract error on page {page_number}: {exc}")
                continue

            cleaned, _, merged_hint = clean_table_rows(raw_rows, preserve_empty=config.preserve_empty_cells)
            try:
                if hasattr(tbl, "cells") and tbl.cells:
                    heights = [round(c[3] - c[1], 1) for c in tbl.cells if c]
                    if heights and max(heights) > min(heights) * 1.9 and len(set(heights)) >= 2:
                        merged_hint = True
            except Exception:
                pass

            bbox = tuple(float(v) for v in tbl.bbox) if getattr(tbl, "bbox", None) else None
            cand = RawTableCandidate(
                rows=cleaned,
                page_number=page_number,
                method=label,
                bbox=bbox,
                has_merged_cells_hint=merged_hint,
            )
            if _is_valid_candidate(cand, config, table_captions, figure_captions):
                candidates.append(cand)
                if label == "pdfplumber (lines)":
                    found_lines_table = True

    return candidates, warnings


def _extract_with_camelot(
    pdf_path: Path,
    page_number: int,
    page_height: float,
    config: ExtractionConfig,
    table_captions: list[DetectedCaption],
    figure_captions: list[DetectedCaption],
    run_stream: bool = True,
) -> tuple[list[RawTableCandidate], list[str]]:
    """Extract tables from a single page using Camelot (lattice + optional stream).

    Converts Camelot's bottom-left bounding box origin to PyMuPDF's top-left origin.
    """
    candidates: list[RawTableCandidate] = []
    warnings: list[str] = []

    if not is_module_installed("camelot"):
        return [], []

    try:
        import camelot  # type: ignore
    except Exception as exc:
        return [], [f"Camelot import failed: {exc}"]

    flavors = ["lattice"]
    # Only invoke stream when page actually contains a Table caption (or strict mode disabled)
    if run_stream and config.detect_borderless and (table_captions or not config.strict_table_only):
        flavors.append("stream")

    for flavor in flavors:
        try:
            try:
                tables = camelot.read_pdf(
                    str(pdf_path),
                    pages=str(page_number),
                    flavor=flavor,
                    backend="pdfium",
                )
            except TypeError:
                tables = camelot.read_pdf(
                    str(pdf_path),
                    pages=str(page_number),
                    flavor=flavor,
                )
        except Exception as exc:
            err_msg = str(exc)
            if "ghostscript" in err_msg.lower() or "gs" in err_msg.lower():
                warnings.append(
                    f"Camelot ({flavor}) skipped on page {page_number}: Ghostscript not available."
                )
            else:
                warnings.append(f"Camelot ({flavor}) error on page {page_number}: {err_msg[:180]}")
            continue

        for tbl in tables:
            try:
                df = tbl.df
                raw_rows = df.values.tolist()
            except Exception:
                continue

            cleaned, _, merged_hint = clean_table_rows(raw_rows, preserve_empty=config.preserve_empty_cells)
            bbox: Optional[tuple[float, float, float, float]] = None
            raw_bbox = getattr(tbl, "_bbox", None)
            if raw_bbox and len(raw_bbox) == 4:
                x0, y0, x1, y1 = (float(v) for v in raw_bbox)
                bbox = (x0, max(0.0, page_height - y1), x1, max(0.0, page_height - y0))

            cand = RawTableCandidate(
                rows=cleaned,
                page_number=page_number,
                method=f"Camelot ({flavor})",
                bbox=bbox,
                has_merged_cells_hint=merged_hint,
            )
            if _is_valid_candidate(cand, config, table_captions, figure_captions):
                candidates.append(cand)

    return candidates, warnings


def _select_best_candidates_for_page(
    candidates: list[RawTableCandidate],
    captions: list[DetectedCaption],
) -> list[RawTableCandidate]:
    """Cluster overlapping table detections on one page and keep the best per region."""
    if not candidates:
        return []

    scored = [(cand, _score_candidate(cand, captions)) for cand in candidates]
    scored.sort(key=lambda item: item[1], reverse=True)

    selected: list[RawTableCandidate] = []
    for cand, score in scored:
        if score < 0.45:
            continue
        is_overlapping = False
        for chosen in selected:
            if cand.bbox and chosen.bbox:
                iou = bbox_iou(cand.bbox, chosen.bbox)
                overlap_min = bbox_overlap_min_ratio(cand.bbox, chosen.bbox)
                if iou >= 0.35 or overlap_min >= 0.55:
                    is_overlapping = True
                    break
            else:
                # Without bbox, compare exact first-row + shape similarity
                if (
                    cand.rows
                    and chosen.rows
                    and len(cand.rows) == len(chosen.rows)
                    and cand.rows[0] == chosen.rows[0]
                ):
                    is_overlapping = True
                    break
        if not is_overlapping:
            selected.append(cand)

    # Sort top-to-bottom in reading order
    selected.sort(key=lambda c: (c.bbox[1] if c.bbox else 0.0, c.bbox[0] if c.bbox else 0.0))
    return selected


def _build_extracted_table(
    candidate: RawTableCandidate,
    caption: Optional[DetectedCaption],
    auto_seq: int,
    fitz_page: Optional[fitz.Page] = None,
) -> ExtractedTable:
    """Convert a winning RawTableCandidate into a validated ExtractedTable with optional PNG crop."""
    rows = candidate.rows
    if rows:
        header_raw = rows[0]
        data_rows = rows[1:] if len(rows) > 1 else []
        headers = make_unique_headers(header_raw)
        df = pd.DataFrame(data_rows, columns=headers, dtype="object")
        for col in df.columns:
            df[col] = df[col].map(lambda v: "" if v is None else str(v))
        raw_row_lengths = [len(r) for r in rows]
    else:
        # Placeholder for an embedded table image detected when Tesseract is unavailable
        headers = []
        df = pd.DataFrame(dtype="object")
        raw_row_lengths = []

    if caption is not None:
        table_num = caption.table_number
        table_id = f"Table {table_num}"
        caption_text = caption.full_text
    else:
        table_num = None
        table_id = f"Table_P{candidate.page_number}_{auto_seq}"
        caption_text = ""

    # Render clean cropped visual image of the table region
    crop_png = candidate.image_png_bytes
    if crop_png is None and fitz_page is not None and candidate.bbox is not None:
        try:
            crop_png = render_bbox_to_png_bytes(fitz_page, candidate.bbox, dpi=180, pad=8.0)
        except Exception:
            crop_png = None

    tbl = ExtractedTable(
        table_id=table_id,
        table_number=table_num,
        caption=caption_text,
        page_numbers=[candidate.page_number],
        dataframe=df,
        extraction_method=candidate.method,
        bbox=candidate.bbox,
        ocr_used=candidate.ocr_used,
        has_merged_cells_hint=candidate.has_merged_cells_hint,
        is_table_image=candidate.is_table_image,
        image_png_bytes=crop_png,
        raw_row_count=len(rows),
        raw_col_count=len(headers),
        warnings=list(candidate.warnings),
    )

    if candidate.is_table_image and not rows:
        tbl.validation_status = "Needs Review"
        tbl.estimated_confidence = 0.0
    else:
        validate_table(
            tbl,
            raw_row_lengths=raw_row_lengths,
            ocr_mean_confidence=candidate.ocr_mean_confidence,
        )
    return tbl


def extract_tables_from_page(
    pdf_path: Path,
    fitz_page: fitz.Page,
    plumber_page,
    page_number: int,
    is_scanned: bool,
    config: ExtractionConfig,
    figure_bboxes_to_skip: Optional[list[tuple[float, float, float, float]]] = None,
) -> tuple[list[ExtractedTable], list[str]]:
    """Run strict, table-only hybrid extraction for a single page."""
    page_warnings: list[str] = []
    candidates: list[RawTableCandidate] = []
    captions = extract_captions_from_page(fitz_page, page_number) if not is_scanned else []
    figure_captions = extract_figure_captions_from_page(fitz_page, page_number) if not is_scanned else []

    if is_scanned:
        if not config.use_ocr:
            page_warnings.append(
                f"Page {page_number} appears scanned/image-based, but OCR is disabled in settings."
            )
            return [], page_warnings
        ocr_candidates, ocr_msgs = extract_tables_from_scanned_page(
            fitz_page,
            dpi=config.ocr_dpi,
            language=config.ocr_language,
        )
        page_warnings.extend(ocr_msgs)
        for oc in ocr_candidates:
            cleaned, _, merged_hint = clean_table_rows(oc.rows, preserve_empty=config.preserve_empty_cells)
            cand = RawTableCandidate(
                rows=cleaned,
                page_number=page_number,
                method=oc.method,
                bbox=oc.bbox_pdf,
                has_merged_cells_hint=merged_hint,
                ocr_used=True,
                ocr_mean_confidence=oc.mean_ocr_confidence,
                is_table_image=True,
                warnings=list(oc.warnings),
            )
            if _is_valid_candidate(cand, config, captions, figure_captions):
                candidates.append(cand)
    else:
        # 1. PyMuPDF
        if config.use_pymupdf:
            c_fitz, w_fitz = _extract_with_pymupdf(
                fitz_page, page_number, config, captions, figure_captions
            )
            candidates.extend(c_fitz)
            page_warnings.extend(w_fitz)

        # 2. pdfplumber
        if config.use_pdfplumber and plumber_page is not None:
            c_pp, w_pp = _extract_with_pdfplumber_page(
                fitz_page, plumber_page, page_number, config, captions, figure_captions
            )
            candidates.extend(c_pp)
            page_warnings.extend(w_pp)

        # 3. Camelot fallback — run only when a Table caption is still unmatched OR
        # when non-strict mode is requested (prevents prose-only pages from being scraped).
        should_run_camelot = config.use_camelot and (
            (captions and len(candidates) < len(captions))
            or any(c.method.endswith("(text)") for c in candidates)
            or (not config.strict_table_only and not candidates)
        )
        if should_run_camelot:
            c_cam, w_cam = _extract_with_camelot(
                pdf_path=pdf_path,
                page_number=page_number,
                page_height=float(fitz_page.rect.height),
                config=config,
                table_captions=captions,
                figure_captions=figure_captions,
                run_stream=config.detect_borderless,
            )
            candidates.extend(c_cam)
            page_warnings.extend(w_cam)

    selected = _select_best_candidates_for_page(candidates, captions)

    # Also detect embedded raster images formatted as tables (OpenCV grid check)
    if not is_scanned and config.detect_table_images:
        existing_bboxes = [c.bbox for c in selected if c.bbox is not None]
        fig_skip = list(figure_bboxes_to_skip or [])
        img_tables, img_warnings = extract_embedded_table_images_from_page(
            fitz_page,
            existing_table_bboxes=existing_bboxes,
            figure_bboxes_to_skip=fig_skip,
            dpi=min(250, config.ocr_dpi),
            language=config.ocr_language,
        )
        page_warnings.extend(img_warnings)
        for oc, crop_png in img_tables:
            cleaned, _, merged_hint = (
                clean_table_rows(oc.rows, preserve_empty=config.preserve_empty_cells)
                if oc.rows
                else ([], [], False)
            )
            cand = RawTableCandidate(
                rows=cleaned,
                page_number=page_number,
                method=oc.method,
                bbox=oc.bbox_pdf,
                has_merged_cells_hint=merged_hint,
                ocr_used=bool(cleaned),
                ocr_mean_confidence=oc.mean_ocr_confidence if cleaned else None,
                is_table_image=True,
                image_png_bytes=crop_png,
                warnings=list(oc.warnings),
            )
            if _is_valid_candidate(cand, config, captions, figure_captions):
                selected.append(cand)
        selected.sort(key=lambda c: (c.bbox[1] if c.bbox else 0.0, c.bbox[0] if c.bbox else 0.0))

    # Match captions strictly once per page
    used_caption_indices: set[int] = set()
    extracted: list[ExtractedTable] = []
    auto_seq = 1
    for cand in selected:
        matched_cap, cap_idx = match_caption_to_table(cand.bbox, captions, used_caption_indices)
        if cap_idx is not None:
            used_caption_indices.add(cap_idx)
        tbl = _build_extracted_table(cand, matched_cap, auto_seq, fitz_page=fitz_page)
        if matched_cap is None:
            auto_seq += 1
        extracted.append(tbl)

    return extracted, page_warnings


def _headers_match(cols_a: list[str], cols_b: list[str]) -> bool:
    """Check whether two column header lists are substantially identical."""
    if len(cols_a) != len(cols_b):
        return False
    matches = 0
    for a, b in zip(cols_a, cols_b):
        na = re.sub(r"\s+", " ", clean_cell_text(a).lower())
        nb = re.sub(r"\s+", " ", clean_cell_text(b).lower())
        if na == nb and na != "":
            matches += 1
    return matches >= max(2, int(len(cols_a) * 0.7))


def merge_multipage_tables(tables: list[ExtractedTable]) -> list[ExtractedTable]:
    """Merge consecutive tables that continue across page breaks.

    Two tables are merged only when strong evidence exists:
    - They lie on consecutive pages (p and p + 1).
    - Same number of columns.
    - Either:
      (a) The next table's caption/number explicitly matches the previous table
          with a '(continued)' indicator (or identical Table N), OR
      (b) The next table has NO caption, sits near the top of the page, AND
          repeats the exact same column headers (or aligns horizontally with the previous table).
    """
    if len(tables) <= 1:
        return tables

    ordered = sorted(tables, key=lambda t: (t.primary_page, t.bbox[1] if t.bbox else 0.0))
    merged: list[ExtractedTable] = []

    for curr in ordered:
        if not merged:
            merged.append(curr)
            continue

        prev = merged[-1]
        if prev.dataframe.empty or curr.dataframe.empty:
            merged.append(curr)
            continue
        is_consecutive = curr.primary_page == prev.page_numbers[-1] + 1
        same_cols = curr.col_count == prev.col_count and curr.col_count >= 2

        if not (is_consecutive and same_cols):
            merged.append(curr)
            continue

        curr_is_cont = bool(re.search(r"\bcont(?:inued|\.)\b", curr.caption or "", re.IGNORECASE))
        same_table_num = (
            prev.table_number is not None
            and curr.table_number is not None
            and prev.table_number.lower() == curr.table_number.lower()
        )
        header_repeat = _headers_match(list(prev.dataframe.columns), list(curr.dataframe.columns))
        near_top = curr.bbox is None or curr.bbox[1] < 210.0

        # Also catch continuation without repeated header when explicitly marked "(continued)"
        if (same_table_num and curr_is_cont) or (same_table_num and header_repeat) or (
            not curr.caption and near_top and header_repeat
        ):
            # Build continuation DataFrame
            if header_repeat:
                cont_df = curr.dataframe.copy()
                cont_df.columns = list(prev.dataframe.columns)
            else:
                # First row of continuation is actually data, not a repeated header!
                first_data_row = pd.DataFrame(
                    [list(curr.dataframe.columns)],
                    columns=list(prev.dataframe.columns),
                    dtype="object",
                )
                body_copy = curr.dataframe.copy()
                body_copy.columns = list(prev.dataframe.columns)
                cont_df = pd.concat([first_data_row, body_copy], ignore_index=True)

            combined_df = pd.concat([prev.dataframe, cont_df], ignore_index=True)
            prev.dataframe = combined_df
            for p in curr.page_numbers:
                if p not in prev.page_numbers:
                    prev.page_numbers.append(p)
            prev.page_numbers.sort()
            prev.is_multipage = True
            prev.ocr_used = prev.ocr_used or curr.ocr_used
            prev.has_merged_cells_hint = prev.has_merged_cells_hint or curr.has_merged_cells_hint
            if curr.extraction_method != prev.extraction_method:
                prev.extraction_method = f"{prev.extraction_method} + {curr.extraction_method}"
            prev.warnings.extend(curr.warnings)
            prev.warnings.append(
                f"Merged continuation table from Page {curr.primary_page} into {prev.table_id}."
            )
            validate_table(prev)
        else:
            merged.append(curr)

    return merged
