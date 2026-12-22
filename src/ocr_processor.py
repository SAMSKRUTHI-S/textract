"""OCR-based table extraction for scanned or image-based PDF pages.

Uses PyMuPDF for high-DPI page rendering, OpenCV for image preprocessing and
table grid/region detection, and Tesseract OCR (pytesseract) for text recognition.
Gracefully reports unavailability when Tesseract is not installed on Windows.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import Optional

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 (avoids deprecation warning)
except ImportError:  # pragma: no cover
    import fitz  # type: ignore
import numpy as np
from PIL import Image

from src.utils import clean_cell_text, find_tesseract_executable, is_module_installed

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore
    _HAS_CV2 = False


@dataclass
class OCRTableCandidate:
    """Raw table candidate extracted from a scanned page via OCR."""

    rows: list[list[str]]
    bbox_pdf: tuple[float, float, float, float]  # converted back to PDF points
    method: str  # "Tesseract OCR (Grid)" or "Tesseract OCR (Layout)"
    mean_ocr_confidence: float = 0.0  # 0..100 from Tesseract image_to_data
    warnings: list[str] = field(default_factory=list)


def is_ocr_available() -> tuple[bool, str]:
    """Return (available, human-readable status message) for Tesseract OCR."""
    if not is_module_installed("pytesseract"):
        return False, "Python package 'pytesseract' is not installed. Run: pip install pytesseract"
    exe = find_tesseract_executable()
    if not exe:
        return (
            False,
            "Tesseract OCR executable was not found on PATH or standard Windows folders "
            "(e.g. C:\\Program Files\\Tesseract-OCR\\tesseract.exe). "
            "Install Tesseract OCR to process scanned pages.",
        )
    return True, f"Tesseract OCR available at: {exe}"


def _configure_pytesseract():
    """Import pytesseract and bind the detected Windows/system Tesseract path."""
    import pytesseract  # type: ignore

    exe = find_tesseract_executable()
    if exe:
        pytesseract.pytesseract.tesseract_cmd = exe
    return pytesseract


def preprocess_image_for_ocr(pil_image: Image.Image) -> np.ndarray:
    """Preprocess a scanned page image (grayscale, denoise, adaptive threshold)."""
    rgb = np.array(pil_image.convert("RGB"))
    if not _HAS_CV2:
        # Lightweight PIL fallback without OpenCV
        gray = np.array(pil_image.convert("L"))
        return gray

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Mild bilateral/median denoising reduces scan speckles without blurring decimals/dots
    denoised = cv2.medianBlur(gray, 3)
    # Adaptive thresholding handles uneven lighting / shadows on scanned pages
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return binary


def _detect_grid_cells_opencv(
    binary_img: np.ndarray,
) -> list[tuple[tuple[int, int, int, int], list[list[tuple[int, int, int, int]]]]]:
    """Detect bordered table grids using morphological line extraction.

    Returns list of (table_bbox_px, rows_of_cell_bboxes_px).
    """
    if not _HAS_CV2:
        return []

    inv = 255 - binary_img
    h, w = inv.shape[:2]

    # Extract horizontal and vertical lines
    h_kernel_len = max(25, w // 40)
    v_kernel_len = max(25, h // 45)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_len))

    h_lines = cv2.dilate(cv2.erode(inv, h_kernel, iterations=2), h_kernel, iterations=2)
    v_lines = cv2.dilate(cv2.erode(inv, v_kernel, iterations=2), v_kernel, iterations=2)

    grid = cv2.add(h_lines, v_lines)
    grid = cv2.dilate(grid, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1)

    contours, _ = cv2.findContours(grid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected_tables = []

    for cnt in contours:
        x, y, tw, th = cv2.boundingRect(cnt)
        if tw < w * 0.2 or th < h * 0.05:
            continue

        # Find cell intersections inside this table ROI
        roi_h = h_lines[y : y + th, x : x + tw]
        roi_v = v_lines[y : y + th, x : x + tw]

        # Project horizontal/vertical lines to get row/column boundary coordinates
        row_proj = np.sum(roi_h > 0, axis=1)
        col_proj = np.sum(roi_v > 0, axis=0)

        row_bounds = _collapse_projection_peaks(np.where(row_proj > tw * 0.45)[0])
        col_bounds = _collapse_projection_peaks(np.where(col_proj > th * 0.45)[0])

        if len(row_bounds) < 3 or len(col_bounds) < 3:
            continue

        rows_of_cells: list[list[tuple[int, int, int, int]]] = []
        for r_i in range(len(row_bounds) - 1):
            y0, y1 = row_bounds[r_i], row_bounds[r_i + 1]
            if y1 - y0 < 12:
                continue
            row_cells = []
            for c_i in range(len(col_bounds) - 1):
                x0, x1 = col_bounds[c_i], col_bounds[c_i + 1]
                if x1 - x0 < 12:
                    continue
                row_cells.append((x + x0, y + y0, x + x1, y + y1))
            if row_cells:
                rows_of_cells.append(row_cells)

        if len(rows_of_cells) >= 2 and all(len(r) >= 2 for r in rows_of_cells):
            detected_tables.append(((x, y, x + tw, y + th), rows_of_cells))

    detected_tables.sort(key=lambda item: item[0][1])
    return detected_tables


def _collapse_projection_peaks(indices: np.ndarray, min_gap: int = 8) -> list[int]:
    """Merge adjacent line pixels into single representative coordinates."""
    if len(indices) == 0:
        return []
    groups: list[list[int]] = [[int(indices[0])]]
    for idx in indices[1:]:
        val = int(idx)
        if val - groups[-1][-1] <= min_gap:
            groups[-1].append(val)
        else:
            groups.append([val])
    return [int(round(sum(g) / len(g))) for g in groups]


def _extract_grid_table_via_ocr(
    gray_img: np.ndarray,
    rows_of_cells: list[list[tuple[int, int, int, int]]],
    pytesseract,
    language: str,
) -> tuple[list[list[str]], float]:
    """OCR each detected cell independently for bordered scanned tables."""
    extracted_rows: list[list[str]] = []
    confidences: list[float] = []
    pad = 3
    img_h, img_w = gray_img.shape[:2]

    for row in rows_of_cells:
        out_row: list[str] = []
        for x0, y0, x1, y1 in row:
            cx0 = max(0, x0 + pad)
            cy0 = max(0, y0 + pad)
            cx1 = min(img_w, x1 - pad)
            cy1 = min(img_h, y1 - pad)
            if cx1 <= cx0 or cy1 <= cy0:
                out_row.append("")
                continue

            crop = gray_img[cy0:cy1, cx0:cx1]
            # Add white quiet zone around cell for better Tesseract accuracy
            crop_padded = np.pad(crop, ((8, 8), (8, 8)), mode="constant", constant_values=255)
            data = pytesseract.image_to_data(
                crop_padded,
                lang=language,
                config="--oem 3 --psm 6",
                output_type=pytesseract.Output.DICT,
            )
            words: list[str] = []
            for text, conf in zip(data.get("text", []), data.get("conf", [])):
                tok = str(text).strip()
                try:
                    c_val = float(conf)
                except (TypeError, ValueError):
                    c_val = -1.0
                if tok and c_val >= 0:
                    words.append(tok)
                    confidences.append(c_val)
            out_row.append(clean_cell_text(" ".join(words)))
        extracted_rows.append(out_row)

    mean_conf = float(sum(confidences) / len(confidences)) if confidences else 0.0
    return extracted_rows, mean_conf


def _cluster_ocr_words_into_rows(
    ocr_data: dict,
    y_tolerance: float = 12.0,
) -> tuple[list[list[dict]], float]:
    """Group Tesseract image_to_data words into horizontal visual lines."""
    words: list[dict] = []
    confs: list[float] = []
    n = len(ocr_data.get("text", []))
    for i in range(n):
        raw = str(ocr_data["text"][i]).strip()
        if not raw:
            continue
        try:
            conf = float(ocr_data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 20:
            continue
        x = float(ocr_data["left"][i])
        y = float(ocr_data["top"][i])
        w = float(ocr_data["width"][i])
        h = float(ocr_data["height"][i])
        words.append(
            {
                "text": raw,
                "x0": x,
                "y0": y,
                "x1": x + w,
                "y1": y + h,
                "yc": y + h / 2.0,
                "conf": conf,
            }
        )
        confs.append(conf)

    if not words:
        return [], 0.0

    words.sort(key=lambda d: (d["yc"], d["x0"]))
    lines: list[list[dict]] = []
    for word in words:
        if not lines:
            lines.append([word])
            continue
        prev_yc = sum(w["yc"] for w in lines[-1]) / len(lines[-1])
        if abs(word["yc"] - prev_yc) <= y_tolerance:
            lines[-1].append(word)
        else:
            lines.append([word])

    for line in lines:
        line.sort(key=lambda d: d["x0"])

    mean_conf = float(sum(confs) / len(confs)) if confs else 0.0
    return lines, mean_conf


def _group_line_words_into_cells(line: list[dict], gap_threshold: float = 28.0) -> list[dict]:
    """Merge horizontally close OCR words into cell tokens."""
    if not line:
        return []
    cells: list[dict] = [
        {
            "text": line[0]["text"],
            "x0": line[0]["x0"],
            "x1": line[0]["x1"],
            "y0": line[0]["y0"],
            "y1": line[0]["y1"],
        }
    ]
    for w in line[1:]:
        gap = w["x0"] - cells[-1]["x1"]
        if gap <= gap_threshold:
            cells[-1]["text"] += " " + w["text"]
            cells[-1]["x1"] = max(cells[-1]["x1"], w["x1"])
            cells[-1]["y0"] = min(cells[-1]["y0"], w["y0"])
            cells[-1]["y1"] = max(cells[-1]["y1"], w["y1"])
        else:
            cells.append(
                {
                    "text": w["text"],
                    "x0": w["x0"],
                    "x1": w["x1"],
                    "y0": w["y0"],
                    "y1": w["y1"],
                }
            )
    return cells


def _extract_layout_tables_via_ocr(
    binary_img: np.ndarray,
    pytesseract,
    language: str,
    scale_x: float,
    scale_y: float,
) -> list[OCRTableCandidate]:
    """Fallback OCR table extractor for borderless scanned pages."""
    ocr_data = pytesseract.image_to_data(
        binary_img,
        lang=language,
        config="--oem 3 --psm 6",
        output_type=pytesseract.Output.DICT,
    )
    lines, mean_conf = _cluster_ocr_words_into_rows(ocr_data, y_tolerance=12.0)
    if len(lines) < 2:
        return []

    # Group consecutive lines that have >= 2 distinct horizontal cell clusters
    cell_lines = [_group_line_words_into_cells(line, gap_threshold=32.0) for line in lines]

    blocks: list[list[list[dict]]] = []
    current_block: list[list[dict]] = []
    for cl in cell_lines:
        if len(cl) >= 2:
            current_block.append(cl)
        else:
            if len(current_block) >= 2:
                blocks.append(current_block)
            current_block = []
    if len(current_block) >= 2:
        blocks.append(current_block)

    candidates: list[OCRTableCandidate] = []
    for block in blocks:
        # Compute column x-centers from all cells in block
        all_x0 = sorted(c["x0"] for row in block for c in row)
        col_anchors: list[float] = []
        for x0 in all_x0:
            if not col_anchors or x0 - col_anchors[-1] > 45.0:
                col_anchors.append(x0)
        if len(col_anchors) < 2:
            continue

        rows: list[list[str]] = []
        bx0 = min(c["x0"] for row in block for c in row)
        by0 = min(c["y0"] for row in block for c in row)
        bx1 = max(c["x1"] for row in block for c in row)
        by1 = max(c["y1"] for row in block for c in row)

        for row in block:
            aligned = [""] * len(col_anchors)
            for cell in row:
                # Assign to closest anchor
                col_idx = min(range(len(col_anchors)), key=lambda i: abs(cell["x0"] - col_anchors[i]))
                if aligned[col_idx]:
                    aligned[col_idx] = clean_cell_text(f"{aligned[col_idx]} {cell['text']}")
                else:
                    aligned[col_idx] = clean_cell_text(cell["text"])
            rows.append(aligned)

        candidates.append(
            OCRTableCandidate(
                rows=rows,
                bbox_pdf=(bx0 * scale_x, by0 * scale_y, bx1 * scale_x, by1 * scale_y),
                method="Tesseract OCR (Layout)",
                mean_ocr_confidence=round(mean_conf, 1),
                warnings=[
                    "Extracted via Tesseract OCR layout analysis without visible borders. "
                    "Manual verification of values and column alignment is strongly recommended."
                ],
            )
        )

    return candidates


def extract_tables_from_scanned_page(
    page: fitz.Page,
    dpi: int = 300,
    language: str = "eng",
) -> tuple[list[OCRTableCandidate], list[str]]:
    """Render a scanned PDF page and attempt OCR table extraction.

    Returns (list_of_candidates, warnings_or_errors).
    """
    available, status_msg = is_ocr_available()
    if not available:
        return [], [status_msg]

    try:
        pytesseract = _configure_pytesseract()
    except Exception as exc:
        return [], [f"Failed to initialize Tesseract OCR: {exc}"]

    try:
        scale = dpi / 72.0
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        pil_img = Image.open(io.BytesIO(pix.tobytes("png")))
    except Exception as exc:
        return [], [f"Failed to render page {page.number + 1} for OCR: {exc}"]

    scale_x = float(page.rect.width) / max(pil_img.width, 1)
    scale_y = float(page.rect.height) / max(pil_img.height, 1)

    warnings: list[str] = []
    try:
        binary = preprocess_image_for_ocr(pil_img)
        gray = np.array(pil_img.convert("L"))
    except Exception as exc:
        return [], [f"Image preprocessing failed on page {page.number + 1}: {exc}"]

    # 1. Try bordered grid detection via OpenCV + per-cell Tesseract OCR
    try:
        grid_tables = _detect_grid_cells_opencv(binary)
    except Exception as exc:
        grid_tables = []
        warnings.append(f"OpenCV grid detection error on page {page.number + 1}: {exc}")

    candidates: list[OCRTableCandidate] = []
    if grid_tables:
        for (x0, y0, x1, y1), rows_of_cells in grid_tables:
            try:
                rows, mean_conf = _extract_grid_table_via_ocr(gray, rows_of_cells, pytesseract, language)
                if rows and any(any(cell for cell in r) for r in rows):
                    candidates.append(
                        OCRTableCandidate(
                            rows=rows,
                            bbox_pdf=(x0 * scale_x, y0 * scale_y, x1 * scale_x, y1 * scale_y),
                            method="Tesseract OCR (Grid)",
                            mean_ocr_confidence=round(mean_conf, 1),
                            warnings=[
                                "Extracted via Tesseract OCR (grid-based). "
                                "OCR can misread decimals, minus signs, or symbols—please verify manually."
                            ],
                        )
                    )
            except Exception as exc:
                warnings.append(f"OCR cell extraction failed on page {page.number + 1}: {exc}")

    # 2. Fallback to layout-based OCR if no bordered tables found
    if not candidates:
        try:
            layout_candidates = _extract_layout_tables_via_ocr(
                binary, pytesseract, language, scale_x, scale_y
            )
            candidates.extend(layout_candidates)
        except Exception as exc:
            warnings.append(f"OCR layout fallback failed on page {page.number + 1}: {exc}")

    if not candidates and not warnings:
        warnings.append(
            f"OCR ran on page {page.number + 1} but did not detect a reliable table structure."
        )

    return candidates, warnings


def image_looks_like_table_grid(pil_image: Image.Image) -> tuple[bool, list[list[tuple[int, int, int, int]]]]:
    """Use OpenCV morphological line detection to check if an image is in table-grid format.

    Returns (is_table_grid, rows_of_cell_bboxes_for_largest_grid).
    Rejects photos, bar charts, and architecture flowcharts lacking regular row/col grids.
    """
    if not _HAS_CV2:
        return False, []
    binary = preprocess_image_for_ocr(pil_image)
    grids = _detect_grid_cells_opencv(binary)
    if not grids:
        return False, []
    # Pick the largest detected grid and ensure it has regular aligned rows/columns
    _, rows_of_cells = max(grids, key=lambda g: len(g[1]) * len(g[1][0]))
    if len(rows_of_cells) < 2:
        return False, []
    col_counts = [len(r) for r in rows_of_cells]
    if min(col_counts) < 2 or len(set(col_counts)) > 2:
        return False, []
    # Extra check: reject flowcharts/boxes with giant sparse outer frames where average cell is huge
    h_img, w_img = binary.shape[:2]
    total_area = max(1, h_img * w_img)
    cell_areas = [
        (x1 - x0) * (y1 - y0) for r in rows_of_cells for (x0, y0, x1, y1) in r
    ]
    if cell_areas and (max(cell_areas) / total_area) > 0.45:
        return False, []
    return True, rows_of_cells


def extract_embedded_table_images_from_page(
    page: fitz.Page,
    existing_table_bboxes: list[tuple[float, float, float, float]],
    figure_bboxes_to_skip: list[tuple[float, float, float, float]],
    dpi: int = 250,
    language: str = "eng",
) -> tuple[list[tuple[OCRTableCandidate, bytes]], list[str]]:
    """Detect rasterized table-format images embedded inside a digital PDF page.

    Returns (list of (OCRTableCandidate, cropped_png_bytes), warnings).
    If Tesseract is not installed, `candidate.rows` is left empty with a clear warning
    instead of fabricating table values.
    """
    if not _HAS_CV2:
        return [], []

    try:
        img_infos = page.get_image_info(xrefs=False) or []
    except Exception:
        return [], []

    if not img_infos:
        return [], []

    rect = page.rect
    ocr_ready, ocr_status = is_ocr_available()
    pytesseract = None
    if ocr_ready:
        try:
            pytesseract = _configure_pytesseract()
        except Exception:
            ocr_ready = False

    found: list[tuple[OCRTableCandidate, bytes]] = []
    warnings: list[str] = []

    for info in img_infos:
        bb = info.get("bbox")
        if not bb or len(bb) != 4:
            continue
        x0, y0, x1, y1 = (float(v) for v in bb)
        # Skip tiny icons/logos
        if (x1 - x0) < 110 or (y1 - y0) < 45:
            continue
        # Skip if already extracted as a vector table
        if any(_simple_iou((x0, y0, x1, y1), tb) >= 0.30 for tb in existing_table_bboxes):
            continue
        # Skip if identified as a non-table Fig. N diagram/chart
        if any(_simple_iou((x0, y0, x1, y1), fb) >= 0.30 for fb in figure_bboxes_to_skip):
            continue

        clip = fitz.Rect(max(rect.x0, x0), max(rect.y0, y0), min(rect.x1, x1), min(rect.y1, y1))
        if clip.width < 100 or clip.height < 40:
            continue

        try:
            scale = dpi / 72.0
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
            png_bytes = pix.tobytes("png")
            pil_img = Image.open(io.BytesIO(png_bytes))
            is_grid, rows_of_cells = image_looks_like_table_grid(pil_img)
        except Exception:
            continue

        if not is_grid:
            continue

        if ocr_ready and pytesseract is not None:
            try:
                gray = np.array(pil_img.convert("L"))
                rows, mean_conf = _extract_grid_table_via_ocr(gray, rows_of_cells, pytesseract, language)
                if rows and any(any(c for c in r) for r in rows):
                    found.append(
                        (
                            OCRTableCandidate(
                                rows=rows,
                                bbox_pdf=(x0, y0, x1, y1),
                                method="Tesseract OCR (Table Image)",
                                mean_ocr_confidence=round(mean_conf, 1),
                                warnings=[
                                    "Detected embedded raster table image and extracted via Tesseract OCR. "
                                    "Manual verification of decimals, signs, and symbols is recommended."
                                ],
                            ),
                            png_bytes,
                        )
                    )
            except Exception as exc:
                warnings.append(f"OCR failed on embedded table image on page {page.number + 1}: {exc}")
        else:
            warnings.append(
                f"Page {page.number + 1} contains an embedded image in table-grid format, "
                f"but Tesseract OCR is not installed to digitize it. {ocr_status}"
            )
            found.append(
                (
                    OCRTableCandidate(
                        rows=[],
                        bbox_pdf=(x0, y0, x1, y1),
                        method="Embedded Table Image (OCR Needed)",
                        mean_ocr_confidence=0.0,
                        warnings=[
                            "Embedded image detected in table-grid format, but Tesseract OCR is not installed. "
                            "Install Tesseract OCR to extract text automatically; original table image is shown for reference."
                        ],
                    ),
                    png_bytes,
                )
            )

    return found, warnings


def _simple_iou(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
