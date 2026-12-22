"""Table caption detection, region geometry helpers, and prose filtering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 (avoids deprecation warning)
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

from src.utils import clean_cell_text

# Matches academic table captions such as:
# "Table 1: Compressive strength results"
# "TABLE II. Mix proportions"
# "Table 3A - Durability metrics"
# "Table 4 (continued)"
# "Tab. 5 Summary of specimens"
_CAPTION_REGEX = re.compile(
    r"^\s*(?:Table|TABLE|Tab\.)\s*"
    r"(?P<num>(?:\d+(?:\.\d+)?[A-Za-z]?)|(?:[IVXLCDM]{1,6}))"
    r"(?P<cont>\s*\(\s*(?:cont(?:inued|\.)?)\s*\))?"
    r"(?:\s*[:.\-–—]\s*|\s+)"
    r"(?P<title>.*)\s*$",
    re.IGNORECASE,
)

# Standalone "Table 2 (Continued)" or "Table 1" header lines
_CAPTION_SHORT_REGEX = re.compile(
    r"^\s*(?:Table|TABLE|Tab\.)\s*"
    r"(?P<num>(?:\d+(?:\.\d+)?[A-Za-z]?)|(?:[IVXLCDM]{1,6}))"
    r"(?P<cont>\s*\(\s*(?:cont(?:inued|\.)?)\s*\))?\s*[:.\-–—]?\s*$",
    re.IGNORECASE,
)

_CONT_REGEX = re.compile(r"\bcont(?:inued|\.)\b", re.IGNORECASE)

# Matches figure captions such as "Fig. 1. The DogID architecture." or "Figure 2: ..."
_FIGURE_CAPTION_REGEX = re.compile(
    r"^\s*(?:Fig\.|FIG\.|Figure|FIGURE)\s*"
    r"(?P<num>(?:\d+(?:\.\d+)?[A-Za-z]?)|(?:[IVXLCDM]{1,6}))"
    r"(?:\s*[:.\-–—]\s*|\s+)"
    r"(?P<title>.*)\s*$",
    re.IGNORECASE,
)

# Common English stopwords used to reject normal narrative paragraphs mistakenly split into columns
_ENGLISH_STOPWORDS = {
    "the", "and", "of", "to", "in", "a", "an", "is", "are", "was", "were", "be", "been",
    "being", "for", "with", "that", "this", "these", "those", "from", "by", "on", "at",
    "as", "it", "its", "or", "but", "not", "can", "may", "will", "would", "could", "should",
    "have", "has", "had", "do", "does", "did", "we", "our", "their", "they", "them", "he",
    "she", "which", "who", "when", "where", "while", "if", "then", "than", "also", "such",
    "into", "more", "most", "using", "used", "based", "there", "here", "both", "each",
    "under", "over", "between", "through", "during", "only", "very", "all", "any", "some",
    "no", "one", "two", "per", "because", "however", "therefore", "thus", "shows", "shown",
}

_EMAIL_OR_URL_RE = re.compile(r"(?:[\w.\-+]+@[\w\-]+\.[\w.\-]+|https?://\S+|doi\.org/\S+|www\.\S+)", re.IGNORECASE)
_REFERENCE_ENTRY_RE = re.compile(r"^\s*(?:\[\d+\]|\d{1,2}\.\s+[A-Z][a-z]+,\s+[A-Z]\.)", re.UNICODE)
_METRIC_TOKEN_RE = re.compile(
    r"(?:[+\-−±]?\d+(?:[.,]\d+)?\s*(?:%|MPa|kPa|GPa|mm|cm|m|kg|g|N|kN|°C|K|Hz|s|hr|min|psi|ksi|Pa|W|J|V|A|mol|μm|nm|dB|pp|C|m2/kg|m2/s|kOhm)?|"
    r"\d+(?:\.\d+)?[eE][+\-−]?\d+|[μσ]\s*=)",
    re.UNICODE,
)
_SECTION_HEADING_RE = re.compile(
    r"^\s*(?:abstract|keywords?|references?|conclusion|introduction|related work|discussion|limitations|future work)\s*[:.]?\s*$",
    re.IGNORECASE,
)

# Words commonly indicating prose references ("Table 1 shows...", "Table 2 lists...")
_PROSE_REF_VERBS = re.compile(
    r"^(?:shows|show|presents|present|summarizes|summarize|lists|list|compares|compare|"
    r"illustrates|illustrate|reports|report|displays|display|gives|give|indicates|indicate|"
    r"provides|provide|contains|contain|is|are|was|were|can|may|depicts|depict)\b",
    re.IGNORECASE,
)


@dataclass
class DetectedCaption:
    """A table caption located on a PDF page."""

    table_number: str
    full_text: str
    is_continuation: bool
    bbox: tuple[float, float, float, float]  # (x0, y0, x1, y1)
    page_number: int


def is_valid_caption_line(text: str) -> Optional[tuple[str, str, bool]]:
    """Check if a text line is a real table caption (not a body reference).

    Returns (table_number, clean_full_text, is_continuation) or None.
    """
    cleaned = clean_cell_text(text)
    if not cleaned or len(cleaned) > 320:
        return None

    m_short = _CAPTION_SHORT_REGEX.match(cleaned)
    if m_short:
        num = m_short.group("num").strip()
        cont = bool(m_short.group("cont"))
        return num, cleaned, cont

    m = _CAPTION_REGEX.match(cleaned)
    if not m:
        return None

    num = m.group("num").strip()
    title = (m.group("title") or "").strip()
    cont = bool(m.group("cont")) or bool(_CONT_REGEX.search(cleaned))

    # Avoid matching body text sentences like "Table 1 shows the results obtained..."
    if title and _PROSE_REF_VERBS.match(title):
        # Allow if there's an explicit colon/period right after the number (e.g. "Table 1: Is it...")
        separator_check = re.match(
            r"^\s*(?:Table|TABLE|Tab\.)\s*(?:\d+(?:\.\d+)?[A-Za-z]?|[IVXLCDM]{1,6})\s*[:.\-–—]",
            cleaned,
            re.IGNORECASE,
        )
        if not separator_check:
            return None

    # Avoid very long paragraph blocks falsely starting with "Table X ..."
    if len(title.split()) > 35:
        return None

    # Avoid matching citations like "Table 1 and Table 2..."
    if title.lower().startswith("and table ") or title.lower().startswith("through table "):
        return None

    return num, cleaned, cont


def extract_captions_from_page(page: fitz.Page, page_number: int) -> list[DetectedCaption]:
    """Locate all likely table captions and their bounding boxes on a page."""
    captions: list[DetectedCaption] = []
    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        return captions

    for block in blocks:
        # block = (x0, y0, x1, y1, text, block_no, block_type)
        if len(block) < 7 or block[6] != 0:  # text blocks only
            continue
        x0, y0, x1, y1, raw_text = block[:5]
        if not raw_text:
            continue

        lines = [ln.strip() for ln in str(raw_text).splitlines() if ln.strip()]
        if not lines:
            continue

        first_line = lines[0]
        # Sometimes caption number is alone on line 1 and title is on line 2
        parsed = is_valid_caption_line(first_line)
        if parsed is None:
            continue

        num, clean_first, is_cont = parsed
        # If the block has a short 2–3 line caption, join them cleanly
        if len(lines) <= 4 and all(len(ln) < 120 for ln in lines):
            joined = clean_cell_text(" ".join(lines))
            # Only join if it doesn't look like it bled into body prose with multiple sentences
            if joined.count(". ") <= 2 and len(joined) <= 280:
                full_text = joined
                is_cont = is_cont or bool(_CONT_REGEX.search(full_text))
            else:
                full_text = clean_first
        else:
            full_text = clean_first

        captions.append(
            DetectedCaption(
                table_number=num,
                full_text=full_text,
                is_continuation=is_cont,
                bbox=(float(x0), float(y0), float(x1), float(y1)),
                page_number=page_number,
            )
        )

    captions.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
    return captions


def extract_caption_texts_from_page(page: fitz.Page) -> list[str]:
    """Convenience helper returning just caption text strings on a page."""
    return [c.full_text for c in extract_captions_from_page(page, page.number + 1)]


def bbox_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Compute Intersection-over-Union (IoU) between two PDF bounding boxes."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter_w = max(0.0, ix1 - ix0)
    inter_h = max(0.0, iy1 - iy0)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def bbox_overlap_min_ratio(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Intersection area divided by the smaller box area (catches nested candidates)."""
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(1e-6, max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0))
    area_b = max(1e-6, max(0.0, bx1 - bx0) * max(0.0, by1 - by0))
    return inter / min(area_a, area_b)


def match_caption_to_table(
    table_bbox: Optional[tuple[float, float, float, float]],
    captions: list[DetectedCaption],
    used_indices: set[int],
    max_vertical_distance: float = 95.0,
) -> tuple[Optional[DetectedCaption], Optional[int]]:
    """Find the closest unused caption above (preferred) or immediately below a table."""
    if table_bbox is None or not captions:
        return None, None

    tx0, ty0, tx1, ty1 = table_bbox
    best_idx: Optional[int] = None
    best_score = float("inf")

    for idx, cap in enumerate(captions):
        if idx in used_indices:
            continue
        cx0, cy0, cx1, cy1 = cap.bbox

        # Check rough horizontal alignment (allow centered/left-aligned captions)
        horiz_overlap = min(tx1, cx1) - max(tx0, cx0)
        table_w = max(tx1 - tx0, 1.0)
        # Allow if caption overlaps horizontally or starts near left side of table
        horiz_ok = (horiz_overlap > -40.0) or (abs(cx0 - tx0) < table_w * 0.6)
        if not horiz_ok:
            continue

        # Caption above table (strongly preferred in academic papers)
        if cy1 <= ty0 + 18.0:
            v_dist = max(0.0, ty0 - cy1)
            if v_dist <= max_vertical_distance:
                score = v_dist
                if score < best_score:
                    best_score = score
                    best_idx = idx
        # Caption immediately below table (fallback)
        elif cy0 >= ty1 - 12.0:
            v_dist = max(0.0, cy0 - ty1)
            if v_dist <= 55.0:
                score = v_dist + 40.0  # slight preference for caption above
                if score < best_score:
                    best_score = score
                    best_idx = idx

    if best_idx is not None:
        return captions[best_idx], best_idx
    return None, None


def is_valid_figure_caption_line(text: str) -> Optional[tuple[str, str]]:
    """Check if a text line is a figure caption (e.g. 'Fig. 1. Architecture.')."""
    cleaned = clean_cell_text(text)
    if not cleaned or len(cleaned) > 260:
        return None
    m = _FIGURE_CAPTION_REGEX.match(cleaned)
    if not m:
        return None
    num = m.group("num").strip()
    title = (m.group("title") or "").strip()
    # Avoid prose references like "Figure 2 shows the separation between..."
    if title and _PROSE_REF_VERBS.match(title):
        sep = re.match(
            r"^\s*(?:Fig\.|FIG\.|Figure|FIGURE)\s*(?:\d+(?:\.\d+)?[A-Za-z]?|[IVXLCDM]{1,6})\s*[:.\-–—]",
            cleaned,
            re.IGNORECASE,
        )
        if not sep:
            return None
    if len(title.split()) > 30:
        return None
    return num, cleaned


def extract_figure_captions_from_page(page: fitz.Page, page_number: int) -> list[DetectedCaption]:
    """Locate figure captions ('Fig. 1.', 'Figure 2:') and their bboxes on a page."""
    captions: list[DetectedCaption] = []
    try:
        blocks = page.get_text("blocks") or []
    except Exception:
        return captions

    for block in blocks:
        if len(block) < 7 or block[6] != 0:
            continue
        x0, y0, x1, y1, raw_text = block[:5]
        if not raw_text:
            continue
        lines = [ln.strip() for ln in str(raw_text).splitlines() if ln.strip()]
        if not lines:
            continue
        parsed = is_valid_figure_caption_line(lines[0])
        if parsed is None:
            continue
        num, clean_first = parsed
        if len(lines) <= 3 and all(len(ln) < 120 for ln in lines):
            joined = clean_cell_text(" ".join(lines))
            full_text = joined if len(joined) <= 240 else clean_first
        else:
            full_text = clean_first
        captions.append(
            DetectedCaption(
                table_number=num,
                full_text=full_text,
                is_continuation=False,
                bbox=(float(x0), float(y0), float(x1), float(y1)),
                page_number=page_number,
            )
        )
    captions.sort(key=lambda c: (c.bbox[1], c.bbox[0]))
    return captions


def is_bbox_associated_with_figure(
    bbox: Optional[tuple[float, float, float, float]],
    figure_captions: list[DetectedCaption],
    table_captions: list[DetectedCaption],
    max_gap: float = 42.0,
) -> bool:
    """Return True if a candidate region sits directly above a Fig. N caption (and not a Table N)."""
    if bbox is None or not figure_captions:
        return False
    bx0, by0, bx1, by1 = bbox
    # Check if there is a closer valid Table caption
    matched_tbl, _ = match_caption_to_table(bbox, table_captions, set())
    if matched_tbl is not None:
        return False

    for fig in figure_captions:
        fx0, fy0, fx1, fy1 = fig.bbox
        # Figure captions sit immediately BELOW the diagram/chart
        v_gap = fy0 - by1
        h_overlap = min(bx1, fx1) - max(bx0, fx0)
        if -15.0 <= v_gap <= max_gap and h_overlap > -50.0:
            return True
    return False


def render_bbox_to_png_bytes(
    page: fitz.Page,
    bbox: tuple[float, float, float, float],
    dpi: int = 180,
    pad: float = 8.0,
) -> bytes:
    """Render a cropped rectangular region of a PDF page as PNG bytes."""
    rect = page.rect
    clip = fitz.Rect(
        max(rect.x0, bbox[0] - pad),
        max(rect.y0, bbox[1] - pad),
        min(rect.x1, bbox[2] + pad),
        min(rect.y1, bbox[3] + pad),
    )
    if clip.width < 5 or clip.height < 5:
        clip = rect
    scale = dpi / 72.0
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    return pix.tobytes("png")


def locate_figure_regions_on_page(
    page: fitz.Page,
    page_number: int,
    table_bboxes: list[tuple[float, float, float, float]],
) -> list[tuple[DetectedCaption, tuple[float, float, float, float]]]:
    """Locate cropped visual bounding boxes for Fig. N captions (kept separate from tables)."""
    fig_caps = extract_figure_captions_from_page(page, page_number)
    if not fig_caps:
        return []

    # Collect image bboxes and vector drawing bboxes
    visual_boxes: list[tuple[float, float, float, float]] = []
    try:
        for img in page.get_image_info(xrefs=False):
            bb = img.get("bbox")
            if bb and len(bb) == 4 and (bb[2] - bb[0]) >= 60 and (bb[3] - bb[1]) >= 40:
                visual_boxes.append((float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])))
    except Exception:
        pass

    try:
        for drw in page.get_drawings() or []:
            r = drw.get("rect")
            if r is not None:
                bb = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
                if (bb[2] - bb[0]) >= 12 or (bb[3] - bb[1]) >= 12:
                    visual_boxes.append(bb)
    except Exception:
        pass

    # Text block bottom y-coordinates (to bound how far up a figure extends)
    text_blocks = []
    try:
        for blk in page.get_text("blocks") or []:
            if len(blk) >= 7 and blk[6] == 0:
                text_blocks.append((float(blk[0]), float(blk[1]), float(blk[2]), float(blk[3]), str(blk[4])))
    except Exception:
        pass

    results: list[tuple[DetectedCaption, tuple[float, float, float, float]]] = []
    for cap in fig_caps:
        cx0, cy0, cx1, cy1 = cap.bbox
        # First prefer embedded raster images strictly above the caption
        img_candidates = []
        for bb in visual_boxes:
            if bb[3] <= cy0 + 8 and (cy0 - bb[3]) <= 45 and (bb[2] - bb[0]) >= 100 and (bb[3] - bb[1]) >= 45:
                # Skip if it overlaps an extracted table
                if any(bbox_iou(bb, tb) > 0.35 for tb in table_bboxes):
                    continue
                img_candidates.append(bb)

        if img_candidates:
            # Union of matching visual elements close above the caption
            # Avoid pulling in unrelated lines at the very top of the page
            max_fig_h = 340.0
            filtered = [bb for bb in img_candidates if (cy0 - bb[1]) <= max_fig_h]
            if not filtered:
                filtered = [max(img_candidates, key=lambda b: b[3])]
            ux0 = min(b[0] for b in filtered)
            uy0 = min(b[1] for b in filtered)
            ux1 = max(b[2] for b in filtered)
            uy1 = max(b[3] for b in filtered)
            # If the union is tiny, find the bottom of the closest full-width paragraph above caption
            if (uy1 - uy0) < 55:
                uy0 = max(page.rect.y0 + 30, cy0 - 200)
                ux0 = min(ux0, page.rect.x0 + 50)
                ux1 = max(ux1, page.rect.x1 - 50)
            results.append((cap, (ux0, uy0, ux1, uy1)))
        else:
            # Fallback: find closest prose paragraph above the caption
            prev_bottom = page.rect.y0 + 40
            for tx0, ty0, tx1, ty1, ttxt in text_blocks:
                if ty1 < cy0 - 30 and len(ttxt.strip()) > 120:
                    prev_bottom = max(prev_bottom, ty1 + 6)
            if cy0 - prev_bottom >= 40:
                crop_top = max(prev_bottom, cy0 - 300)
                results.append(
                    (cap, (page.rect.x0 + 45, crop_top, page.rect.x1 - 45, cy0 - 2))
                )
    return results


def looks_like_prose_or_layout_box(
    rows: list[list[str]],
    is_bordered_or_lined: bool = True,
    has_table_caption: bool = False,
) -> bool:
    """Strictly reject false-positive detections: paragraphs, emails, refs, headings, and prose."""
    if not rows:
        return True
    non_empty_cells = [c.strip() for row in rows for c in row if c and c.strip()]
    if not non_empty_cells:
        return True

    # 1. Check emails, URLs, DOIs, and bibliography entries (very common false positives!)
    email_url_hits = sum(1 for c in non_empty_cells if _EMAIL_OR_URL_RE.search(c))
    if email_url_hits >= 2 and email_url_hits / len(non_empty_cells) >= 0.12:
        return True

    first_col_cells = [r[0].strip() for r in rows if r and r[0].strip()]
    ref_hits = sum(1 for c in first_col_cells if _REFERENCE_ENTRY_RE.match(c))
    if ref_hits >= 2 and ref_hits / max(len(first_col_cells), 1) >= 0.3:
        return True

    # 2. Check heading/abstract/title text blocks
    heading_hits = sum(1 for c in non_empty_cells if _SECTION_HEADING_RE.match(c))
    if heading_hits >= 2:
        return True

    # 3. Classic long wrapped paragraph cells
    avg_len = sum(len(c) for c in non_empty_cells) / len(non_empty_cells)
    long_sentence_cells = sum(
        1 for c in non_empty_cells if len(c) > 105 and (". " in c or c.count(" ") > 15)
    )
    ratio_long = long_sentence_cells / len(non_empty_cells)
    if len(rows) <= 2 and avg_len > 85 and ratio_long >= 0.30:
        return True
    if ratio_long >= 0.50 and len(rows) <= 5:
        return True
    if len(rows) == 1 and len(rows[0]) <= 2 and avg_len > 75:
        return True

    # 4. For NON-BORDERED (pure text / stream) candidates, apply strict NLP/table heuristics!
    # This stops PyMuPDF/pdfplumber/Camelot stream from turning prose paragraphs into tables.
    if not is_bordered_or_lined:
        all_words = re.findall(r"[A-Za-z]{2,}", " ".join(non_empty_cells))
        stopword_hits = sum(1 for w in all_words if w.lower() in _ENGLISH_STOPWORDS)
        stopword_ratio = stopword_hits / max(len(all_words), 1)

        # Count cells that look like real numbers/metrics/units/percentages
        numeric_cells = sum(
            1 for c in non_empty_cells if _METRIC_TOKEN_RE.search(c) and len(c) <= 35
        )
        numeric_ratio = numeric_cells / len(non_empty_cells)

        # Check flowing prose sentence structure across joined rows
        joined_rows = [" ".join(c for c in r if c.strip()) for r in rows]
        prose_like_rows = sum(
            1
            for jr in joined_rows
            if len(jr.split()) >= 8 and sum(1 for w in re.findall(r"[A-Za-z]+", jr) if w.lower() in _ENGLISH_STOPWORDS) >= 3
        )
        prose_row_ratio = prose_like_rows / max(len(joined_rows), 1)

        # Single-word-per-cell prose fragmentation (e.g. ["The", "patterns", "of", "ridges"])
        short_alpha_words = sum(1 for c in non_empty_cells if re.fullmatch(r"[A-Za-z,;.'’\-]+", c))
        short_alpha_ratio = short_alpha_words / len(non_empty_cells)

        # Reject if it reads like English prose
        if prose_row_ratio >= 0.45 and numeric_ratio < 0.25:
            return True
        if stopword_ratio >= 0.22 and numeric_ratio < 0.20:
            return True
        if stopword_ratio >= 0.32 and not has_table_caption:
            return True
        if short_alpha_ratio >= 0.85 and numeric_ratio < 0.10 and not has_table_caption:
            return True
        # Period-terminated sentences appearing in middle columns = flowing text
        mid_sentence_periods = sum(
            1 for r in rows for c in r[:-1] if re.search(r"[a-z]{3,}\.\s*$", c.strip())
        )
        if mid_sentence_periods >= 2 and numeric_ratio < 0.25:
            return True
        # Without an explicit Table caption, require actual tabular data density
        if not has_table_caption and numeric_ratio < 0.18:
            return True

    return False
