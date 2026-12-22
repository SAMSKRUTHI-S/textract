"""PDF validation, metadata reading, page inspection, and rendering utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

try:
    import pymupdf as fitz  # PyMuPDF >= 1.24 (avoids deprecation warning)
except ImportError:  # pragma: no cover
    import fitz  # type: ignore

from src.models import PageInfo, PDFValidationResult
from src.table_detector import extract_caption_texts_from_page

PDFInput = Union[bytes, str, Path]


def load_pdf_bytes(source: PDFInput) -> tuple[bytes, str]:
    """Read PDF bytes and determine filename without modifying the source file."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "uploaded_paper.pdf"
    path = Path(source)
    if not path.exists():
        raise FileNotFoundError(f"PDF file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")
    return path.read_bytes(), path.name


def validate_pdf(
    pdf_bytes: bytes,
    filename: str = "uploaded_paper.pdf",
    max_file_size_mb: float = 100.0,
) -> PDFValidationResult:
    """Validate that uploaded bytes represent a readable, non-corrupted PDF.

    Checks file extension hint, non-empty content, size limit, PDF magic header,
    PyMuPDF parse integrity, encryption state, and page count > 0.
    """
    file_size = len(pdf_bytes) if pdf_bytes else 0
    warnings: list[str] = []

    if not pdf_bytes or file_size == 0:
        return PDFValidationResult(
            is_valid=False,
            filename=filename,
            file_size_bytes=0,
            error_message="The uploaded file is empty (0 bytes). Please upload a valid research paper PDF.",
        )

    if file_size > max_file_size_mb * 1024 * 1024:
        return PDFValidationResult(
            is_valid=False,
            filename=filename,
            file_size_bytes=file_size,
            error_message=f"File exceeds the maximum allowed size of {max_file_size_mb:.0f} MB.",
        )

    if filename and not filename.lower().endswith(".pdf"):
        warnings.append(f"Filename '{filename}' does not end with '.pdf'. Validating content header.")

    # PDF magic header should appear within first 1024 bytes per PDF spec
    header_window = pdf_bytes[:1024]
    if b"%PDF-" not in header_window:
        return PDFValidationResult(
            is_valid=False,
            filename=filename,
            file_size_bytes=file_size,
            error_message=(
                "Invalid PDF file: missing '%PDF-' file header. "
                "The file may be corrupted or is not a real PDF document."
            ),
        )

    doc: Optional[fitz.Document] = None
    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:
        return PDFValidationResult(
            is_valid=False,
            filename=filename,
            file_size_bytes=file_size,
            error_message=f"Failed to open PDF (corrupted or unsupported structure): {exc}",
        )

    try:
        if doc.is_encrypted:
            # Attempt empty-password unlock (some PDFs are owner-locked only)
            unlocked = doc.authenticate("")
            if not unlocked:
                return PDFValidationResult(
                    is_valid=False,
                    filename=filename,
                    file_size_bytes=file_size,
                    is_encrypted=True,
                    error_message=(
                        "This PDF is password-protected/encrypted. "
                        "Please provide an unlocked PDF file."
                    ),
                )
            warnings.append("PDF had owner restrictions; unlocked automatically with empty password.")

        page_count = doc.page_count
        if page_count <= 0:
            return PDFValidationResult(
                is_valid=False,
                filename=filename,
                file_size_bytes=file_size,
                error_message="The PDF contains zero readable pages.",
            )

        # Probe first page to ensure page tree is not corrupted
        try:
            _ = doc.load_page(0).rect
        except Exception as exc:
            return PDFValidationResult(
                is_valid=False,
                filename=filename,
                file_size_bytes=file_size,
                error_message=f"PDF page structure appears corrupted: {exc}",
            )

        raw_meta = doc.metadata or {}
        clean_meta = {
            k: str(v).strip()
            for k, v in raw_meta.items()
            if v and str(v).strip()
        }

        if page_count > 100:
            warnings.append(
                f"Large document ({page_count} pages). Extraction may take longer; "
                "consider selecting a specific page range for faster results."
            )

        return PDFValidationResult(
            is_valid=True,
            filename=filename,
            file_size_bytes=file_size,
            page_count=page_count,
            is_encrypted=False,
            warnings=warnings,
            metadata=clean_meta,
        )
    finally:
        if doc is not None:
            doc.close()


def count_pdf_pages(source: PDFInput) -> int:
    """Return total number of pages in a PDF (bytes or path)."""
    pdf_bytes, filename = load_pdf_bytes(source)
    validation = validate_pdf(pdf_bytes, filename=filename)
    if not validation.is_valid:
        raise ValueError(validation.error_message)
    return validation.page_count


def is_page_scanned(
    text_char_count: int,
    word_count: int,
    image_count: int,
    image_area_ratio: float,
) -> bool:
    """Heuristic to decide whether a PDF page is scanned / image-based.

    A page is treated as scanned when it has very little selectable text AND
    contains substantial raster image coverage.
    """
    if image_count == 0:
        return False
    # Classic scanned page: large full-page image, virtually no embedded text
    if image_area_ratio >= 0.35 and (text_char_count < 60 or word_count < 12):
        return True
    # Partially embedded metadata/stamp with full-page scan
    if image_area_ratio >= 0.65 and text_char_count < 200:
        return True
    return False


def analyze_page(page: fitz.Page, page_number: int) -> PageInfo:
    """Inspect text density, image coverage, scanned status, and table captions."""
    rect = page.rect
    page_area = max(float(rect.width * rect.height), 1.0)

    text = page.get_text("text") or ""
    stripped_text = text.strip()
    text_char_count = len(stripped_text)
    word_count = len(stripped_text.split())

    # Measure raster image coverage on the page
    image_infos = page.get_images(full=True) or []
    image_count = len(image_infos)
    covered_area = 0.0
    if image_count > 0:
        try:
            for img_dict in page.get_image_info(xrefs=False):
                bbox = img_dict.get("bbox")
                if bbox and len(bbox) == 4:
                    ix0, iy0, ix1, iy1 = bbox
                    w = max(0.0, min(ix1, rect.x1) - max(ix0, rect.x0))
                    h = max(0.0, min(iy1, rect.y1) - max(iy0, rect.y0))
                    covered_area += w * h
        except Exception:
            # Fallback if get_image_info fails on unusual XObjects
            covered_area = page_area * 0.5 if word_count < 10 else 0.0

    image_area_ratio = min(1.0, covered_area / page_area)
    scanned = is_page_scanned(text_char_count, word_count, image_count, image_area_ratio)

    captions = extract_caption_texts_from_page(page) if not scanned else []
    notes: list[str] = []
    if scanned:
        notes.append("Page appears scanned or image-based; OCR required for extraction.")
    elif image_count > 0 and image_area_ratio >= 0.25 and word_count >= 12:
        notes.append("Page contains both embedded text and large image(s) (possibly figures or embedded table images).")

    return PageInfo(
        page_number=page_number,
        width=float(rect.width),
        height=float(rect.height),
        text_char_count=text_char_count,
        word_count=word_count,
        image_count=image_count,
        image_area_ratio=round(image_area_ratio, 3),
        is_scanned=scanned,
        has_table_caption=len(captions) > 0,
        table_captions_found=captions,
        notes=notes,
    )


def analyze_pdf_pages(
    pdf_bytes: bytes,
    page_numbers: Optional[list[int]] = None,
) -> tuple[int, list[PageInfo]]:
    """Analyze selected pages (or all pages) of a PDF and return (total_pages, page_infos)."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_pages = doc.page_count
        targets = page_numbers if page_numbers else list(range(1, total_pages + 1))
        infos: list[PageInfo] = []
        for pno in targets:
            if 1 <= pno <= total_pages:
                infos.append(analyze_page(doc.load_page(pno - 1), pno))
        return total_pages, infos
    finally:
        doc.close()


def render_page_to_png_bytes(pdf_bytes: bytes, page_number: int, dpi: int = 150) -> bytes:
    """Render a 1-indexed PDF page to PNG bytes for preview or verification."""
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_number < 1 or page_number > doc.page_count:
            raise IndexError(f"Page {page_number} out of range (1..{doc.page_count}).")
        page = doc.load_page(page_number - 1)
        scale = dpi / 72.0
        matrix = fitz.Matrix(scale, scale)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()
