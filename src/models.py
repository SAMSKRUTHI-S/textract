"""Data models for ResearchTable AI.

Structured to support single-paper extraction in v1 while providing clean
container types (PaperExtractionResult, ExtractionConfig) for future
multi-paper batch processing, comparison, and search features.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional
import pandas as pd


@dataclass
class ExtractionConfig:
    """Configuration options controlling a single PDF extraction run."""

    use_pymupdf: bool = True
    use_pdfplumber: bool = True
    use_camelot: bool = True
    use_ocr: bool = True
    merge_multipage_tables: bool = True
    ocr_dpi: int = 300
    ocr_language: str = "eng"
    page_numbers: Optional[list[int]] = None  # 1-indexed; None means all pages
    min_rows: int = 2
    min_cols: int = 2
    detect_borderless: bool = True
    detect_table_images: bool = True
    extract_figures_separately: bool = True
    strict_table_only: bool = True  # Reject prose paragraphs, emails, refs, and non-table charts
    preserve_empty_cells: bool = True
    max_file_size_mb: float = 100.0


@dataclass
class PDFValidationResult:
    """Outcome of validating an uploaded or local PDF file."""

    is_valid: bool
    filename: str
    file_size_bytes: int
    page_count: int = 0
    is_encrypted: bool = False
    error_message: str = ""
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PageInfo:
    """Lightweight diagnostic summary of a single PDF page."""

    page_number: int  # 1-indexed
    width: float
    height: float
    text_char_count: int
    word_count: int
    image_count: int
    image_area_ratio: float
    is_scanned: bool
    has_table_caption: bool
    table_captions_found: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


@dataclass
class ValidationCheck:
    """Result of a single deterministic validation rule on an extracted table."""

    name: str
    passed: bool
    severity: str  # "info", "warning", "error"
    message: str


@dataclass
class ExtractedTable:
    """A single extracted and validated research paper table."""

    table_id: str  # e.g., "Table 1" or "Table_P3_1"
    table_number: Optional[str]  # e.g., "1", "II", "3A", or None if auto-generated
    caption: str  # Full caption text if detected, else ""
    page_numbers: list[int]  # 1-indexed pages (multiple if merged multi-page table)
    dataframe: pd.DataFrame  # All cell values stored as exact strings (empty = "")
    extraction_method: str  # e.g., "PyMuPDF", "pdfplumber (lines)", "Camelot (stream)", "Tesseract OCR"
    bbox: Optional[tuple[float, float, float, float]] = None  # (x0, y0, x1, y1) in PDF pts on primary page

    # Deterministic validation (fact-based structural checks)
    validation_status: str = "Needs Review"  # "Valid", "Valid with Warnings", "Needs Review", "Failed"
    validation_checks: list[ValidationCheck] = field(default_factory=list)

    # Heuristic estimate (explicitly distinguished from validation_status)
    estimated_confidence: float = 0.0  # 0.0 to 1.0 heuristic score

    # Transparency & provenance flags
    ocr_used: bool = False
    is_multipage: bool = False
    has_merged_cells_hint: bool = False
    is_table_image: bool = False  # True if detected as a rasterized image of a table
    image_png_bytes: Optional[bytes] = None  # Cropped PNG preview of the source table region
    duplicate_of: Optional[str] = None
    empty_cell_count: int = 0
    raw_row_count: int = 0
    raw_col_count: int = 0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def primary_page(self) -> int:
        return self.page_numbers[0] if self.page_numbers else 0

    @property
    def page_label(self) -> str:
        if not self.page_numbers:
            return "Unknown"
        if len(self.page_numbers) == 1:
            return f"Page {self.page_numbers[0]}"
        if self.page_numbers == list(range(self.page_numbers[0], self.page_numbers[-1] + 1)):
            return f"Pages {self.page_numbers[0]}–{self.page_numbers[-1]}"
        return "Pages " + ", ".join(str(p) for p in self.page_numbers)

    @property
    def display_title(self) -> str:
        if self.caption:
            return self.caption
        return self.table_id

    @property
    def row_count(self) -> int:
        return int(self.dataframe.shape[0])

    @property
    def col_count(self) -> int:
        return int(self.dataframe.shape[1])

    @property
    def needs_review(self) -> bool:
        return self.validation_status in ("Needs Review", "Failed") or self.ocr_used

    def to_summary_dict(self) -> dict[str, Any]:
        """Return a serializable metadata summary for exports and UI tables."""
        return {
            "Table ID": self.table_id,
            "Table Number": self.table_number or "Auto-generated",
            "Caption": self.caption or "(Not detected)",
            "Page(s)": self.page_label,
            "Rows (Data)": self.row_count,
            "Columns": self.col_count,
            "Empty Cells": self.empty_cell_count,
            "Extraction Method": self.extraction_method,
            "OCR Used": "Yes" if self.ocr_used else "No",
            "Multi-Page": "Yes" if self.is_multipage else "No",
            "Validation Status": self.validation_status,
            "Estimated Confidence (Heuristic)": f"{self.estimated_confidence * 100:.0f}%",
            "Warnings": "; ".join(self.warnings) if self.warnings else "",
        }


@dataclass
class DetectedFigure:
    """A non-table figure/diagram/chart (e.g. Fig. 1, Fig. 3) kept separate from table exports."""

    figure_id: str  # e.g. "Fig. 1"
    caption: str
    page_number: int
    bbox: Optional[tuple[float, float, float, float]] = None
    image_png_bytes: Optional[bytes] = None


@dataclass
class PaperExtractionResult:
    """Complete extraction result for a single research paper PDF.

    Future versions can hold a list[PaperExtractionResult] for multi-paper
    processing, comparison, and cross-paper parameter search.
    """

    source_filename: str
    total_pages: int
    processed_pages: list[int]
    page_infos: list[PageInfo] = field(default_factory=list)
    tables: list[ExtractedTable] = field(default_factory=list)
    figures: list[DetectedFigure] = field(default_factory=list)
    extraction_time_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    pages_requiring_ocr: list[int] = field(default_factory=list)
    table_images_detected: int = 0
    duplicates_removed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    available_backends: dict[str, bool] = field(default_factory=dict)

    @property
    def total_tables_detected(self) -> int:
        return len(self.tables)

    @property
    def pages_with_tables(self) -> list[int]:
        pages: set[int] = set()
        for t in self.tables:
            pages.update(t.page_numbers)
        return sorted(pages)

    @property
    def successful_tables_count(self) -> int:
        return sum(1 for t in self.tables if t.validation_status in ("Valid", "Valid with Warnings"))

    @property
    def review_required_count(self) -> int:
        return sum(1 for t in self.tables if t.needs_review)

    @property
    def failed_tables_count(self) -> int:
        return sum(1 for t in self.tables if t.validation_status == "Failed")
