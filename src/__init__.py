"""ResearchTable AI – Intelligent Research Paper Table Extraction System."""

__version__ = "1.0.0"
__app_name__ = "ResearchTable AI"

from src.models import (
    ExtractionConfig,
    ExtractedTable,
    PageInfo,
    PaperExtractionResult,
    PDFValidationResult,
    ValidationCheck,
)
from src.pipeline import extract_tables_from_pdf

__all__ = [
    "__version__",
    "__app_name__",
    "ExtractionConfig",
    "ExtractedTable",
    "PageInfo",
    "PaperExtractionResult",
    "PDFValidationResult",
    "ValidationCheck",
    "extract_tables_from_pdf",
]
