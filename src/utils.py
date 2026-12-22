"""Shared utility functions for ResearchTable AI."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

# Common Windows installation paths for optional external binaries
_WINDOWS_TESSERACT_PATHS = [
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
]

_WINDOWS_GS_DIRS = [
    r"C:\Program Files\gs",
    r"C:\Program Files (x86)\gs",
]


def find_tesseract_executable() -> Optional[str]:
    """Locate the Tesseract OCR executable on PATH or common Windows locations."""
    found = shutil.which("tesseract")
    if found:
        return found
    for path in _WINDOWS_TESSERACT_PATHS:
        if path and os.path.isfile(path):
            return path
    return None


def find_ghostscript_executable() -> Optional[str]:
    """Locate Ghostscript (optional for Camelot lattice with pypdfium2 backend)."""
    for cmd in ("gswin64c", "gswin32c", "gs"):
        found = shutil.which(cmd)
        if found:
            return found
    for base_dir in _WINDOWS_GS_DIRS:
        if os.path.isdir(base_dir):
            for entry in sorted(os.listdir(base_dir), reverse=True):
                for exe in ("gswin64c.exe", "gswin32c.exe"):
                    candidate = os.path.join(base_dir, entry, "bin", exe)
                    if os.path.isfile(candidate):
                        return candidate
    return None


def is_module_installed(module_name: str) -> bool:
    """Safely check if a Python package is importable without importing heavy deps."""
    return importlib.util.find_spec(module_name) is not None


def check_available_backends() -> dict[str, bool]:
    """Inspect installed Python libraries and external system tools."""
    tesseract_exe = find_tesseract_executable()
    return {
        "PyMuPDF": is_module_installed("pymupdf") or is_module_installed("fitz"),
        "pdfplumber": is_module_installed("pdfplumber"),
        "Camelot": is_module_installed("camelot"),
        "pytesseract": is_module_installed("pytesseract"),
        "Tesseract Binary": tesseract_exe is not None,
        "OpenCV": is_module_installed("cv2"),
        "Ghostscript Binary": find_ghostscript_executable() is not None,
        "openpyxl": is_module_installed("openpyxl"),
    }


def clean_cell_text(value: object, preserve_empty: bool = True) -> str:
    """Normalize whitespace in a table cell WITHOUT altering numbers or symbols.

    Preserves decimals, trailing zeros, percentages, negative signs (ASCII '-'
    and Unicode '−'), scientific notation, units, '±', Greek letters, etc.
    """
    if value is None:
        return "" if preserve_empty else ""
    text = str(value)
    # Normalize non-breaking and zero-width spaces
    text = text.replace("\xa0", " ").replace("\u200b", "").replace("\ufeff", "")
    # Normalize line breaks inside wrapped cell text to a single space
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]*\n[ \t]*", " ", text)
    # Collapse repeated spaces/tabs inside a cell
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def sanitize_filename(name: str, max_length: int = 80) -> str:
    """Convert arbitrary text (like a table caption or PDF name) to a safe filename."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name.strip())
    cleaned = re.sub(r"[\s_]+", "_", cleaned).strip("._ ")
    if not cleaned:
        cleaned = "table"
    return cleaned[:max_length].rstrip("._ ")


def sanitize_excel_sheet_name(name: str, existing_names: set[str]) -> str:
    """Produce a valid, unique Excel worksheet name (max 31 chars, no forbidden chars)."""
    cleaned = re.sub(r"[\[\]:*?/\\]+", "_", name.strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" '")
    if not cleaned:
        cleaned = "Table"
    base = cleaned[:31]
    candidate = base
    counter = 2
    while candidate.lower() in {n.lower() for n in existing_names}:
        suffix = f"_{counter}"
        candidate = f"{base[:31 - len(suffix)]}{suffix}"
        counter += 1
    existing_names.add(candidate)
    return candidate


def make_unique_headers(headers: list[str]) -> list[str]:
    """Ensure DataFrame column headers are non-empty and unique without fabricating data.

    Blank headers are labeled explicitly as 'Column_N' so Pandas operations work cleanly.
    Duplicate headers get '_2', '_3', ... suffixes.
    """
    seen: dict[str, int] = {}
    result: list[str] = []
    for idx, raw in enumerate(headers):
        h = clean_cell_text(raw)
        if not h:
            h = f"Column_{idx + 1}"
        if h in seen:
            seen[h] += 1
            result.append(f"{h}_{seen[h]}")
        else:
            seen[h] = 1
            result.append(h)
    return result


def format_file_size(num_bytes: int) -> str:
    """Format byte size into human-readable units."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def parse_page_range(range_text: str, total_pages: int) -> list[int]:
    """Parse user page range input like '1-3, 5, 8-10' into sorted 1-indexed page numbers.

    Raises ValueError on malformed syntax or out-of-range page numbers.
    """
    text = (range_text or "").strip()
    if not text or text.lower() == "all":
        return list(range(1, total_pages + 1))

    pages: set[int] = set()
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("Page range cannot be empty.")

    for part in parts:
        if "-" in part:
            bounds = part.split("-", 1)
            if len(bounds) != 2 or not bounds[0].strip().isdigit() or not bounds[1].strip().isdigit():
                raise ValueError(f"Invalid page range segment: '{part}'. Use format like '1-5, 7'.")
            start, end = int(bounds[0].strip()), int(bounds[1].strip())
            if start < 1 or end < 1 or start > end or end > total_pages:
                raise ValueError(
                    f"Page range '{part}' is out of bounds for a {total_pages}-page document."
                )
            pages.update(range(start, end + 1))
        else:
            if not part.isdigit():
                raise ValueError(f"Invalid page number: '{part}'.")
            page = int(part)
            if page < 1 or page > total_pages:
                raise ValueError(f"Page {page} is out of bounds for a {total_pages}-page document.")
            pages.add(page)

    return sorted(pages)


@contextmanager
def temporary_pdf_path(pdf_bytes: bytes, suffix: str = ".pdf") -> Iterator[Path]:
    """Write PDF bytes to a secure temp file and always clean it up afterward.

    Never modifies or overwrites the original uploaded PDF.
    """
    fd, tmp_name = tempfile.mkstemp(prefix="researchtable_", suffix=suffix)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(pdf_bytes)
        yield tmp_path
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
