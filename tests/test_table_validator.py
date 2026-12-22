"""Tests for deterministic table validation, confidence scoring, and duplicate detection."""

from __future__ import annotations

import pandas as pd

from src.models import ExtractedTable
from src.table_validator import detect_duplicate_tables, validate_table


def test_validate_clean_digital_table() -> None:
    df = pd.DataFrame(
        {
            "Mix": ["M1", "M2"],
            "Strength (MPa)": ["32.40", "41.80"],
            "Change (%)": ["+2.5%", "+8.1%"],
        },
        dtype="object",
    )
    tbl = ExtractedTable(
        table_id="Table 1",
        table_number="1",
        caption="Table 1: Clean results",
        page_numbers=[1],
        dataframe=df,
        extraction_method="pdfplumber (lines)",
        ocr_used=False,
    )
    validate_table(tbl, raw_row_lengths=[3, 3, 3])
    assert tbl.validation_status == "Valid"
    assert tbl.estimated_confidence >= 0.85
    assert tbl.empty_cell_count == 0
    assert tbl.needs_review is False


def test_validate_ocr_table_always_needs_review() -> None:
    df = pd.DataFrame({"A": ["1", "2"], "B": ["3.5", "4.2"]}, dtype="object")
    tbl = ExtractedTable(
        table_id="Table_P1_1",
        table_number=None,
        caption="",
        page_numbers=[1],
        dataframe=df,
        extraction_method="Tesseract OCR (Grid)",
        ocr_used=True,
    )
    validate_table(tbl, raw_row_lengths=[2, 2, 2], ocr_mean_confidence=91.0)
    assert tbl.validation_status == "Needs Review"
    assert tbl.needs_review is True
    assert tbl.estimated_confidence <= 0.78
    assert any("OCR" in c.name for c in tbl.validation_checks)


def test_validate_inconsistent_rows_and_empty_cells() -> None:
    df = pd.DataFrame(
        {"Column_1": ["A", ""], "Column_2": ["", ""], "Column_3": ["", ""]},
        dtype="object",
    )
    tbl = ExtractedTable(
        table_id="Table_P2_1",
        table_number=None,
        caption="",
        page_numbers=[2],
        dataframe=df,
        extraction_method="PyMuPDF",
    )
    validate_table(tbl, raw_row_lengths=[3, 2, 3])
    assert tbl.validation_status in ("Needs Review", "Valid with Warnings")
    assert tbl.empty_cell_count == 5
    assert any(not c.passed for c in tbl.validation_checks)


def test_duplicate_detection_removes_exact_copy() -> None:
    df = pd.DataFrame({"Mix": ["M1", "M2"], "MPa": ["30.0", "40.0"]}, dtype="object")
    t1 = ExtractedTable(
        table_id="Table 1",
        table_number="1",
        caption="Table 1: Test",
        page_numbers=[1],
        dataframe=df.copy(),
        extraction_method="pdfplumber (lines)",
        validation_status="Valid",
        estimated_confidence=0.92,
    )
    t2 = ExtractedTable(
        table_id="Table_P1_1",
        table_number=None,
        caption="",
        page_numbers=[1],
        dataframe=df.copy(),
        extraction_method="PyMuPDF",
        validation_status="Valid",
        estimated_confidence=0.80,
    )
    kept, removed = detect_duplicate_tables([t1, t2])
    assert removed == 1
    assert len(kept) == 1
    assert kept[0].table_id == "Table 1"
