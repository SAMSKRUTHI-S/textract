"""Tests for CSV, single Excel, multi-sheet Excel workbook, and ZIP exports."""

from __future__ import annotations

import io
import zipfile

import openpyxl
import pandas as pd

from src.export_manager import (
    all_tables_to_csv_zip_bytes,
    all_tables_to_excel_bytes,
    table_to_csv_bytes,
    table_to_excel_bytes,
)
from src.models import ExtractedTable, PaperExtractionResult
from src.table_validator import validate_table


def _sample_result() -> PaperExtractionResult:
    df1 = pd.DataFrame(
        {
            "Material": ["OPC", "Fly Ash"],
            "Strength (MPa)": ["58.40", "61.20"],
            "Shrinkage (%)": ["-0.042%", "-0.038%"],
            "Diff (m2/s)": ["1.45E-12", "1.12E-12"],
            "Notes": ["", "±0.50"],
        },
        dtype="object",
    )
    t1 = ExtractedTable(
        table_id="Table 1",
        table_number="1",
        caption="Table 1: Mechanical results",
        page_numbers=[1],
        dataframe=df1,
        extraction_method="pdfplumber (lines)",
    )
    validate_table(t1)

    df2 = pd.DataFrame(
        {"Sample": ["S1", "S2"], "Temp (°C)": ["23.0", "24.5"]},
        dtype="object",
    )
    t2 = ExtractedTable(
        table_id="Table 2",
        table_number="2",
        caption="Table 2: Exposure conditions",
        page_numbers=[2],
        dataframe=df2,
        extraction_method="PyMuPDF",
    )
    validate_table(t2)

    return PaperExtractionResult(
        source_filename="demo_paper.pdf",
        total_pages=2,
        processed_pages=[1, 2],
        tables=[t1, t2],
        extraction_time_seconds=0.45,
    )


def test_csv_export_preserves_values_and_bom() -> None:
    res = _sample_result()
    csv_bytes = table_to_csv_bytes(res.tables[0])
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8 BOM for Excel on Windows
    text = csv_bytes.decode("utf-8-sig")
    assert "58.40" in text
    assert "-0.042%" in text
    assert "1.45E-12" in text
    assert "±0.50" in text


def test_single_excel_export_preserves_strings() -> None:
    res = _sample_result()
    xlsx_bytes = table_to_excel_bytes(res.tables[0])
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert len(wb.sheetnames) == 1
    ws = wb.active
    # Header is on row 4, first data row is row 5
    assert ws.cell(row=5, column=2).value == "58.40"
    assert ws.cell(row=5, column=3).value == "-0.042%"
    assert ws.cell(row=5, column=4).value == "1.45E-12"
    assert ws.cell(row=5, column=5).value in ("", None)
    assert ws.cell(row=6, column=5).value == "±0.50"


def test_all_tables_excel_workbook_multisheet() -> None:
    res = _sample_result()
    xlsx_bytes = all_tables_to_excel_bytes(res, include_summary_sheet=True)
    wb = openpyxl.load_workbook(io.BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["Summary", "Table 1", "Table 2"]
    assert wb["Summary"]["A1"].value == "ResearchTable AI — Extraction Summary"


def test_all_tables_csv_zip_export() -> None:
    res = _sample_result()
    zip_bytes = all_tables_to_csv_zip_bytes(res, include_summary_csv=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        names = zf.namelist()
        assert "00_extraction_summary.csv" in names
        assert len([n for n in names if n.endswith(".csv")]) == 3
        content = zf.read(names[1]).decode("utf-8-sig")
        assert "58.40" in content
