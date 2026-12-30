"""Export extracted tables to CSV, Excel (.xlsx), multi-sheet workbook, and ZIP."""

from __future__ import annotations

import io
import zipfile
from typing import Optional

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.models import ExtractedTable, PaperExtractionResult
from src.utils import sanitize_excel_sheet_name, sanitize_filename


def table_to_csv_bytes(table: ExtractedTable) -> bytes:
    """Serialize a single table to UTF-8 with BOM CSV bytes.

    UTF-8-SIG ensures symbols such as '±', 'μ', '°', and '−' display properly
    when opened directly in Microsoft Excel on Windows.
    """
    buffer = io.StringIO()
    table.dataframe.to_csv(buffer, index=False, lineterminator="\n")
    return buffer.getvalue().encode("utf-8-sig")


def _style_worksheet_for_table(ws, table: ExtractedTable) -> None:
    """Apply clean academic navy/blue styling while storing every cell as exact text."""
    navy_fill = PatternFill(start_color="0F2942", end_color="0F2942", fill_type="solid")
    meta_fill = PatternFill(start_color="EFF6FF", end_color="EFF6FF", fill_type="solid")
    zebra_fill = PatternFill(start_color="F8FAFC", end_color="F8FAFC", fill_type="solid")
    thin_side = Side(border_style="thin", color="CBD5E1")
    header_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=Side(border_style="medium", color="1D63B8"))
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=12, bold=True, color="0F2942")
    meta_font = Font(name="Calibri", size=9.5, italic=True, color="334155")
    body_font = Font(name="Calibri", size=10.5, color="0F172A")

    n_cols = max(1, table.col_count)

    # Row 1: Table Title / Caption
    ws.cell(row=1, column=1, value=table.display_title).font = title_font
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=n_cols)
    ws.cell(row=1, column=1).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.cell(row=1, column=1).fill = meta_fill
    ws.row_dimensions[1].height = 24

    # Row 2: Provenance metadata line
    meta_text = (
        f"ID: {table.table_id} | {table.page_label} | Method: {table.extraction_method} | "
        f"Validation: {table.validation_status} | "
        f"Estimated Confidence (heuristic): {table.estimated_confidence * 100:.0f}%"
        + (" | OCR USED - Verify manually" if table.ocr_used else "")
    )
    ws.cell(row=2, column=1, value=meta_text).font = meta_font
    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=n_cols)
    ws.cell(row=2, column=1).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
    ws.cell(row=2, column=1).fill = meta_fill
    ws.row_dimensions[2].height = 18

    # Blank spacer row 3
    ws.row_dimensions[3].height = 8

    # Row 4: Column headers
    header_row_idx = 4
    col_widths = [12] * n_cols
    for c_idx, col_name in enumerate(table.dataframe.columns, start=1):
        val = str(col_name)
        cell = ws.cell(row=header_row_idx, column=c_idx, value=val)
        cell.font = header_font
        cell.fill = navy_fill
        cell.border = header_border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.number_format = "@"  # Force text format
        col_widths[c_idx - 1] = max(col_widths[c_idx - 1], min(42, len(val) + 4))
    ws.row_dimensions[header_row_idx].height = 26

    # Data rows starting at row 5 — stored explicitly as text strings to preserve precision & symbols
    for r_offset, (_, row) in enumerate(table.dataframe.iterrows()):
        r_idx = header_row_idx + 1 + r_offset
        is_alt = r_offset % 2 == 1
        for c_idx, raw_val in enumerate(row.tolist(), start=1):
            text_val = "" if raw_val is None else str(raw_val)
            cell = ws.cell(row=r_idx, column=c_idx, value=text_val)
            cell.data_type = "s"  # Preserve exact text (trailing zeros, scientific notation, fractions)
            cell.number_format = "@"
            cell.font = body_font
            cell.border = cell_border
            if is_alt:
                cell.fill = zebra_fill
            cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
            col_widths[c_idx - 1] = max(col_widths[c_idx - 1], min(48, len(text_val) + 4))

    for c_idx, width in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(c_idx)].width = width

    ws.freeze_panes = f"A{header_row_idx + 1}"
    ws.views.sheetView[0].showGridLines = True


def table_to_excel_bytes(table: ExtractedTable) -> bytes:
    """Export a single table to a styled Excel (.xlsx) workbook in memory."""
    wb = Workbook()
    ws = wb.active
    used_names: set[str] = set()
    ws.title = sanitize_excel_sheet_name(table.table_id, used_names)
    _style_worksheet_for_table(ws, table)

    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()


def _write_summary_sheet(ws, result: PaperExtractionResult) -> None:
    """Populate the first worksheet of a combined workbook with extraction overview."""
    navy_fill = PatternFill(start_color="0F2942", end_color="0F2942", fill_type="solid")
    blue_fill = PatternFill(start_color="EFF6FF", end_color="EFF6FF", fill_type="solid")
    thin_side = Side(border_style="thin", color="CBD5E1")
    border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    ws["A1"] = "ResearchTable AI — Extraction Summary"
    ws["A1"].font = Font(name="Calibri", size=14, bold=True, color="0F2942")
    ws.merge_cells("A1:K1")
    ws["A1"].fill = blue_fill
    ws.row_dimensions[1].height = 28

    info_rows = [
        ("Source PDF", result.source_filename),
        ("Total Pages", str(result.total_pages)),
        ("Tables Detected", str(result.total_tables_detected)),
        ("Pages Containing Tables", ", ".join(map(str, result.pages_with_tables)) or "None"),
        ("Successfully Extracted", str(result.successful_tables_count)),
        ("Requiring Review", str(result.review_required_count)),
        ("Duplicates Removed", str(result.duplicates_removed)),
        ("Processing Time (s)", f"{result.extraction_time_seconds:.2f}"),
    ]
    for i, (label, value) in enumerate(info_rows, start=3):
        c1 = ws.cell(row=i, column=1, value=label)
        c2 = ws.cell(row=i, column=2, value=value)
        c1.font = Font(name="Calibri", size=10, bold=True, color="0F2942")
        c2.font = Font(name="Calibri", size=10, color="0F172A")
        c1.fill = blue_fill
        c1.border = border
        c2.border = border
        c2.data_type = "s"

    start_row = len(info_rows) + 5
    headers = [
        "Table ID",
        "Page(s)",
        "Caption",
        "Rows",
        "Cols",
        "Empty Cells",
        "Method",
        "OCR Used",
        "Multi-Page",
        "Validation Status",
        "Estimated Confidence (Heuristic)",
    ]
    for c_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=start_row, column=c_idx, value=h)
        cell.font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
        cell.fill = navy_fill
        cell.border = border
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[start_row].height = 24

    for r_offset, tbl in enumerate(result.tables, start=1):
        r = start_row + r_offset
        vals = [
            tbl.table_id,
            tbl.page_label,
            tbl.caption or "(Not detected)",
            str(tbl.row_count),
            str(tbl.col_count),
            str(tbl.empty_cell_count),
            tbl.extraction_method,
            "Yes" if tbl.ocr_used else "No",
            "Yes" if tbl.is_multipage else "No",
            tbl.validation_status,
            f"{tbl.estimated_confidence * 100:.0f}%",
        ]
        for c_idx, v in enumerate(vals, start=1):
            cell = ws.cell(row=r, column=c_idx, value=v)
            cell.font = Font(name="Calibri", size=10, color="0F172A")
            cell.border = border
            cell.alignment = Alignment(vertical="center", wrap_text=True)

    widths = [18, 14, 42, 8, 8, 12, 22, 10, 11, 20, 18]
    for idx, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(idx)].width = w


def all_tables_to_excel_bytes(
    result: PaperExtractionResult,
    include_summary_sheet: bool = True,
) -> bytes:
    """Export all extracted tables into one Excel workbook (one worksheet per table)."""
    wb = Workbook()
    used_names: set[str] = set()

    if include_summary_sheet:
        summary_ws = wb.active
        summary_ws.title = sanitize_excel_sheet_name("Summary", used_names)
        _write_summary_sheet(summary_ws, result)
        first_sheet_used = True
    else:
        first_sheet_used = False

    for tbl in result.tables:
        if not first_sheet_used:
            ws = wb.active
            first_sheet_used = True
        else:
            ws = wb.create_sheet()
        ws.title = sanitize_excel_sheet_name(tbl.table_id, used_names)
        _style_worksheet_for_table(ws, tbl)

    if not result.tables and not include_summary_sheet:
        ws = wb.active
        ws.title = "No_Tables"
        ws["A1"] = "No tables were extracted from this PDF."

    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()


def all_tables_to_csv_zip_bytes(
    result: PaperExtractionResult,
    include_summary_csv: bool = True,
) -> bytes:
    """Package all extracted tables as individual UTF-8-SIG CSV files inside a ZIP archive."""
    output = io.BytesIO()
    used_filenames: set[str] = set()

    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        if include_summary_csv:
            summary_rows = [t.to_summary_dict() for t in result.tables]
            summary_df = pd.DataFrame(summary_rows)
            buf = io.StringIO()
            summary_df.to_csv(buf, index=False, lineterminator="\n")
            zf.writestr("00_extraction_summary.csv", buf.getvalue().encode("utf-8-sig"))

        for idx, tbl in enumerate(result.tables, start=1):
            base = f"{idx:02d}_{sanitize_filename(tbl.table_id)}_p{tbl.primary_page}"
            fname = f"{base}.csv"
            counter = 2
            while fname.lower() in used_filenames:
                fname = f"{base}_{counter}.csv"
                counter += 1
            used_filenames.add(fname.lower())
            zf.writestr(fname, table_to_csv_bytes(tbl))

    return output.getvalue()


def build_export_filename(source_filename: str, suffix: str, ext: str) -> str:
    """Build a clean download filename separate from the original PDF name."""
    stem = sanitize_filename(source_filename.rsplit(".", 1)[0], max_length=50)
    return f"{stem}_{suffix}.{ext.lstrip('.')}"


def dataframe_preview_copy(df: pd.DataFrame, max_rows: Optional[int] = None) -> pd.DataFrame:
    """Return a pure-string display copy so Streamlit does not coerce values."""
    view = df.head(max_rows).copy() if max_rows else df.copy()
    for col in view.columns:
        view[col] = view[col].map(lambda v: "" if v is None else str(v))
    return view


def multi_paper_tables_to_excel_bytes(
    paper_tables: list[tuple[dict, ExtractedTable]],
) -> bytes:
    """Export all tables from multiple papers into one Excel workbook.

    Each worksheet is meaningfully named with its source paper prefix and table ID.
    """
    wb = Workbook()
    used_names: set[str] = set()

    # Summary index sheet
    summary_ws = wb.active
    summary_ws.title = sanitize_excel_sheet_name("All_Papers_Index", used_names)
    headers = [
        "Paper Title",
        "Filename",
        "Table ID",
        "Page(s)",
        "Caption",
        "Rows",
        "Cols",
        "Method",
        "Validation Status",
    ]
    navy_fill = PatternFill(start_color="0F2942", end_color="0F2942", fill_type="solid")
    for c_idx, h in enumerate(headers, start=1):
        cell = summary_ws.cell(row=1, column=c_idx, value=h)
        cell.font = Font(name="Calibri", size=10.5, bold=True, color="FFFFFF")
        cell.fill = navy_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r_idx, (paper, tbl) in enumerate(paper_tables, start=2):
        vals = [
            paper.get("title") or paper.get("filename", ""),
            paper.get("filename", ""),
            tbl.table_id,
            tbl.page_label,
            tbl.caption or "(Not detected)",
            str(tbl.row_count),
            str(tbl.col_count),
            tbl.extraction_method,
            tbl.validation_status,
        ]
        for c_idx, v in enumerate(vals, start=1):
            summary_ws.cell(row=r_idx, column=c_idx, value=v)

    for paper, tbl in paper_tables:
        stem = sanitize_filename(str(paper.get("filename", "paper")).rsplit(".", 1)[0], max_length=14)
        ws_label = f"{stem}_{tbl.table_id}"
        ws = wb.create_sheet()
        ws.title = sanitize_excel_sheet_name(ws_label, used_names)
        _style_worksheet_for_table(ws, tbl)

    output = io.BytesIO()
    wb.save(output)
    return output.getvalue()


def multi_paper_tables_to_csv_zip_bytes(
    paper_tables: list[tuple[dict, ExtractedTable]],
) -> bytes:
    """Package all extracted tables from multiple papers as individual CSVs inside a ZIP."""
    output = io.BytesIO()
    used_filenames: set[str] = set()
    with zipfile.ZipFile(output, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        index_rows = []
        for idx, (paper, tbl) in enumerate(paper_tables, start=1):
            stem = sanitize_filename(str(paper.get("filename", "paper")).rsplit(".", 1)[0], max_length=25)
            base = f"{idx:02d}_{stem}_{sanitize_filename(tbl.table_id)}_p{tbl.primary_page}"
            fname = f"{base}.csv"
            counter = 2
            while fname.lower() in used_filenames:
                fname = f"{base}_{counter}.csv"
                counter += 1
            used_filenames.add(fname.lower())
            zf.writestr(fname, table_to_csv_bytes(tbl))
            index_rows.append(
                {
                    "CSV File": fname,
                    "Paper Title": paper.get("title", ""),
                    "Source PDF": paper.get("filename", ""),
                    "Table ID": tbl.table_id,
                    "Page(s)": tbl.page_label,
                    "Caption": tbl.caption,
                    "Method": tbl.extraction_method,
                    "Validation Status": tbl.validation_status,
                }
            )
        if index_rows:
            buf = io.StringIO()
            pd.DataFrame(index_rows).to_csv(buf, index=False, lineterminator="\n")
            zf.writestr("00_all_papers_index.csv", buf.getvalue().encode("utf-8-sig"))
    return output.getvalue()
