"""Tests for hybrid table extraction, empty cells, numeric preservation, multi-page merge, and OCR."""

from __future__ import annotations

from unittest.mock import patch

from src.models import ExtractionConfig
from src.ocr_processor import OCRTableCandidate
from src.pipeline import extract_tables_from_pdf


def test_extract_single_table(single_table_pdf_bytes: bytes) -> None:
    result = extract_tables_from_pdf(single_table_pdf_bytes, filename="single.pdf")
    assert result.total_pages == 1
    assert result.total_tables_detected == 1
    assert result.pages_with_tables == [1]

    tbl = result.tables[0]
    assert tbl.row_count == 3
    assert tbl.col_count == 3
    assert tbl.table_number == "1"
    assert "Table 1" in tbl.caption
    assert tbl.dataframe.iloc[0, 2] == "28.40"
    assert tbl.dataframe.iloc[2, 2] == "47.85"
    assert tbl.ocr_used is False


def test_extract_multiple_tables(multi_table_pdf_bytes: bytes) -> None:
    result = extract_tables_from_pdf(multi_table_pdf_bytes, filename="multi.pdf")
    assert result.total_pages == 2
    assert result.total_tables_detected == 2
    assert result.pages_with_tables == [1, 2]
    assert [t.table_number for t in result.tables] == ["1", "2"]


def test_extract_no_tables(no_table_pdf_bytes: bytes) -> None:
    result = extract_tables_from_pdf(no_table_pdf_bytes, filename="prose_only.pdf")
    assert result.total_pages == 2
    assert result.total_tables_detected == 0
    assert result.pages_with_tables == []
    assert result.successful_tables_count == 0


def test_empty_cells_preserved(empty_cells_pdf_bytes: bytes) -> None:
    result = extract_tables_from_pdf(empty_cells_pdf_bytes, filename="empty_cells.pdf")
    assert result.total_tables_detected == 1
    tbl = result.tables[0]
    df = tbl.dataframe

    # S-02 has empty 7-day cell; S-03 has empty 28-day and Remarks cells
    assert df.iloc[1, 1] == ""
    assert df.iloc[2, 2] == ""
    assert df.iloc[2, 3] == ""
    assert tbl.empty_cell_count >= 3


def test_numerical_and_scientific_values_preserved(numeric_values_pdf_bytes: bytes) -> None:
    result = extract_tables_from_pdf(numeric_values_pdf_bytes, filename="numeric.pdf")
    assert result.total_tables_detected == 1
    df = result.tables[0].dataframe
    flat = " | ".join(str(v) for v in df.values.flatten().tolist())

    assert "32.50 GPa" in flat
    assert "+4.25%" in flat
    assert "±0.80" in flat
    assert "-0.045 mm/m" in flat
    assert "-12.0%" in flat
    assert "1.45E-12" in flat
    assert "±2.0E-13" in flat


def test_multipage_table_merging(multipage_table_pdf_bytes: bytes) -> None:
    cfg = ExtractionConfig(merge_multipage_tables=True)
    result = extract_tables_from_pdf(multipage_table_pdf_bytes, filename="multipage.pdf", config=cfg)
    assert result.total_tables_detected == 1
    tbl = result.tables[0]
    assert tbl.is_multipage is True
    assert tbl.page_numbers == [1, 2]
    assert tbl.row_count == 4


def test_scanned_pdf_triggers_ocr_path_mocked(scanned_image_pdf_bytes: bytes) -> None:
    """Verify scanned-page routing and OCR flagging even when Tesseract binary is absent."""
    fake_candidate = OCRTableCandidate(
        rows=[
            ["Mix", "Days", "MPa"],
            ["M1", "28", "42.5"],
        ],
        bbox_pdf=(40.0, 60.0, 420.0, 260.0),
        method="Tesseract OCR (Grid)",
        mean_ocr_confidence=86.5,
        warnings=["Extracted via Tesseract OCR (grid-based). Verify manually."],
    )
    with patch(
        "src.table_extractor.extract_tables_from_scanned_page",
        return_value=([fake_candidate], []),
    ) as mock_ocr:
        result = extract_tables_from_pdf(scanned_image_pdf_bytes, filename="scan.pdf")

    assert mock_ocr.called
    assert 1 in result.pages_requiring_ocr
    assert result.total_tables_detected == 1
    tbl = result.tables[0]
    assert tbl.ocr_used is True
    assert tbl.validation_status == "Needs Review"
    assert tbl.needs_review is True
    assert "OCR" in tbl.extraction_method


def test_scanned_pdf_real_environment_behavior(scanned_image_pdf_bytes: bytes) -> None:
    """Without mocking: never fabricate data; either OCR extracts or warning is reported."""
    result = extract_tables_from_pdf(scanned_image_pdf_bytes, filename="scan_real.pdf")
    assert 1 in result.pages_requiring_ocr
    if result.total_tables_detected == 0:
        assert any("tesseract" in w.lower() or "ocr" in w.lower() for w in result.warnings)
    else:
        assert all(t.ocr_used for t in result.tables)


def test_invalid_pdf_raises_clear_error() -> None:
    try:
        extract_tables_from_pdf(b"not a pdf", filename="bad.pdf")
        assert False, "Expected ValueError for invalid PDF bytes"
    except ValueError as exc:
        assert "invalid" in str(exc).lower() or "%pdf-" in str(exc).lower()


def test_dogid_style_paper_extracts_only_real_tables_not_prose_or_figures() -> None:
    """Regression test mirroring the DogID paper layout (emails, prose, Fig. 1/3, Table 1/2, refs)."""
    import io
    from PIL import Image, ImageDraw
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    styles = getSampleStyleSheet()

    # Create a non-table bar chart PNG (Fig. 3 style)
    chart = Image.new("RGB", (520, 260), color="white")
    cd = ImageDraw.Draw(chart)
    cd.line([(60, 220), (490, 220)], fill="black", width=2)
    cd.line([(60, 30), (60, 220)], fill="black", width=2)
    cd.rectangle([100, 120, 160, 220], fill="#1D63B8")
    cd.rectangle([220, 80, 280, 220], fill="#1D63B8")
    cd.rectangle([340, 150, 400, 220], fill="#1D63B8")
    chart_buf = io.BytesIO()
    chart.save(chart_buf, format="PNG")
    chart_buf.seek(0)

    # Create a diagram box PNG (Fig. 1 style architecture boxes)
    diag = Image.new("RGB", (600, 180), color="white")
    dd = ImageDraw.Draw(diag)
    for i in range(4):
        x = 20 + i * 145
        dd.rounded_rectangle([x, 45, x + 120, 130], radius=12, outline="#1D63B8", width=3, fill="#EFF6FF")
        dd.text((x + 25, 80), f"Stage {i + 1}", fill="black")
    diag_buf = io.BytesIO()
    diag.save(diag_buf, format="PNG")
    diag_buf.seek(0)

    t1 = Table(
        [
            ["Evaluation metric", "Result"],
            ["Rank-1 accuracy", "94.92%"],
            ["Rank-5 accuracy", "99.08%"],
            ["Mean average precision (mAP)", "95.00%"],
            ["Equal error rate (EER)", "1.33%"],
            ["Genuine similarity", "0.833 (SD 0.046, n = 3)"],
            ["Impostor similarity", "0.320 (SD 0.065, n = 12)"],
        ],
        colWidths=[2.6 * inch, 2.2 * inch],
    )
    t1.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))

    t2 = Table(
        [
            ["Evaluation metric", "Result"],
            ["Rank-1 accuracy", "96.62%"],
            ["Rank-5 accuracy", "99.12%"],
            ["Mean average precision (mAP)", "95.68%"],
            ["Equal error rate (EER)", "1.33%"],
        ],
        colWidths=[2.6 * inch, 2.2 * inch],
    )
    t2.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.8, colors.black), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]))

    story = [
        Paragraph("DogID: Quality-Gated Canine Nose-Print Identification Pipeline", styles["Heading1"]),
        Paragraph("author1@gmail.com  author2@gmail.com  author3@gmail.com  author4@gmail.com", styles["Normal"]),
        Paragraph("Abstract", styles["Heading2"]),
        Paragraph(
            "The patterns of ridges and furrows present on a dog nose create a unique pattern similar to "
            "human fingerprints. This paper introduces DogID, a photo based identification system that "
            "achieves high retrieval rates in the top ranks and small error rates.",
            styles["Normal"],
        ),
        Paragraph("1. Introduction", styles["Heading2"]),
        Paragraph(
            "Animal nose print recognition is used to identify unique individual dogs by looking at the "
            "characteristics that distinguish them in uncontrolled environments with varying lighting.",
            styles["Normal"],
        ),
        PageBreak(),
        Paragraph("3. Proposed DogID Architecture", styles["Heading2"]),
        RLImage(diag_buf, width=5.6 * inch, height=1.7 * inch),
        Paragraph("Fig. 1. The DogID architecture.", styles["Normal"]),
        PageBreak(),
        Paragraph("Table 1. Evaluation metrics for the DogID system under the leave-one-out protocol.", styles["Heading4"]),
        Spacer(1, 6),
        t1,
        PageBreak(),
        Paragraph("Table 2. Evaluation metrics for DogID under the large-dataset multi-image-per-dog protocol.", styles["Heading4"]),
        Spacer(1, 6),
        t2,
        PageBreak(),
        RLImage(chart_buf, width=5.0 * inch, height=2.5 * inch),
        Paragraph("Fig. 3. Direct comparison of metrics across the two evaluation conditions.", styles["Normal"]),
        Spacer(1, 16),
        Paragraph("9. References", styles["Heading2"]),
        Paragraph("1. Bae, H.B., Pak, D.: Dog nose-print identification. https://doi.org/10.1109/ACCESS.2021", styles["Normal"]),
        Paragraph("2. Choi, H.I., Kim, M.Y.: Study on canine nose pattern. https://doi.org/10.3390/ani1112", styles["Normal"]),
    ]

    buf = io.BytesIO()
    SimpleDocTemplate(buf, pagesize=letter).build(story)
    pdf_bytes = buf.getvalue()

    res = extract_tables_from_pdf(pdf_bytes, filename="dogid_regression.pdf")

    # MUST extract ONLY Table 1 and Table 2 — ZERO prose, emails, references, or figures!
    assert res.total_tables_detected == 2, f"Expected 2 tables, got {res.total_tables_detected}: {[t.table_id for t in res.tables]}"
    assert res.pages_with_tables == [3, 4]
    assert [t.table_number for t in res.tables] == ["1", "2"]
    assert res.tables[0].row_count == 6
    assert res.tables[1].row_count == 4
    assert res.tables[0].dataframe.iloc[0, 1] == "94.92%"
    assert res.tables[1].dataframe.iloc[0, 1] == "96.62%"
    # Every extracted table has a crisp cropped PNG preview
    assert res.tables[0].image_png_bytes is not None and res.tables[0].image_png_bytes.startswith(b"\x89PNG")
    # Figures are collected cleanly in their OWN separate list (not inside tables!)
    fig_ids = [f.figure_id for f in res.figures]
    assert "Fig. 1" in fig_ids
    assert "Fig. 3" in fig_ids


def test_opencv_table_image_grid_classifier() -> None:
    """OpenCV detects true table-grid images and rejects bar charts / diagrams."""
    from PIL import Image, ImageDraw
    from src.ocr_processor import image_looks_like_table_grid

    # True bordered 4x3 table image
    tbl_img = Image.new("RGB", (600, 320), color="white")
    d = ImageDraw.Draw(tbl_img)
    for r in range(5):
        y = 30 + r * 60
        d.line([(40, y), (560, y)], fill="black", width=3)
    for c in range(4):
        x = 40 + c * 173
        d.line([(x, 30), (x, 270)], fill="black", width=3)
    is_grid, cells = image_looks_like_table_grid(tbl_img)
    assert is_grid is True
    assert len(cells) == 4
    assert len(cells[0]) == 3

    # Non-table bar chart image
    chart_img = Image.new("RGB", (600, 320), color="white")
    cd = ImageDraw.Draw(chart_img)
    cd.line([(60, 260), (540, 260)], fill="black", width=3)
    cd.line([(60, 40), (60, 260)], fill="black", width=3)
    cd.rectangle([120, 120, 200, 260], fill="blue")
    cd.rectangle([280, 80, 360, 260], fill="blue")
    is_grid_chart, _ = image_looks_like_table_grid(chart_img)
    assert is_grid_chart is False


def test_prose_email_and_reference_rejection() -> None:
    """Ensure non-bordered prose, author emails, and bibliography rows are strictly rejected."""
    from src.table_detector import looks_like_prose_or_layout_box

    prose_rows = [
        ["The", "patterns", "of", "ridges", "and", "furrows"],
        ["create", "a", "unique", "pattern", "for", "dogs"],
        ["that", "can", "be", "used", "without", "tags"],
    ]
    assert looks_like_prose_or_layout_box(prose_rows, is_bordered_or_lined=False, has_table_caption=False) is True

    email_rows = [
        ["Author A", "vibodh.vr14@gmail.com"],
        ["Author B", "pramila8287@gmail.com"],
    ]
    assert looks_like_prose_or_layout_box(email_rows, is_bordered_or_lined=False, has_table_caption=False) is True

    ref_rows = [
        ["1. Bae, H.B.", "IEEE Access 2021 https://doi.org/10.1109/x"],
        ["2. Choi, H.I.", "Animals 2021 https://doi.org/10.3390/y"],
    ]
    assert looks_like_prose_or_layout_box(ref_rows, is_bordered_or_lined=True, has_table_caption=False) is True
