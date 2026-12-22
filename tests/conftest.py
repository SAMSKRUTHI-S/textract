"""Shared pytest fixtures generating synthetic PDFs in memory for testing."""

from __future__ import annotations

import io
import pytest
from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def _build_pdf_bytes(story_elements: list) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )
    doc.build(story_elements)
    return buf.getvalue()


@pytest.fixture
def single_table_pdf_bytes() -> bytes:
    """Valid 1-page PDF containing one bordered table with caption."""
    styles = getSampleStyleSheet()
    cap = Paragraph("Table 1: Concrete compressive strength summary.", styles["Heading4"])
    intro = Paragraph(
        "This introductory paragraph describes the experimental setup in plain text and must not be extracted as a table.",
        styles["Normal"],
    )
    data = [
        ["Mix ID", "Age (days)", "Strength (MPa)"],
        ["M1", "7", "28.40"],
        ["M1", "28", "42.10"],
        ["M2", "28", "47.85"],
    ]
    tbl = Table(data, colWidths=[1.5 * inch, 1.5 * inch, 1.8 * inch])
    tbl.setStyle(
        TableStyle(
            [
                ("GRID", (0, 0), (-1, -1), 0.75, colors.black),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
            ]
        )
    )
    return _build_pdf_bytes([intro, Spacer(1, 12), cap, Spacer(1, 6), tbl])


@pytest.fixture
def multi_table_pdf_bytes() -> bytes:
    """Valid 2-page PDF containing multiple distinct tables."""
    styles = getSampleStyleSheet()
    t1 = Table(
        [
            ["Material", "Density (kg/m3)", "Absorption (%)"],
            ["Sand", "2640", "1.20%"],
            ["Gravel", "2710", "0.55%"],
        ],
        colWidths=[1.8 * inch, 1.5 * inch, 1.5 * inch],
    )
    t1.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.7, colors.black)]))

    t2 = Table(
        [
            ["Sample", "Load (kN)", "Temp (°C)"],
            ["A1", "120.5", "22.5"],
            ["A2", "134.8", "23.0"],
        ],
        colWidths=[1.6 * inch, 1.6 * inch, 1.6 * inch],
    )
    t2.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.7, colors.black)]))

    story = [
        Paragraph("Table 1: Aggregate properties.", styles["Heading4"]),
        Spacer(1, 6),
        t1,
        PageBreak(),
        Paragraph("Table 2: Load testing results.", styles["Heading4"]),
        Spacer(1, 6),
        t2,
    ]
    return _build_pdf_bytes(story)


@pytest.fixture
def no_table_pdf_bytes() -> bytes:
    """Valid 2-page text-only PDF containing NO tables."""
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Introduction", styles["Heading2"]),
        Paragraph(
            "Academic literature reviews often discuss prior findings across several paragraphs "
            "without presenting structured numerical tables. This page is pure narrative prose.",
            styles["Normal"],
        ),
        PageBreak(),
        Paragraph("Discussion", styles["Heading2"]),
        Paragraph(
            "Additional narrative text continues here. ResearchTable AI should report zero tables "
            "rather than fabricating or erroneously extracting prose paragraphs.",
            styles["Normal"],
        ),
    ]
    return _build_pdf_bytes(story)


@pytest.fixture
def empty_cells_pdf_bytes() -> bytes:
    """Valid PDF with intentional empty cells that must be preserved."""
    styles = getSampleStyleSheet()
    data = [
        ["Specimen", "7-day (MPa)", "28-day (MPa)", "Remarks"],
        ["S-01", "24.50", "38.20", "OK"],
        ["S-02", "", "41.10", "Skipped 7d"],
        ["S-03", "27.00", "", ""],
    ]
    tbl = Table(data, colWidths=[1.2 * inch, 1.3 * inch, 1.3 * inch, 1.5 * inch])
    tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.7, colors.black)]))
    return _build_pdf_bytes([Paragraph("Table 1: Specimens with missing tests.", styles["Heading4"]), tbl])


@pytest.fixture
def numeric_values_pdf_bytes() -> bytes:
    """Valid PDF containing decimals, trailing zeros, negatives, %, units, and scientific notation."""
    styles = getSampleStyleSheet()
    data = [
        ["Parameter", "Value", "Change (%)", "Error Band"],
        ["Modulus", "32.50 GPa", "+4.25%", "±0.80"],
        ["Shrinkage", "-0.045 mm/m", "-12.0%", "±0.005"],
        ["Permeability", "1.45E-12", "-30.5%", "±2.0E-13"],
    ]
    tbl = Table(data, colWidths=[1.4 * inch, 1.4 * inch, 1.3 * inch, 1.3 * inch])
    tbl.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.7, colors.black)]))
    return _build_pdf_bytes([Paragraph("Table 1: Numerical precision check.", styles["Heading4"]), tbl])


@pytest.fixture
def multipage_table_pdf_bytes() -> bytes:
    """Valid 2-page PDF with one table split across consecutive pages."""
    styles = getSampleStyleSheet()
    part1 = [
        ["ID", "Mix", "Strength (MPa)"],
        ["1", "FA-0", "55.0"],
        ["2", "FA-10", "58.2"],
    ]
    part2 = [
        ["ID", "Mix", "Strength (MPa)"],
        ["3", "FA-20", "56.9"],
        ["4", "FA-30", "51.4"],
    ]
    t1 = Table(part1, colWidths=[1.2 * inch, 1.6 * inch, 1.8 * inch])
    t1.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.7, colors.black)]))
    t2 = Table(part2, colWidths=[1.2 * inch, 1.6 * inch, 1.8 * inch])
    t2.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.7, colors.black)]))

    story = [
        Paragraph("Table 3: Full test series.", styles["Heading4"]),
        t1,
        PageBreak(),
        Paragraph("Table 3 (continued): Full test series.", styles["Heading4"]),
        t2,
    ]
    return _build_pdf_bytes(story)


@pytest.fixture
def scanned_image_pdf_bytes() -> bytes:
    """Image-only (scanned-style) PDF with zero selectable text."""
    img = Image.new("RGB", (800, 1000), color="white")
    draw = ImageDraw.Draw(img)
    # Draw a simple table grid image
    x0, y0, cw, rh = 80, 120, 200, 70
    for r in range(4):
        for c in range(3):
            draw.rectangle([x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh], outline="black", width=3)
    draw.text((x0 + 20, y0 + 25), "Mix", fill="black")
    draw.text((x0 + cw + 20, y0 + 25), "Days", fill="black")
    draw.text((x0 + 2 * cw + 20, y0 + 25), "MPa", fill="black")
    draw.text((x0 + 20, y0 + rh + 25), "M1", fill="black")
    draw.text((x0 + cw + 20, y0 + rh + 25), "28", fill="black")
    draw.text((x0 + 2 * cw + 20, y0 + rh + 25), "42.5", fill="black")

    img_buf = io.BytesIO()
    img.save(img_buf, format="PNG")
    img_buf.seek(0)

    rl_img = RLImage(img_buf, width=6.5 * inch, height=8.2 * inch)
    return _build_pdf_bytes([rl_img])
