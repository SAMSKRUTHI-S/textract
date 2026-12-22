"""Tests for PDF validation, page counting, and scanned-page detection."""

from __future__ import annotations

from src.pdf_processor import (
    analyze_pdf_pages,
    count_pdf_pages,
    is_page_scanned,
    render_page_to_png_bytes,
    validate_pdf,
)


def test_valid_pdf_upload(single_table_pdf_bytes: bytes) -> None:
    res = validate_pdf(single_table_pdf_bytes, filename="concrete_paper.pdf")
    assert res.is_valid is True
    assert res.filename == "concrete_paper.pdf"
    assert res.page_count == 1
    assert res.file_size_bytes > 0
    assert res.is_encrypted is False
    assert res.error_message == ""


def test_invalid_pdf_non_pdf_bytes() -> None:
    res = validate_pdf(b"This is just plain text, not a PDF.", filename="fake.pdf")
    assert res.is_valid is False
    assert "%PDF-" in res.error_message


def test_invalid_pdf_empty_bytes() -> None:
    res = validate_pdf(b"", filename="empty.pdf")
    assert res.is_valid is False
    assert "empty" in res.error_message.lower()


def test_invalid_pdf_corrupted_stream() -> None:
    corrupted = b"%PDF-1.7\n1 0 obj\n<< /Corrupt true >>\nendobj\nGARBAGE_EOF"
    res = validate_pdf(corrupted, filename="corrupt.pdf")
    assert res.is_valid is False
    assert res.error_message != ""


def test_count_pdf_pages(multi_table_pdf_bytes: bytes) -> None:
    assert count_pdf_pages(multi_table_pdf_bytes) == 2


def test_scanned_page_detection_positive(scanned_image_pdf_bytes: bytes) -> None:
    total, infos = analyze_pdf_pages(scanned_image_pdf_bytes)
    assert total == 1
    assert len(infos) == 1
    assert infos[0].is_scanned is True


def test_scanned_page_detection_negative(single_table_pdf_bytes: bytes) -> None:
    total, infos = analyze_pdf_pages(single_table_pdf_bytes)
    assert total == 1
    assert infos[0].is_scanned is False


def test_is_page_scanned_heuristic() -> None:
    assert is_page_scanned(text_char_count=0, word_count=0, image_count=1, image_area_ratio=0.8) is True
    assert is_page_scanned(text_char_count=1200, word_count=190, image_count=2, image_area_ratio=0.4) is False
    assert is_page_scanned(text_char_count=10, word_count=2, image_count=0, image_area_ratio=0.0) is False


def test_render_page_preview(single_table_pdf_bytes: bytes) -> None:
    png_bytes = render_page_to_png_bytes(single_table_pdf_bytes, page_number=1, dpi=96)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(png_bytes) > 500
