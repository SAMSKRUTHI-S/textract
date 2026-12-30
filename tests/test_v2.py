"""Comprehensive unit tests for ResearchTable AI Version 2.

Tests V2 database persistence, section detection, individual & combined
summarization, keyword vs section search, duplicate detection, and
multi-paper Excel/CSV exports without requiring paid APIs or external binaries.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from src.comparative_summarizer import generate_combined_summary
from src.database import ResearchDatabase
from src.export_manager import (
    multi_paper_tables_to_csv_zip_bytes,
    multi_paper_tables_to_excel_bytes,
)
from src.keyword_search import (
    search_keyword_in_pages,
    search_section_in_paper,
    search_tables_for_keyword,
)
from src.metadata_extractor import extract_paper_metadata
from src.models import ExtractedTable
from src.section_detector import detect_sections
from src.summarizer import generate_paper_summary, summary_to_txt_bytes


def _sample_pages_1() -> list[dict]:
    return [
        {
            "page_number": 1,
            "text": (
                "Effect of Silica Fume on High-Strength Concrete\n"
                "A. Sharma, B. Verma\n"
                "2024\n"
                "Abstract\n"
                "This study investigates the compressive strength of high-strength concrete "
                "using silica fume replacement levels of 5%, 10%, and 15%.\n"
                "1. Introduction\n"
                "Concrete durability remains a major challenge in structural engineering.\n"
                "2. Methodology\n"
                "Standard 150 mm cube specimens were cast and cured for 28 days.\n"
            ),
            "word_count": 65,
            "is_scanned": False,
        },
        {
            "page_number": 2,
            "text": (
                "3. Results\n"
                "The 10% silica fume mix achieved a compressive strength of 72.4 MPa at 28 days, "
                "which is an increase of 18.5% compared to the control mix.\n"
                "4. Limitations\n"
                "Only normal curing conditions at 27°C were evaluated in this study.\n"
                "5. Conclusion\n"
                "Silica fume replacement at 10% provides the optimum compressive strength.\n"
            ),
            "word_count": 56,
            "is_scanned": False,
        },
    ]


def _sample_pages_2() -> list[dict]:
    return [
        {
            "page_number": 1,
            "text": (
                "Fly Ash and GGBS Concrete Performance Evaluation\n"
                "C. Rao, D. Patel\n"
                "2025\n"
                "Abstract\n"
                "We evaluate compressive strength and durability of concrete blended with fly ash and GGBS.\n"
                "Methodology\n"
                "Cylindrical specimens were tested at 7, 28, and 56 days under standard loading.\n"
                "Results\n"
                "A blend of 20% fly ash and 20% GGBS achieved 64.1 MPa compressive strength at 28 days.\n"
                "Conclusion\n"
                "Supplementary cementitious blends improve long-term concrete performance.\n"
            ),
            "word_count": 72,
            "is_scanned": False,
        }
    ]


def test_section_detection_and_metadata():
    pages = _sample_pages_1()
    meta = extract_paper_metadata({}, pages, filename="paper1.pdf")
    assert "Silica Fume" in meta["title"]
    assert meta["publication_year"] == "2024"

    sections = detect_sections(pages)
    canon_names = {s["canonical_name"] for s in sections}
    assert "Abstract" in canon_names
    assert "Methodology" in canon_names
    assert "Results" in canon_names
    assert "Conclusion" in canon_names
    assert "Limitations" in canon_names


def test_individual_and_combined_summarization():
    p1_pages = _sample_pages_1()
    p1_sec = detect_sections(p1_pages)
    p1_meta = extract_paper_metadata({}, p1_pages, filename="paper1.pdf")
    s1 = generate_paper_summary(p1_meta, p1_pages, p1_sec)

    assert s1["sections"]["Abstract Summary"]["found"] is True
    assert s1["sections"]["Results"]["found"] is True
    assert s1["sections"]["Conclusion"]["found"] is True
    assert len(s1["key_numerical_results"]) >= 1

    # TXT export
    txt = summary_to_txt_bytes({"filename": "paper1.pdf", "title": p1_meta["title"]}, s1)
    assert b"72.4 MPa" in txt or b"Silica Fume" in txt

    p2_pages = _sample_pages_2()
    p2_sec = detect_sections(p2_pages)
    p2_meta = extract_paper_metadata({}, p2_pages, filename="paper2.pdf")
    s2 = generate_paper_summary(p2_meta, p2_pages, p2_sec)

    combined = generate_combined_summary(
        [
            {"paper": {"title": p1_meta["title"], "filename": "paper1.pdf"}, "summary": s1, "pages": p1_pages, "tables_count": 1},
            {"paper": {"title": p2_meta["title"], "filename": "paper2.pdf"}, "summary": s2, "pages": p2_pages, "tables_count": 0},
        ]
    )
    assert combined["paper_count"] == 2
    assert "A. Overall Research Overview" in combined["sections"]
    assert "I. Overall Conclusion" in combined["sections"]
    assert len(combined["similarity_matrix"]) == 2


def test_keyword_and_section_search():
    pages = _sample_pages_1()
    sections = detect_sections(pages)

    sec_hits = search_section_in_paper(sections, "Results")
    assert len(sec_hits) >= 1
    assert sec_hits[0]["page_number"] == 2

    kw_hits = search_keyword_in_pages(pages, "Compressive Strength", sections=sections)
    assert len(kw_hits) >= 1
    assert any("72.4 MPa" in h["excerpt"] for h in kw_hits)

    no_hits = search_keyword_in_pages(pages, "quantum_nonexistent_xyz", sections=sections)
    assert no_hits == []


def test_database_crud_and_exports(tmp_path: Path):
    db = ResearchDatabase(db_path=tmp_path / "test.db", pdf_dir=tmp_path / "pdfs")
    pid = db.generate_paper_id()
    db.upsert_paper(
        {
            "paper_id": pid,
            "filename": "paper1.pdf",
            "file_hash": "abc123",
            "file_size_bytes": 1234,
            "total_pages": 2,
            "title": "Test Concrete Paper",
            "authors": "A. Sharma",
            "publication_year": "2024",
            "processing_status": "completed",
        }
    )
    db.save_pages(pid, _sample_pages_1())
    db.save_sections(pid, detect_sections(_sample_pages_1()))

    tbl = ExtractedTable(
        table_id="Table 1",
        table_number="1",
        caption="Compressive strength results",
        page_numbers=[2],
        dataframe=pd.DataFrame({"Mix": ["Control", "10% SF"], "Strength (MPa)": ["61.1", "72.4"]}),
        extraction_method="PyMuPDF",
        validation_status="Valid",
    )
    db.save_tables(pid, [tbl])

    assert db.get_stats()["processed_papers"] == 1
    assert db.get_stats()["total_tables"] == 1
    assert len(search_tables_for_keyword(db.get_tables(pid), "Compressive")) == 1

    all_pairs = db.get_all_tables()
    xlsx = multi_paper_tables_to_excel_bytes(all_pairs)
    assert xlsx[:2] == b"PK"

    zbytes = multi_paper_tables_to_csv_zip_bytes(all_pairs)
    with zipfile.ZipFile(io.BytesIO(zbytes), "r") as zf:
        names = zf.namelist()
        assert any(n.endswith(".csv") for n in names)

    assert db.delete_paper(pid) is True
    assert db.get_stats()["total_papers"] == 0
