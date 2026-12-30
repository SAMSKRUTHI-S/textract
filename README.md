# ResearchTable AI – Version 2.0

**Multi-Paper Research Extraction, Intelligent Summarization & Keyword-Based Search**

ResearchTable AI Version 2 upgrades the single-paper Version 1 table extractor into a complete local multi-paper research analysis platform—preserving all Version 1 table extraction capabilities (PyMuPDF, pdfplumber, Camelot, Tesseract OCR, validation, and styled exports) with zero paid API keys required.

## Version 2 Enhancements

1. **Two Primary Workflows on Dashboard**
   - **Option 1: Keyword-Based Search** — Search predefined sections (`Abstract`, `Results`, `Methodology`, `Conclusion`, etc.) or custom keywords (`Compressive Strength`, `Accuracy`, etc.) with both *Section* and *Literal* search modes, page references, relevance scores, and matching tables.
   - **Option 2: Multiple Paper Upload & Analysis** — Upload 10+ PDFs per batch, inspect file sizes, remove queued files before processing, detect duplicates (SHA-256), and process each PDF independently so one failed file never stops the rest.
2. **Individual Paper Summarization** (`src/summarizer.py`)
   - Offline **TF-IDF + TextRank** extractive summarizer producing 10 structured categories: Abstract Summary, Research Problem, Research Objectives, Methodology, Materials/Dataset, Important Findings, Results, Conclusion, Limitations, and Future Scope.
   - Download individual summaries as **TXT** or **PDF**.
3. **Combined Multi-Paper Summarization** (`src/comparative_summarizer.py`)
   - Generates sections **A–I** comparing objectives, methodologies, findings, quantitative results, similarities (TF-IDF cosine similarity), differences, explicit research gaps, and overall conclusions—strictly source-grounded.
4. **SQLite Persistence & Paper Collection Manager** (`src/database.py`, `src/paper_manager.py`)
   - Persists paper metadata, extracted text, detected sections, tables, and summaries locally in `data/researchtable_v2.db`.
   - Survives app restarts without re-extracting previously processed papers.
   - Supports viewing, searching, reprocessing, and removing papers.
5. **Multi-Paper Table Exports** (`src/export_manager.py`)
   - Download individual tables (CSV / Excel), filtered tables, or all tables across all papers in a single **Excel workbook** (one meaningfully named sheet per paper+table) or **CSV ZIP archive**.

## Project Structure

```text
textract/
├── app.py                        # Streamlit V2 Dashboard & 7-page UI
├── requirements.txt              # Python dependencies
├── pytest.ini
├── README.md
├── src/
│   ├── __init__.py
│   ├── models.py                 # V1 data models (preserved)
│   ├── pdf_processor.py          # V1 PDF validation & inspection
│   ├── table_detector.py         # V1 table & caption detection
│   ├── table_extractor.py        # V1 hybrid table extraction
│   ├── table_validator.py        # V1 deterministic table validation
│   ├── ocr_processor.py          # V1 Tesseract OCR support
│   ├── pipeline.py               # V1 single-PDF pipeline
│   ├── export_manager.py         # V1 + V2 multi-paper Excel/CSV ZIP exports
│   ├── utils.py                  # V1 shared utilities
│   ├── database.py               # V2 SQLite persistence layer
│   ├── metadata_extractor.py     # V2 title/authors/year/DOI extractor
│   ├── document_parser.py        # V2 page-by-page text parser
│   ├── section_detector.py       # V2 academic section detector
│   ├── summarizer.py             # V2 offline TF-IDF + TextRank summarizer
│   ├── comparative_summarizer.py # V2 combined multi-paper summarizer (A–I)
│   ├── keyword_search.py         # V2 section & literal keyword search helpers
│   ├── search_engine.py          # V2 multi-paper search orchestrator
│   ├── multi_pdf_processor.py    # V2 independent batch PDF processor
│   └── paper_manager.py          # V2 high-level collection facade
└── tests/
    ├── test_pdf_processor.py     # V1 tests
    ├── test_table_extractor.py   # V1 tests
    ├── test_table_validator.py   # V1 tests
    ├── test_export_manager.py    # V1 tests
    └── test_v2.py                # V2 tests
```

## Windows Setup & Execution

```powershell
cd "c:\Users\Samskruthi S\Downloads\tableextract\textract"
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### Run Automated Tests

```powershell
pytest -v
```

### Optional External Software (for Scanned PDFs & Camelot Lattice)
- **Tesseract OCR**: https://github.com/UB-Mannheim/tesseract/wiki
- **Ghostscript**: https://www.ghostscript.com/ (optional; `pypdfium2` handles most PDFs automatically)
