# ResearchTable AI

**Extract research paper tables intelligently.**

ResearchTable AI is a local, offline Python and Streamlit application designed to extract **only table-related data** from academic research paper PDFs—preserving rows, columns, empty cells, decimal precision, percentages, negative values, scientific notation, units, and mathematical symbols without extracting unrelated paragraphs.

Version **1.0** processes **one research paper PDF at a time** and requires **no API keys, paid services, or internet connection**.

---

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Proposed Solution](#proposed-solution)
3. [Key Features](#key-features)
4. [Technology Stack](#technology-stack)
5. [System Architecture](#system-architecture)
6. [Windows Installation Instructions](#windows-installation-instructions)
7. [External System Dependencies (Tesseract OCR & Ghostscript)](#external-system-dependencies-tesseract-ocr--ghostscript)
8. [Running the Application](#running-the-application)
9. [How to Use](#how-to-use)
10. [Running Automated Tests](#running-automated-tests)
11. [Known Limitations](#known-limitations)
12. [Future Enhancements](#future-enhancements)

---

## Problem Statement

Researchers—such as civil, mechanical, chemical, and computer science engineers—frequently need experimental results, material properties, measurements, or comparison metrics locked inside PDF tables. Manually locating tables across lengthy papers and copying cells into Excel or CSV is slow and error-prone (especially with missing values, units, negative signs, or multi-page tables).

## Proposed Solution

ResearchTable AI provides a clean, research-oriented desktop web interface powered by a **hybrid table extraction pipeline** that combines:

1. **PyMuPDF (`fitz`)** – Fast PDF validation, page analysis, caption detection, table finding, and page preview rendering.
2. **pdfplumber** – Accurate extraction for bordered tables (`lines` strategy) and academic *booktabs* / borderless tables (`lines+text` and `text` strategies).
3. **Camelot (`camelot-py`)** – Fallback `lattice` and `stream` extraction for complex academic layouts.
4. **Tesseract OCR (`pytesseract` + OpenCV)** – Table grid/layout recognition for scanned or image-based PDF pages.

Instead of blindly dumping outputs from every engine (which produces duplicates), overlapping detections on each page are ranked using structural quality checks so only the cleanest extraction per table region is kept.

---

## Key Features

- **Single-PDF Validation & Safety:** Checks PDF magic header, empty files, corruption, and encryption. Never modifies or overwrites the uploaded PDF; temporary files are cleaned up automatically.
- **Selective Table Extraction:** Filters out unrelated paragraphs, references, and layout boxes.
- **Caption & Identifier Detection:** Automatically links nearby `Table 1:`, `TABLE II.`, `Table 3 (continued)`, etc. captions, or generates clear fallback identifiers (`Table_P3_1`).
- **Value Preservation:** Stores every cell verbatim as text so trailing zeros (`340.0`), percentages (`0.20%`), negative signs (`-0.042%`), scientific notation (`1.45E-12`), units (`32.50 GPa`), `±`, Greek letters, and empty cells (`""`) are never silently altered or fabricated.
- **Multi-Page Table Merging:** Detects and stitches consecutive-page continuation tables with matching headers or `(continued)` captions.
- **Duplicate Removal:** Bounding-box IoU matching plus exact/near-duplicate content fingerprinting.
- **Transparent Validation vs. Heuristic Confidence:** Clearly separates deterministic structural checks (*Valid*, *Valid with Warnings*, *Needs Review*, *Failed*) from the heuristic *Estimated Confidence* score.
- **OCR Transparency:** Pages needing OCR are flagged clearly, and OCR-extracted tables always display a manual verification notice.
- **Flexible Exports:**
  - Individual table **CSV** (UTF-8 with BOM for proper symbol display in Excel on Windows).
  - Individual table **Excel (`.xlsx`)** with clean academic navy/blue formatting and text-formatted cells.
  - All tables in a **single Excel workbook** (Summary sheet + one worksheet per table).
  - All tables as CSV files inside a **ZIP archive** (with `00_extraction_summary.csv`).
- **Original Page Preview:** Visually verify any extracted table against the rendered source PDF page directly inside the UI.

---

## Technology Stack

| Layer | Technology |
| --- | --- |
| Frontend UI | Streamlit (clean white academic theme, navy/blue accents, offline-safe CSS) |
| PDF Parsing & Rendering | PyMuPDF (`fitz`) |
| Primary Table Extraction | PyMuPDF, `pdfplumber` |
| Fallback Table Extraction | `camelot-py` |
| OCR (Scanned PDFs) | `pytesseract`, Tesseract OCR, OpenCV (`opencv-python-headless`), Pillow |
| Data Representation | Pandas DataFrames (exact string preservation) |
| Excel Export | `openpyxl` |
| Testing | `pytest`, ReportLab (synthetic test PDF generation) |

---

## System Architecture

```text
researchtable-ai/
│
├── app.py                        # Streamlit web application
├── requirements.txt              # Python dependencies
├── pytest.ini                    # Pytest configuration
├── README.md                     # Documentation
├── .gitignore
│
├── src/
│   ├── __init__.py               # Package exports & version
│   ├── models.py                 # Dataclasses (ExtractionConfig, ExtractedTable, PaperExtractionResult)
│   ├── utils.py                  # Dependency checks, safe filenames, text cleaning, temp-file helper
│   ├── pdf_processor.py          # PDF validation, page counting, scanned-page detection, rendering
│   ├── table_detector.py         # Caption regex matching, bbox IoU, prose filtering
│   ├── ocr_processor.py          # OpenCV preprocessing & Tesseract grid/layout OCR
│   ├── table_extractor.py        # Hybrid extraction orchestrator & multi-page merging
│   ├── table_validator.py        # Structural validation, duplicate detection, heuristic confidence
│   ├── export_manager.py         # CSV, Excel, multi-sheet workbook, and ZIP export
│   └── pipeline.py               # Single-paper end-to-end orchestration (extensible for batch v2)
│
├── assets/
│   └── logo.png                  # ResearchTable AI icon logo
│
├── sample_pdfs/
│   ├── README.md                 # Sample PDF instructions
│   └── sample_civil_engineering_paper.pdf
│
├── tests/
│   ├── __init__.py
│   ├── conftest.py               # Synthetic PDF pytest fixtures
│   ├── test_pdf_processor.py     # Validation, page count, scanned detection
│   ├── test_table_extractor.py   # Single, multi, none, empty cells, numerics, multi-page, OCR
│   ├── test_table_validator.py   # Validation status, confidence, duplicates
│   └── test_export_manager.py    # CSV, Excel, workbook, ZIP exports
│
└── output/
    └── .gitkeep
```

### Data Flow

```text
Upload Single PDF
   │
   ▼
Validate PDF (header, corruption, encryption, page count)
   │
   ▼
Per-Page Inspection (text density, image coverage → digital vs. scanned)
   │
   ├── Digital Page ──► PyMuPDF + pdfplumber (+ Camelot fallback)
   │                         │
   └── Scanned Page ──► OpenCV Preprocessing + Tesseract OCR
                             │
                             ▼
              BBox Clustering & Best-Candidate Selection
                             │
                             ▼
              Caption Matching & Multi-Page Merging
                             │
                             ▼
              Duplicate Detection & Structural Validation
                             │
                             ▼
        Streamlit Display  +  CSV / Excel / Workbook / ZIP Exports
```

---

## Windows Installation Instructions

### Prerequisites

- **Windows 10 / 11**
- **Python 3.10 to 3.13** (check with `python --version`)

### Step 1: Extract or Open the Project Folder

Extract `ResearchTable_AI_v1.zip` (or navigate directly to the `researchtable-ai` folder) and open **PowerShell** or **Command Prompt** inside it:

```powershell
cd path\to\researchtable-ai
```

### Step 2: Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use Command Prompt: `.\.venv\Scripts\activate.bat`.)*

### Step 3: Install Python Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

---

## External System Dependencies (Tesseract OCR & Ghostscript)

Digital PDFs work immediately after `pip install -r requirements.txt`. For **scanned PDFs** and legacy Camelot backends, install the optional Windows tools below:

### 1. Tesseract OCR (Required for Scanned / Image-Based PDFs)

1. Download the official Windows installer from UB Mannheim:  
   https://github.com/UB-Mannheim/tesseract/wiki
2. Run the installer and keep the default path:  
   `C:\Program Files\Tesseract-OCR\tesseract.exe`
3. ResearchTable AI automatically detects Tesseract at standard Windows paths **and** on your system `PATH`.
4. Verify in PowerShell:
   ```powershell
   & "C:\Program Files\Tesseract-OCR\tesseract.exe" --version
   ```
   *(Optionally add `C:\Program Files\Tesseract-OCR` to your Windows `PATH` environment variable.)*

### 2. Ghostscript (Optional for Camelot)

Modern `camelot-py` (v1.0+) uses **`pypdfium2`** by default, so Ghostscript is no longer strictly required for most PDFs. If you need Ghostscript fallback compatibility:

1. Download Ghostscript (64-bit) from https://www.ghostscript.com/releases/gsdnld.html
2. Install to the default folder (`C:\Program Files\gs\...`) and restart your terminal.

---

## Running the Application

With your virtual environment activated inside `researchtable-ai`:

```powershell
streamlit run app.py
```

Your browser will automatically open at `http://localhost:8501`.

---

## How to Use

### 1. Upload a PDF
- Drag and drop **one research paper PDF** into the uploader box (or click **Browse files**).
- The app validates the file and displays its **filename**, **file size**, **page count**, and metadata (if available).
- Invalid, empty, corrupted, or password-protected PDFs show a clear error message.

### 2. Configure & Extract Tables
- Use the left sidebar to toggle:
  - Extraction strategy (`Auto Hybrid (Recommended)`, `PyMuPDF + pdfplumber`, or `Include Camelot Explicitly`)
  - Borderless / academic *booktabs* table detection
  - Multi-page continuation table merging
  - OCR for scanned pages
  - Optional page range (e.g., `1-5, 8`)
- Click **Process PDF & Extract Tables** and watch the progress bar.

### 3. Inspect & Verify Tables
- Review the top summary KPIs: Total Pages, Tables Detected, Pages with Tables, Successfully Extracted, and Requiring Review.
- Use **Previous / Next** or the dropdown selector to navigate between extracted tables.
- Expand **Validation Checks & Warnings** to see every deterministic check and any warnings.
- Expand **Verify Against Original PDF Page** to visually compare extracted data against the source page image.

### 4. Download Results
- Under each table: download that single table as **CSV** or **Excel (`.xlsx`)**.
- In the **Download Extracted Tables** section:
  - **Excel Workbook (`.xlsx`):** Summary worksheet + one formatted worksheet per extracted table.
  - **CSV Archive (`.zip`):** Every extracted table as a UTF-8-SIG CSV file + `00_extraction_summary.csv`.

---

## Running Automated Tests

The test suite covers all 10 required scenarios (valid PDF, invalid PDF, single table, multiple tables, no tables, empty cells, numerical/scientific values, scanned PDF OCR routing, CSV export, and Excel/ZIP export) plus multi-page merging and duplicate detection.

Run all tests with:

```powershell
pytest
```

To test interactively with the included sample paper:
1. Run `streamlit run app.py`
2. Upload `sample_pdfs/sample_civil_engineering_paper.pdf`
3. Verify that **Table 1** (bordered), **Table 2** (booktabs/borderless with empty cell, `-0.042%`, `1.45E-12`), and **Table 3** (merged across pages 3–4) are extracted cleanly with zero prose paragraphs!

---

## Known Limitations

- **Scanned PDF Accuracy:** OCR depends on scan resolution, skew, noise, and installed Tesseract language packs. Decimals, minus signs, superscripts, and Greek symbols can be misread—always verify OCR tables manually.
- **Complex Merged Headers:** Multi-level nested column headers spanning several columns may be flattened or leave placeholder labels (`Column_N`) for manual inspection.
- **Embedded Figure Tables:** Tables embedded as raster images inside otherwise text-rich digital pages are not automatically routed to full-page OCR in v1.
- **Single-Paper Processing:** Version 1 processes one PDF at a time by design.
- **Password-Protected PDFs:** Encrypted PDFs requiring a user password cannot be processed.

---

## Future Enhancements

The codebase (`src/models.py`, `src/pipeline.py`) is structured cleanly to support:

- Multiple PDF uploads and concurrent batch extraction.
- Cross-paper table comparison and alignment.
- Parameter search across collections of research papers.
- Discipline-specific extraction presets (Civil Engineering, Mechanical Engineering, Computer Science, Biomedical, etc.).
- Optional natural-language querying over extracted structured tables.
