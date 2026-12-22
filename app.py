"""ResearchTable AI – Intelligent Research Paper Table Extraction System.

Streamlit frontend application (v1.0 — single PDF processing).
Run with:
    streamlit run app.py
"""

from __future__ import annotations

import base64
from pathlib import Path

import streamlit as st

from src import __version__
from src.export_manager import (
    all_tables_to_csv_zip_bytes,
    all_tables_to_excel_bytes,
    build_export_filename,
    dataframe_preview_copy,
    table_to_csv_bytes,
    table_to_excel_bytes,
)
from src.models import ExtractionConfig, PaperExtractionResult
from src.pdf_processor import render_page_to_png_bytes, validate_pdf
from src.pipeline import extract_tables_from_pdf
from src.utils import (
    check_available_backends,
    format_file_size,
    parse_page_range,
    sanitize_filename,
)

# ---------------------------------------------------------------------------
# Page configuration & offline-safe academic theme CSS
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
LOGO_PATH = APP_DIR / "assets" / "logo.png"

st.set_page_config(
    page_title="ResearchTable AI",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Global high-contrast light academic canvas (overrides OS dark-mode mismatch) */
    :root {
        --rt-navy: #0F2942;
        --rt-blue: #1D4ED8;
        --rt-blue-dark: #1E40AF;
        --rt-blue-soft: #EFF6FF;
        --rt-text: #0F172A;
        --rt-text-muted: #334155;
        --rt-border: #CBD5E1;
        --rt-surface: #FFFFFF;
        --rt-surface-alt: #F1F5F9;
        color-scheme: light;
    }

    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }

    /* Clean light top toolbar */
    header[data-testid="stHeader"] {
        background-color: #FFFFFF !important;
        border-bottom: 1px solid #E2E8F0;
    }
    header[data-testid="stHeader"] button,
    header[data-testid="stHeader"] svg {
        color: #0F2942 !important;
        fill: #0F2942 !important;
    }

    /* Main container spacing */
    .block-container {
        padding-top: 2.2rem;
        padding-bottom: 3rem;
        max-width: 1220px;
    }

    /* Ensure all standard markdown/widget labels are crisp dark slate */
    .stApp h1, .stApp h2, .stApp h3, .stApp h4,
    .stApp p, .stApp li, .stApp label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] strong {
        color: #0F172A;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: #334155 !important;
    }

    /* Sidebar high-contrast styling */
    section[data-testid="stSidebar"] {
        background-color: #F1F5F9 !important;
        border-right: 1px solid #CBD5E1 !important;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #334155 !important;
    }
    section[data-testid="stSidebar"] input[type="text"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #94A3B8 !important;
        border-radius: 6px !important;
    }
    section[data-testid="stSidebar"] input::placeholder {
        color: #64748B !important;
    }

    /* File uploader dropzone & Browse button */
    [data-testid="stFileUploaderDropzone"] {
        background-color: #F8FAFC !important;
        border: 2px dashed #1D4ED8 !important;
        border-radius: 12px !important;
        padding: 1.4rem !important;
    }
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploaderDropzoneInstructions"] span,
    [data-testid="stFileUploaderDropzoneInstructions"] small {
        color: #0F2942 !important;
    }
    [data-testid="stFileUploaderDropzone"] svg {
        color: #1D4ED8 !important;
        fill: #1D4ED8 !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: #0F2942 !important;
        color: #FFFFFF !important;
        border: 1px solid #0F2942 !important;
        border-radius: 8px !important;
        font-weight: 600 !important;
    }
    [data-testid="stFileUploaderDropzone"] button span,
    [data-testid="stFileUploaderDropzone"] button p {
        color: #FFFFFF !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        background-color: #1D4ED8 !important;
        border-color: #1D4ED8 !important;
    }
    [data-testid="stFileUploaderFile"],
    [data-testid="stFileUploaderFileName"] {
        color: #0F172A !important;
    }

    /* Header banner */
    .rt-header {
        display: flex;
        align-items: center;
        gap: 1.15rem;
        padding: 1.35rem 1.6rem;
        background: linear-gradient(135deg, #0F2942 0%, #1E3A5F 100%);
        border: 1px solid #0F2942;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 8px rgba(15, 41, 66, 0.14);
    }
    .rt-logo {
        width: 62px;
        height: 62px;
        border-radius: 12px;
        flex-shrink: 0;
        background: #FFFFFF;
        padding: 4px;
    }
    .rt-title {
        font-size: 1.9rem;
        font-weight: 800;
        color: #FFFFFF !important;
        margin: 0;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .rt-subtitle {
        font-size: 1.05rem;
        font-weight: 600;
        color: #93C5FD !important;
        margin: 0.22rem 0 0.28rem 0;
    }
    .rt-desc {
        font-size: 0.9rem;
        color: #E2E8F0 !important;
        margin: 0;
        line-height: 1.45;
    }

    /* Section labels */
    .rt-section-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0F2942 !important;
        border-bottom: 2px solid #1D4ED8;
        padding-bottom: 0.4rem;
        margin: 1.5rem 0 0.95rem 0;
    }

    /* KPI cards */
    .rt-kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(165px, 1fr));
        gap: 0.9rem;
        margin-bottom: 1rem;
    }
    .rt-kpi-card {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-top: 4px solid #1D4ED8;
        border-radius: 10px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 1px 3px rgba(15, 41, 66, 0.06);
    }
    .rt-kpi-card.navy { border-top-color: #0F2942; }
    .rt-kpi-card.green { border-top-color: #15803D; }
    .rt-kpi-card.amber { border-top-color: #D97706; }
    .rt-kpi-label {
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #334155 !important;
        margin-bottom: 0.25rem;
    }
    .rt-kpi-value {
        font-size: 1.7rem;
        font-weight: 800;
        color: #0F2942 !important;
        line-height: 1.2;
    }
    .rt-kpi-sub {
        font-size: 0.8rem;
        color: #475569 !important;
        margin-top: 0.22rem;
    }

    /* File info card */
    .rt-file-card {
        background: #EFF6FF;
        border: 1px solid #93C5FD;
        border-left: 5px solid #1D4ED8;
        border-radius: 10px;
        padding: 0.9rem 1.15rem;
        margin: 0.65rem 0 0.9rem 0;
        color: #0F172A !important;
    }
    .rt-file-card strong {
        color: #0F2942 !important;
    }

    /* Table metadata card */
    .rt-table-header-card {
        background: #F8FAFC;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1D4ED8;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
    }
    .rt-table-caption {
        font-size: 1.06rem;
        font-weight: 700;
        color: #0F2942 !important;
        margin: 0 0 0.55rem 0;
    }
    .rt-badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
    }
    .rt-badge {
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-weight: 700;
        border: 1px solid transparent;
    }
    .badge-navy { background: #0F2942; color: #FFFFFF !important; border-color: #0F2942; }
    .badge-blue { background: #DBEAFE; color: #1E3A8A !important; border-color: #93C5FD; }
    .badge-green { background: #DCFCE7; color: #14532D !important; border-color: #86EFAC; }
    .badge-amber { background: #FEF3C7; color: #78350F !important; border-color: #FCD34D; }
    .badge-red { background: #FEE2E2; color: #7F1D1D !important; border-color: #FCA5A5; }
    .badge-slate { background: #E2E8F0; color: #0F172A !important; border-color: #94A3B8; }

    /* Column heading chips */
    .rt-chip {
        display: inline-block;
        background: #EFF6FF;
        color: #0F2942 !important;
        border: 1px solid #93C5FD;
        border-radius: 6px;
        padding: 0.18rem 0.55rem;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 0.14rem 0.22rem 0.14rem 0;
        font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }

    /* Buttons (supports both Streamlit legacy & stBaseButton classes) */
    div.stButton > button[kind="primary"],
    div.stDownloadButton > button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background-color: #1D4ED8 !important;
        border: 1px solid #1E40AF !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        border-radius: 8px !important;
    }
    div.stButton > button[kind="primary"] *,
    div.stDownloadButton > button[kind="primary"] *,
    button[data-testid="stBaseButton-primary"] * {
        color: #FFFFFF !important;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stDownloadButton > button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        background-color: #0F2942 !important;
        border-color: #0F2942 !important;
    }

    div.stButton > button[kind="secondary"],
    div.stDownloadButton > button[kind="secondary"],
    button[data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        border: 1.5px solid #0F2942 !important;
        color: #0F2942 !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
    }
    div.stButton > button[kind="secondary"] *,
    div.stDownloadButton > button[kind="secondary"] *,
    button[data-testid="stBaseButton-secondary"] * {
        color: #0F2942 !important;
    }
    div.stButton > button[kind="secondary"]:hover,
    div.stDownloadButton > button[kind="secondary"]:hover,
    button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #EFF6FF !important;
        border-color: #1D4ED8 !important;
    }
    div.stButton > button:disabled,
    button[data-testid="stBaseButton-secondary"]:disabled {
        background-color: #E2E8F0 !important;
        border-color: #CBD5E1 !important;
        color: #64748B !important;
    }
    div.stButton > button:disabled *,
    button[data-testid="stBaseButton-secondary"]:disabled * {
        color: #64748B !important;
    }

    /* Selectbox, Inputs & Expanders */
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1.5px solid #94A3B8 !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] * {
        color: #0F172A !important;
    }
    [data-testid="stExpander"] details {
        background-color: #FFFFFF !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 10px !important;
    }
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary svg {
        color: #0F2942 !important;
        fill: #0F2942 !important;
        font-weight: 600 !important;
    }

    /* Alert boxes (info / success / warning / error) */
    [data-testid="stAlert"] {
        border-radius: 10px !important;
        border-width: 1px !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] strong,
    [data-testid="stAlert"] li {
        color: #0F172A !important;
    }

    /* Footer */
    .rt-footer {
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #CBD5E1;
        font-size: 0.82rem;
        color: #475569 !important;
        text-align: center;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _logo_data_uri() -> str:
    if LOGO_PATH.exists():
        encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
        return f"data:image/png;base64,{encoded}"
    return ""


def _status_badge_class(status: str) -> str:
    return {
        "Valid": "badge-green",
        "Valid with Warnings": "badge-amber",
        "Needs Review": "badge-amber",
        "Failed": "badge-red",
    }.get(status, "badge-slate")


def _init_session_state() -> None:
    st.session_state.setdefault("uploaded_pdf_bytes", None)
    st.session_state.setdefault("uploaded_filename", None)
    st.session_state.setdefault("uploaded_file_sig", None)
    st.session_state.setdefault("validation_result", None)
    st.session_state.setdefault("extraction_result", None)
    st.session_state.setdefault("selected_table_idx", 0)


def _render_header() -> None:
    logo_uri = _logo_data_uri()
    logo_html = f'<img src="{logo_uri}" class="rt-logo" alt="ResearchTable AI logo"/>' if logo_uri else ""
    st.markdown(
        f"""
        <div class="rt-header">
            {logo_html}
            <div>
                <h1 class="rt-title">ResearchTable AI</h1>
                <div class="rt-subtitle">Extract research paper tables intelligently.</div>
                <p class="rt-desc">
                    Upload a single academic PDF to detect, extract, validate, and export only table data
                    using a local hybrid engine (PyMuPDF, pdfplumber, Camelot, and Tesseract OCR).
                    No API key or internet connection required.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_sidebar() -> tuple[ExtractionConfig, str]:
    with st.sidebar:
        st.markdown("### Extraction Settings")
        mode = st.radio(
            "Extraction Strategy",
            options=[
                "Auto Hybrid (Recommended)",
                "PyMuPDF + pdfplumber",
                "Include Camelot Explicitly",
            ],
            index=0,
            help=(
                "Auto Hybrid runs PyMuPDF & pdfplumber first and invokes Camelot "
                "as a fallback when tables are missed or appear borderless."
            ),
        )

        detect_borderless = st.checkbox(
            "Detect borderless / booktabs tables",
            value=True,
            help="Enables horizontal-rule & text-aligned table detection for LaTeX/IEEE/ASCE papers.",
        )
        strict_table_only = st.checkbox(
            "Strict table-only filtering",
            value=True,
            help="Rejects prose paragraphs, author emails, references, and non-table charts/diagrams.",
        )
        detect_table_images = st.checkbox(
            "Detect embedded table images (OpenCV + OCR)",
            value=True,
            help="Uses OpenCV grid detection to spot rasterized table images inside digital PDFs.",
        )
        extract_figures = st.checkbox(
            "Show paper figures separately (Fig. 1, Fig. 2, ...)",
            value=True,
            help="Crops architecture diagrams & charts into a separate section—never mixed into table CSV/Excel exports.",
        )
        merge_multipage = st.checkbox(
            "Merge multi-page continuation tables",
            value=True,
            help="Combines consecutive-page tables that share identical headers or '(continued)' captions.",
        )
        use_ocr = st.checkbox(
            "Enable OCR for scanned pages",
            value=True,
            help="Uses local Tesseract OCR when a page contains mostly images and little selectable text.",
        )
        page_range_input = st.text_input(
            "Page range (optional)",
            value="",
            placeholder="All pages (e.g. 1-5, 8)",
            help="Leave blank to scan the entire PDF, or specify pages like '2-6, 9'.",
        )

        st.markdown("---")
        st.markdown("### Installed Engines")
        backends = check_available_backends()
        for name, ok in backends.items():
            icon = "●" if ok else "○"
            color = "#15803D" if ok else "#B45309"
            status_txt = "Ready" if ok else "Not installed"
            st.markdown(
                f"<div style='font-size:0.86rem; margin-bottom:0.25rem; color:#0F172A;'>"
                f"<span style='color:{color}; font-weight:700;'>{icon}</span> "
                f"<strong style='color:#0F2942;'>{name}</strong>: "
                f"<span style='color:{color}; font-weight:600;'>{status_txt}</span></div>",
                unsafe_allow_html=True,
            )

        if not backends.get("Tesseract Binary", False):
            st.info(
                "Tesseract OCR is not detected. Digital PDFs extract normally; "
                "install Tesseract OCR to process scanned pages."
            )

        st.markdown("---")
        st.caption(f"ResearchTable AI v{__version__} • Single-Paper Mode (Local & Offline)")

    use_camelot = mode in ("Auto Hybrid (Recommended)", "Include Camelot Explicitly")
    config = ExtractionConfig(
        use_pymupdf=True,
        use_pdfplumber=True,
        use_camelot=use_camelot,
        use_ocr=use_ocr,
        merge_multipage_tables=merge_multipage,
        detect_borderless=detect_borderless,
        detect_table_images=detect_table_images,
        extract_figures_separately=extract_figures,
        strict_table_only=strict_table_only,
        preserve_empty_cells=True,
    )
    return config, page_range_input


def _render_kpis(result: PaperExtractionResult) -> None:
    pages_str = (
        ", ".join(str(p) for p in result.pages_with_tables[:10])
        + ("…" if len(result.pages_with_tables) > 10 else "")
        if result.pages_with_tables
        else "None"
    )
    st.markdown(
        f"""
        <div class="rt-kpi-grid">
            <div class="rt-kpi-card navy">
                <div class="rt-kpi-label">Total Pages</div>
                <div class="rt-kpi-value">{result.total_pages}</div>
                <div class="rt-kpi-sub">Processed: {len(result.processed_pages)}</div>
            </div>
            <div class="rt-kpi-card">
                <div class="rt-kpi-label">Tables Detected</div>
                <div class="rt-kpi-value">{result.total_tables_detected}</div>
                <div class="rt-kpi-sub">Duplicates removed: {result.duplicates_removed}</div>
            </div>
            <div class="rt-kpi-card">
                <div class="rt-kpi-label">Pages with Tables</div>
                <div class="rt-kpi-value">{len(result.pages_with_tables)}</div>
                <div class="rt-kpi-sub">{pages_str}</div>
            </div>
            <div class="rt-kpi-card green">
                <div class="rt-kpi-label">Successfully Extracted</div>
                <div class="rt-kpi-value">{result.successful_tables_count}</div>
                <div class="rt-kpi-sub">Valid / Minor warnings</div>
            </div>
            <div class="rt-kpi-card amber">
                <div class="rt-kpi-label">Requiring Review</div>
                <div class="rt-kpi-value">{result.review_required_count}</div>
                <div class="rt-kpi-sub">OCR / Structural flags</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_downloads_section(result: PaperExtractionResult) -> None:
    st.markdown('<div class="rt-section-title">Download Extracted Tables</div>', unsafe_allow_html=True)
    if not result.tables:
        st.info("No tables are available to download for this document.")
        return

    col1, col2 = st.columns(2)
    with col1:
        excel_bytes = all_tables_to_excel_bytes(result, include_summary_sheet=True)
        excel_name = build_export_filename(result.source_filename, "all_tables", "xlsx")
        st.download_button(
            label="Download All Tables (Excel Workbook .xlsx)",
            data=excel_bytes,
            file_name=excel_name,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            use_container_width=True,
            type="primary",
            help="Each extracted table is placed on its own formatted worksheet, plus a Summary sheet.",
        )

    with col2:
        zip_bytes = all_tables_to_csv_zip_bytes(result, include_summary_csv=True)
        zip_name = build_export_filename(result.source_filename, "all_tables_csv", "zip")
        st.download_button(
            label="Download All Tables (CSV Archive .zip)",
            data=zip_bytes,
            file_name=zip_name,
            mime="application/zip",
            use_container_width=True,
            help="UTF-8 with BOM CSV files preserve mathematical symbols and open cleanly in Excel.",
        )


def _render_table_viewer(result: PaperExtractionResult, pdf_bytes: bytes) -> None:
    st.markdown('<div class="rt-section-title">Extracted Tables</div>', unsafe_allow_html=True)

    tables = result.tables
    if not tables:
        st.warning(
            "No reliable tables were detected in this PDF. "
            "If this paper contains scanned images of tables, make sure Tesseract OCR is installed "
            "and enabled in the sidebar. Check the Processing Notes below for details."
        )
        return

    # Quick overview table expander
    with st.expander(f"Overview of all {len(tables)} extracted table(s)", expanded=False):
        import pandas as pd

        overview_df = pd.DataFrame([t.to_summary_dict() for t in tables])
        st.dataframe(overview_df, use_container_width=True, hide_index=True)

    # Clamp selected index safely
    max_idx = len(tables) - 1
    current_idx = min(max(0, st.session_state["selected_table_idx"]), max_idx)
    st.session_state["selected_table_idx"] = current_idx

    # Navigation controls
    nav_prev, nav_sel, nav_next = st.columns([1, 5, 1])
    with nav_prev:
        if st.button("← Previous", disabled=(current_idx <= 0), use_container_width=True):
            st.session_state["selected_table_idx"] = current_idx - 1
            st.rerun()

    labels = [
        f"{i + 1}/{len(tables)} — {t.table_id} ({t.page_label}) • {t.row_count}×{t.col_count} • {t.validation_status}"
        for i, t in enumerate(tables)
    ]
    with nav_sel:
        selected_label = st.selectbox(
            "Navigate extracted tables",
            options=labels,
            index=current_idx,
            label_visibility="collapsed",
        )
        chosen_idx = labels.index(selected_label)
        if chosen_idx != current_idx:
            st.session_state["selected_table_idx"] = chosen_idx
            st.rerun()

    with nav_next:
        if st.button("Next →", disabled=(current_idx >= max_idx), use_container_width=True):
            st.session_state["selected_table_idx"] = current_idx + 1
            st.rerun()

    table = tables[st.session_state["selected_table_idx"]]

    # Table metadata header card
    val_cls = _status_badge_class(table.validation_status)
    ocr_badge = '<span class="rt-badge badge-amber">OCR Used — Manual Verification Recommended</span>' if table.ocr_used else ""
    mp_badge = '<span class="rt-badge badge-navy">Multi-Page Merged</span>' if table.is_multipage else ""
    empty_badge = (
        f'<span class="rt-badge badge-slate">Empty Cells Preserved: {table.empty_cell_count}</span>'
        if table.empty_cell_count > 0
        else ""
    )

    caption_html = (
        table.caption
        if table.caption
        else f"{table.table_id} <span style='color:#64748B; font-weight:400;'>(No caption text detected in PDF)</span>"
    )
    st.markdown(
        f"""
        <div class="rt-table-header-card">
            <div class="rt-table-caption">{caption_html}</div>
            <div class="rt-badge-row">
                <span class="rt-badge badge-navy">ID: {table.table_id}</span>
                <span class="rt-badge badge-blue">{table.page_label}</span>
                <span class="rt-badge badge-slate">{table.row_count} data row(s) × {table.col_count} column(s)</span>
                <span class="rt-badge badge-slate">Method: {table.extraction_method}</span>
                <span class="rt-badge {val_cls}">Validation: {table.validation_status}</span>
                <span class="rt-badge badge-blue" title="Heuristic structural score — not a factual accuracy guarantee">
                    Est. Confidence (Heuristic): {table.estimated_confidence * 100:.0f}%
                </span>
                {empty_badge}
                {mp_badge}
                {ocr_badge}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(
        "**Note:** *Validation Status* reflects deterministic structural checks "
        "(row/column consistency, headers, empty cells, OCR usage). "
        "*Estimated Confidence* is a heuristic score intended to guide manual review."
    )

    if table.ocr_used:
        st.warning(
            "This table was extracted via **Tesseract OCR** from a scanned/image-based page. "
            "Please verify decimal points, negative signs, units, and scientific symbols against the original page preview below."
        )

    # Column headings display (for structured tables)
    if not table.dataframe.empty:
        chips_html = "".join(f'<span class="rt-chip">{col}</span>' for col in table.dataframe.columns)
        st.markdown(
            f"<div style='margin:0.35rem 0 0.7rem 0;'><strong style='font-size:0.86rem; color:#0F2942;'>Column Headings:</strong><br/>{chips_html}</div>",
            unsafe_allow_html=True,
        )

        # Full extracted table (all cells stored & displayed as exact strings)
        st.dataframe(
            dataframe_preview_copy(table.dataframe),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.warning(
            "This region was detected as an **embedded image in table-grid format**, "
            "but Tesseract OCR is not installed locally to convert the image cells into CSV/Excel text. "
            "You can view and download the cropped table image below."
        )
        if table.image_png_bytes:
            st.image(table.image_png_bytes, caption=f"{table.table_id} ({table.page_label}) — Cropped Image")

    # Individual download buttons (CSV, Excel, and cropped PNG image)
    dl_col1, dl_col2, dl_col3 = st.columns([2, 2, 2])
    safe_tid = sanitize_filename(table.table_id)
    with dl_col1:
        if not table.dataframe.empty:
            st.download_button(
                label=f"Download {table.table_id} (CSV)",
                data=table_to_csv_bytes(table),
                file_name=f"{safe_tid}_p{table.primary_page}.csv",
                mime="text/csv",
                use_container_width=True,
                key=f"dl_csv_{current_idx}_{safe_tid}",
            )
    with dl_col2:
        if not table.dataframe.empty:
            st.download_button(
                label=f"Download {table.table_id} (Excel)",
                data=table_to_excel_bytes(table),
                file_name=f"{safe_tid}_p{table.primary_page}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                key=f"dl_xlsx_{current_idx}_{safe_tid}",
            )
    with dl_col3:
        if table.image_png_bytes:
            st.download_button(
                label=f"Download {table.table_id} (PNG)",
                data=table.image_png_bytes,
                file_name=f"{safe_tid}_p{table.primary_page}.png",
                mime="image/png",
                use_container_width=True,
                key=f"dl_png_{current_idx}_{safe_tid}",
            )

    # Cropped table image preview
    if table.image_png_bytes and not table.dataframe.empty:
        with st.expander(f"Cropped Table Image Snapshot ({table.table_id})", expanded=False):
            st.image(table.image_png_bytes, caption=f"Cropped source table — {table.table_id} ({table.page_label})")

    # Validation checks breakdown
    with st.expander("Validation Checks & Warnings", expanded=bool(table.warnings or table.errors)):
        for chk in table.validation_checks:
            icon = "✅" if chk.passed else ("❌" if chk.severity == "error" else "⚠️")
            st.markdown(f"{icon} **{chk.name}:** {chk.message}")
        if table.errors:
            for err in table.errors:
                st.error(err)

    # Original source page visual preview for researcher verification
    with st.expander(f"Verify Against Original PDF Page ({table.page_label})", expanded=False):
        page_to_show = table.page_numbers[0]
        if len(table.page_numbers) > 1:
            page_to_show = st.radio(
                "Select source page to preview",
                options=table.page_numbers,
                horizontal=True,
                format_func=lambda p: f"Page {p}",
                key=f"preview_page_sel_{current_idx}",
            )
        try:
            png_bytes = render_page_to_png_bytes(pdf_bytes, page_to_show, dpi=140)
            st.image(
                png_bytes,
                caption=f"Original PDF — Page {page_to_show}",
                use_container_width=True,
            )
        except Exception as exc:
            st.error(f"Could not render page preview: {exc}")


# ---------------------------------------------------------------------------
# Main app flow
# ---------------------------------------------------------------------------
def main() -> None:
    _init_session_state()
    _render_header()
    config, page_range_input = _render_sidebar()

    st.markdown('<div class="rt-section-title">1. Upload Research Paper (PDF)</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader(
        "Drag and drop a single research paper PDF here, or click Browse files",
        type=["pdf"],
        accept_multiple_files=False,
        help="Version 1 processes one research paper PDF at a time (up to 100 MB). Your original file is never modified.",
    )

    if uploaded_file is None:
        st.info(
            "Upload one academic PDF above to get started. "
            "After validation, click **Process PDF** to detect and extract tables."
        )
        _render_footer()
        return

    # Read and validate only when a new file is uploaded
    file_sig = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state["uploaded_file_sig"] != file_sig:
        raw_bytes = uploaded_file.getvalue()
        validation = validate_pdf(raw_bytes, filename=uploaded_file.name)
        st.session_state["uploaded_pdf_bytes"] = raw_bytes
        st.session_state["uploaded_filename"] = uploaded_file.name
        st.session_state["uploaded_file_sig"] = file_sig
        st.session_state["validation_result"] = validation
        st.session_state["extraction_result"] = None
        st.session_state["selected_table_idx"] = 0

    validation = st.session_state["validation_result"]
    pdf_bytes = st.session_state["uploaded_pdf_bytes"]

    if not validation.is_valid:
        st.error(f"**Invalid PDF:** {validation.error_message}")
        _render_footer()
        return

    # Uploaded file details card
    doc_title = validation.metadata.get("title", "")
    title_line = f"<br/><strong>Document Title:</strong> {doc_title}" if doc_title else ""
    st.markdown(
        f"""
        <div class="rt-file-card">
            <span class="rt-badge badge-green">Valid PDF</span> &nbsp;
            <strong>Filename:</strong> {validation.filename} &nbsp;|&nbsp;
            <strong>Size:</strong> {format_file_size(validation.file_size_bytes)} &nbsp;|&nbsp;
            <strong>Pages:</strong> {validation.page_count}
            {title_line}
        </div>
        """,
        unsafe_allow_html=True,
    )

    for w in validation.warnings:
        st.warning(w)

    # Validate optional page range
    page_range_error = None
    if page_range_input.strip():
        try:
            config.page_numbers = parse_page_range(page_range_input, validation.page_count)
        except ValueError as exc:
            page_range_error = str(exc)
            st.error(f"**Page range error:** {page_range_error}")

    btn_col, info_col = st.columns([1.4, 3.6])
    with btn_col:
        process_clicked = st.button(
            "Process PDF & Extract Tables",
            type="primary",
            disabled=(page_range_error is not None),
            use_container_width=True,
        )
    with info_col:
        st.caption(
            f"Target pages: "
            f"{len(config.page_numbers) if config.page_numbers else validation.page_count} "
            f"of {validation.page_count} • Original PDF is read-only and never overwritten."
        )

    if process_clicked:
        progress_bar = st.progress(0.0, text="Initializing extraction engine...")
        status_placeholder = st.empty()

        def _on_progress(fraction: float, message: str) -> None:
            progress_bar.progress(fraction, text=message)

        try:
            result = extract_tables_from_pdf(
                source=pdf_bytes,
                filename=validation.filename,
                config=config,
                progress_callback=_on_progress,
            )
            st.session_state["extraction_result"] = result
            st.session_state["selected_table_idx"] = 0
            status_placeholder.success(
                f"Done in **{result.extraction_time_seconds:.2f}s** — "
                f"detected **{result.total_tables_detected}** table(s) across "
                f"**{len(result.pages_with_tables)}** page(s)."
            )
        except Exception as exc:
            progress_bar.empty()
            st.error(f"Extraction failed: {exc}")
            _render_footer()
            return

    result: PaperExtractionResult | None = st.session_state.get("extraction_result")
    if result is not None:
        st.markdown('<div class="rt-section-title">2. Extraction Results Summary</div>', unsafe_allow_html=True)
        _render_kpis(result)

        if result.pages_requiring_ocr:
            ocr_pages = ", ".join(str(p) for p in result.pages_requiring_ocr)
            st.info(
                f"**Scanned / image-based page(s) detected:** Page(s) {ocr_pages}. "
                "OCR results (when Tesseract is installed) should always be verified manually."
            )

        if result.warnings or result.errors:
            with st.expander(
                f"Processing Notes & Diagnostics ({len(result.warnings)} warning(s), {len(result.errors)} error(s))",
                expanded=bool(result.errors),
            ):
                for err in result.errors:
                    st.error(err)
                for warn in result.warnings:
                    st.warning(warn)

        _render_table_viewer(result, pdf_bytes)
        _render_downloads_section(result)
        _render_figures_section(result)

    _render_footer()


def _render_figures_section(result: PaperExtractionResult) -> None:
    if not result.figures:
        return
    st.markdown(
        '<div class="rt-section-title">Detected Figures & Charts (Separate from Tables)</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Figures, architecture diagrams, and charts (`Fig. 1`, `Fig. 2`, ...) are kept **separate** "
        "from CSV/Excel table exports so your extracted tables stay strictly tabular."
    )
    for idx, fig in enumerate(result.figures):
        with st.expander(f"{fig.figure_id} — Page {fig.page_number} — {fig.caption}", expanded=False):
            if fig.image_png_bytes:
                st.image(fig.image_png_bytes, caption=fig.caption)
                st.download_button(
                    label=f"Download {fig.figure_id} (PNG)",
                    data=fig.image_png_bytes,
                    file_name=f"{sanitize_filename(fig.figure_id)}_p{fig.page_number}.png",
                    mime="image/png",
                    key=f"dl_fig_{idx}_{sanitize_filename(fig.figure_id)}",
                )
            else:
                st.info("Could not render image crop for this figure.")


def _render_footer() -> None:
    st.markdown(
        '<div class="rt-footer">'
        'ResearchTable AI v1.0 • Local, offline academic table extraction • '
        'Prioritizes accuracy and transparent validation over guessing missing data.'
        '</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
