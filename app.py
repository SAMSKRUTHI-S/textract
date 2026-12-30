"""ResearchTable AI – Version 2.0
Multi-Paper Research Extraction, Intelligent Summarization & Keyword-Based Search.

Clean 3-section navigation:
  1. Dashboard (Landing Page)
  2. Current Session (Choose Workflow -> Upload & Process -> Search / Tables / Summaries)
  3. Paper Collection (Saved History)
"""

from __future__ import annotations

import base64
import html
import re
from pathlib import Path

import pandas as pd
import streamlit as st

from src.comparative_summarizer import generate_combined_summary
from src.export_manager import (
    build_export_filename,
    dataframe_preview_copy,
    multi_paper_tables_to_csv_zip_bytes,
    multi_paper_tables_to_excel_bytes,
    table_to_csv_bytes,
    table_to_excel_bytes,
)
from src.models import ExtractionConfig
from src.paper_manager import PaperManager
from src.section_detector import PREDEFINED_SECTIONS
from src.summarizer import summary_to_pdf_bytes, summary_to_txt_bytes
from src.utils import check_available_backends, format_file_size

APP_DIR = Path(__file__).resolve().parent
LOGO_PATH = APP_DIR / "assets" / "logo.png"

st.set_page_config(
    page_title="ResearchTable AI v2",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    :root {
        --rt-deep: #1E1036;
        --rt-violet: #7C3AED;
        --rt-neon: #A855F7;
        --rt-lavender: #C084FC;
        --rt-bg: #FAF7FF;
        --rt-border: #E9D5FF;
        color-scheme: light;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp {
        font-family: "Plus Jakarta Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    /* Keep Streamlit's Material Symbols icon font intact (prevents 'upload' / arrow ligatures showing as text) */
    [data-testid="stIconMaterial"], .material-symbols-rounded, [class*="material-icons"] {
        font-family: "Material Symbols Rounded", "Material Icons" !important;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background-color: #FAF7FF !important;
        color: #1E1036 !important;
    }
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1E1036 0%, #2D1654 100%) !important;
        border-right: 1px solid #4C1D95 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #F3E8FF !important;
    }
    section[data-testid="stSidebar"] .stRadio label {
        padding: 0.55rem 0.8rem;
        border-radius: 12px;
        font-weight: 500;
        transition: all 0.18s ease;
    }
    section[data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(192, 132, 252, 0.18);
    }
    section[data-testid="stSidebar"] .stButton > button {
        background: linear-gradient(135deg, rgba(168, 85, 247, 0.35) 0%, rgba(192, 132, 252, 0.25) 100%) !important;
        border: 1px solid rgba(192, 132, 252, 0.55) !important;
        color: #FFFFFF !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        background: linear-gradient(135deg, #7C3AED 0%, #A855F7 100%) !important;
        box-shadow: 0 0 18px rgba(192, 132, 252, 0.45) !important;
    }
    .rt-hero {
        background: linear-gradient(125deg, #2E1065 0%, #7C3AED 55%, #C084FC 100%);
        color: #FFFFFF;
        padding: 2.8rem 2.6rem;
        border-radius: 22px;
        margin-bottom: 1.8rem;
        box-shadow: 0 14px 36px rgba(124, 58, 237, 0.32);
    }
    .rt-hero h1 { color: #FFFFFF !important; margin: 0 0 0.6rem 0; font-size: 2.35rem; font-weight: 800; letter-spacing: -0.025em; }
    .rt-hero p { color: #F3E8FF !important; margin: 0; font-size: 1.06rem; max-width: 720px; line-height: 1.65; }
    .rt-card {
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
        border-top: 4px solid #A855F7;
        border-radius: 18px;
        padding: 1.45rem 1.6rem;
        margin-bottom: 0.9rem;
        box-shadow: 0 6px 20px rgba(124, 58, 237, 0.08);
        min-height: 155px;
    }
    .rt-card h3 { color: #2E1065 !important; margin: 0 0 0.45rem 0; font-size: 1.15rem; font-weight: 700; }
    .rt-card p { color: #4C1D95 !important; margin: 0; font-size: 0.94rem; line-height: 1.55; opacity: 0.85; }
    .rt-feature {
        background: #FFFFFF;
        border: 1px solid #E9D5FF;
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 4px 14px rgba(124, 58, 237, 0.06);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .rt-feature:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(168, 85, 247, 0.16);
    }
    .rt-feature h4 { color: #2E1065 !important; margin: 0 0 0.35rem 0; font-size: 1rem; font-weight: 700; }
    .rt-feature p { color: #5B21B6 !important; margin: 0; font-size: 0.88rem; line-height: 1.5; opacity: 0.82; }
    .rt-badge {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: #F3E8FF;
        color: #6B21A8;
        border: 1px solid #D8B4FE;
        margin-right: 0.35rem;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #7C3AED 0%, #A855F7 55%, #C084FC 100%) !important;
        border: none !important;
        color: #FFFFFF !important;
        border-radius: 12px !important;
        font-weight: 600 !important;
        box-shadow: 0 6px 18px rgba(168, 85, 247, 0.35) !important;
    }
    .stButton > button[kind="primary"]:hover {
        box-shadow: 0 8px 24px rgba(168, 85, 247, 0.5) !important;
    }
    [data-testid="stExpander"] {
        background: #FFFFFF !important;
        border: 1px solid #E9D5FF !important;
        border-radius: 14px !important;
        margin-bottom: 0.6rem !important;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ONLY 3 sidebar sections as requested
NAV_PAGES = [
    "Dashboard",
    "Current Session",
    "Paper Collection",
]

if "pm" not in st.session_state:
    st.session_state.pm = PaperManager()
if "nav_page" not in st.session_state:
    st.session_state.nav_page = "Dashboard"
if "session_workflow" not in st.session_state:
    st.session_state.session_workflow = None  # "search" or "upload"
if "queued_uploads" not in st.session_state:
    st.session_state.queued_uploads = []
if "uploader_nonce" not in st.session_state:
    st.session_state.uploader_nonce = 0
if "active_batch_ids" not in st.session_state:
    st.session_state.active_batch_ids = []
if "last_batch_outcomes" not in st.session_state:
    st.session_state.last_batch_outcomes = []
if "selected_summary_paper_id" not in st.session_state:
    st.session_state.selected_summary_paper_id = None

pm: PaperManager = st.session_state.pm


def _goto(page: str) -> None:
    st.session_state.nav_page = page
    st.rerun()


def _start_new_extraction() -> None:
    """Clear active workspace without deleting saved papers from Paper Collection."""
    st.session_state.active_batch_ids = []
    st.session_state.queued_uploads = []
    st.session_state.last_batch_outcomes = []
    st.session_state.uploader_nonce += 1
    st.session_state.selected_summary_paper_id = None


def _get_active_papers() -> list[dict]:
    active = set(st.session_state.active_batch_ids)
    if not active:
        return []
    return [
        p for p in pm.list_papers()
        if p.get("processing_status") == "completed" and p["paper_id"] in active
    ]


def _highlight_keyword(text: str, keyword: str) -> str:
    """Safely HTML-escape text and highlight case-insensitive keyword matches."""
    escaped = html.escape(text or "")
    q = (keyword or "").strip()
    if not q:
        return escaped
    tokens = sorted(
        {t for t in re.findall(r"[A-Za-z0-9]+", q) if len(t) >= 2} | {q},
        key=len,
        reverse=True,
    )
    pattern = re.compile("(" + "|".join(re.escape(html.escape(t)) for t in tokens) + ")", re.I)
    return pattern.sub(
        r'<mark style="background:#FDE047;color:#1E1036;padding:0.08rem 0.3rem;border-radius:5px;font-weight:700;border:1px solid #EAB308;">\1</mark>',
        escaped,
    )


def _render_sidebar() -> str:
    with st.sidebar:
        if LOGO_PATH.exists():
            encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
            st.markdown(
                f'<div style="text-align:center;margin-bottom:0.75rem;">'
                f'<img src="data:image/png;base64,{encoded}" style="max-width:56px;border-radius:10px;">'
                f'<div style="font-weight:800;color:#FFFFFF;font-size:1.15rem;margin-top:0.35rem;">ResearchTable AI</div>'
                f'<div style="font-size:0.76rem;color:#94A3B8;">Version 2.0 • Multi-Paper Suite</div>'
                f"</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown("### ResearchTable AI v2.0")

        st.divider()
        idx = NAV_PAGES.index(st.session_state.nav_page) if st.session_state.nav_page in NAV_PAGES else 0
        choice = st.radio("Navigation", NAV_PAGES, index=idx, label_visibility="collapsed")
        if choice != st.session_state.nav_page:
            st.session_state.nav_page = choice

        st.divider()
        stats = pm.get_stats()
        st.caption(
            f"Active Session: **{len(st.session_state.active_batch_ids)}** paper(s)\n\n"
            f"Saved History: **{stats['processed_papers']}** papers"
        )
        if st.button("🔄 New Extraction", use_container_width=True, key="sb_new_ext"):
            _start_new_extraction()
            st.session_state.session_workflow = None
            _goto("Current Session")

    return st.session_state.nav_page


def _render_dashboard() -> None:
    st.markdown(
        """
        <div class="rt-hero">
            <h1>ResearchTable AI</h1>
            <p>
                Transform multiple research papers into structured tables, concise individual &amp; combined summaries,
                and instant keyword-highlighted insights — all running locally with zero paid APIs.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, _ = st.columns([1.8, 1.8, 2.4])
    with cta1:
        if st.button("🚀 Start Current Session", type="primary", use_container_width=True):
            _goto("Current Session")
    with cta2:
        if st.button("📚 Open Paper Collection", use_container_width=True):
            _goto("Paper Collection")

    st.markdown("### Key Capabilities")
    f1, f2, f3, f4 = st.columns(4)
    for col, title, desc in [
        (f1, "🔍 Smart Keyword Search", "Search predefined sections or custom terms with highlighted matches and page numbers."),
        (f2, "📊 Table Extraction", "Hybrid PyMuPDF + pdfplumber (+ optional Camelot/OCR) with CSV, Excel, and ZIP exports."),
        (f3, "📝 Individual Summaries", "10-category offline TF-IDF + TextRank summaries with TXT and PDF downloads."),
        (f4, "🔗 Combined Comparison", "Cross-paper synthesis comparing objectives, methods, results, similarities, and gaps."),
    ]:
        with col:
            st.markdown(
                f'<div class="rt-feature"><h4>{title}</h4><p>{desc}</p></div>',
                unsafe_allow_html=True,
            )


def _render_upload_block(workflow_key: str) -> None:
    """Reusable multi-PDF upload & fast processing block."""
    st.markdown("#### Upload Research Papers")
    uploaded = st.file_uploader(
        "Select one or more research paper PDFs",
        type=["pdf"],
        accept_multiple_files=True,
        key=f"multi_pdf_uploader_{workflow_key}_{st.session_state.uploader_nonce}",
    )

    if uploaded:
        existing_names = {(n, len(b)) for n, b in st.session_state.queued_uploads}
        for f in uploaded:
            data = f.getvalue()
            if (f.name, len(data)) not in existing_names:
                st.session_state.queued_uploads.append((f.name, data))
                existing_names.add((f.name, len(data)))

    if st.session_state.queued_uploads:
        st.caption(f"**Queued Files ({len(st.session_state.queued_uploads)}):**")
        to_remove = None
        for idx, (fname, fbytes) in enumerate(st.session_state.queued_uploads):
            c1, c2, c3 = st.columns([6, 2, 1.4])
            c1.write(f"📄 **{fname}**")
            c2.caption(format_file_size(len(fbytes)))
            if c3.button("Remove", key=f"rm_q_{workflow_key}_{idx}"):
                to_remove = idx
        if to_remove is not None:
            st.session_state.queued_uploads.pop(to_remove)
            st.rerun()

        with st.expander("Extraction Options (Ultra-Fast Mode Enabled by Default)", expanded=False):
            col_a, col_b, col_c = st.columns(3)
            use_pymupdf = col_a.checkbox("PyMuPDF (Ultra Fast)", value=True, key=f"opt_pm_{workflow_key}")
            use_pdfplumber = col_b.checkbox("pdfplumber (Slower)", value=False, key=f"opt_pp_{workflow_key}")
            use_camelot = col_c.checkbox("Camelot (Slower)", value=False, key=f"opt_cam_{workflow_key}")
            use_ocr = col_a.checkbox("Tesseract OCR (Scanned PDFs)", value=False, key=f"opt_ocr_{workflow_key}")
            merge_mp = col_b.checkbox("Merge multi-page tables", value=True, key=f"opt_mp_{workflow_key}")
            detect_borderless = col_c.checkbox("Detect borderless tables", value=False, key=f"opt_bl_{workflow_key}")

        if st.button("Process All Queued Papers", type="primary", use_container_width=True, key=f"proc_{workflow_key}"):
            cfg = ExtractionConfig(
                use_pymupdf=use_pymupdf,
                use_pdfplumber=use_pdfplumber,
                use_camelot=use_camelot,
                use_ocr=use_ocr,
                ocr_dpi=150,
                detect_table_images=False,
                extract_figures_separately=False,
                merge_multipage_tables=merge_mp,
                detect_borderless=detect_borderless,
            )
            progress_bar = st.progress(0.0)
            status_box = st.empty()

            def _cb(idx: int, total: int, fname: str, state: str) -> None:
                if state == "processing":
                    status_box.info(f"Processing ({idx}/{total}): **{fname}** ...")
                else:
                    progress_bar.progress(idx / max(total, 1))

            outcomes = pm.process_batch(st.session_state.queued_uploads, config=cfg, progress_callback=_cb)
            new_ids = [o["paper_id"] for o in outcomes if o.get("paper_id") and o.get("status") in ("completed", "duplicate")]
            st.session_state.active_batch_ids = list(dict.fromkeys(new_ids))
            st.session_state.last_batch_outcomes = outcomes
            st.session_state.queued_uploads = []
            st.session_state.uploader_nonce += 1
            progress_bar.progress(1.0)
            status_box.success(f"Finished processing {len(outcomes)} file(s).")
            st.rerun()

    if st.session_state.last_batch_outcomes:
        for o in st.session_state.last_batch_outcomes:
            if o["status"] == "completed":
                st.success(f"✅ **{o['filename']}** — {o['message']}")
            elif o["status"] == "duplicate":
                st.warning(f"⏭️ **{o['filename']}** — {o['message']}")
            else:
                st.error(f"❌ **{o['filename']}** — {o['message']}")


def _render_keyword_search_block(active_papers: list[dict]) -> None:
    st.markdown("#### Keyword-Based Search")
    if not active_papers:
        st.info("Upload and process at least one PDF above to run Keyword Search.")
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        custom_query = st.text_input(
            "Enter keyword, phrase, or section name",
            placeholder="e.g., Compressive Strength, Accuracy, Results, Methodology...",
            key="cs_kw_input",
        )
    with col2:
        section_pick = st.selectbox(
            "Or select a predefined section",
            options=["-- None --"] + PREDEFINED_SECTIONS,
            key="cs_sec_pick",
        )

    col3, col4 = st.columns([1.2, 2])
    with col3:
        mode_label = st.radio(
            "Search Mode",
            options=[
                "Both (Section + Literal)",
                "Section Only",
                "Literal Keyword Only",
            ],
            key="cs_mode_radio",
        )
    with col4:
        scope_map = {f"{p.get('title') or p['filename']} ({p['filename']})": p["paper_id"] for p in active_papers}
        selected_labels = st.multiselect(
            "Search scope (leave empty for all active papers)",
            options=list(scope_map.keys()),
            key="cs_scope",
        )

    mode_key = (
        "section" if mode_label.startswith("Section") else "literal" if mode_label.startswith("Literal") else "both"
    )
    active_query = custom_query.strip() if custom_query.strip() else ("" if section_pick == "-- None --" else section_pick)
    target_ids = [scope_map[lbl] for lbl in selected_labels] if selected_labels else [p["paper_id"] for p in active_papers]

    if st.button("🔍 Search Active Papers", type="primary", key="cs_search_btn"):
        if not active_query:
            st.warning("Please enter a keyword or select a predefined section.")
            return
        res = pm.search(active_query, mode=mode_key, paper_ids=target_ids)
        if res["total_matches"] == 0:
            st.info(f"No matching information found for **\"{active_query}\"**.")
            return

        st.success(f"Found **{res['total_matches']}** match(es) across **{len(res['results'])}** paper(s) for **\"{active_query}\"**.")
        for group in res["results"]:
            with st.expander(f"📄 {group['title']} — {group['filename']} ({len(group['matches'])} text, {len(group['tables'])} table)", expanded=True):
                for m in group["matches"]:
                    pg = (
                        f"Page {m['page_number']}"
                        if m["page_number"] == m["page_end"]
                        else f"Pages {m['page_number']}–{m['page_end']}"
                    )
                    st.markdown(
                        f'<span class="rt-badge">{m["match_type"]}</span>'
                        f'<span class="rt-badge">{m["matched_section"]}</span>'
                        f'<span class="rt-badge">{pg}</span>'
                        f'<span class="rt-badge">Relevance: {m["relevance_score"]:.0f}%</span>',
                        unsafe_allow_html=True,
                    )
                    st.markdown(
                        f'<div style="line-height:1.65;color:#0F172A;margin-top:0.35rem;">{_highlight_keyword(m["excerpt"], group["keyword"])}</div>',
                        unsafe_allow_html=True,
                    )
                    st.markdown("---")
                if group["tables"]:
                    st.markdown("**Relevant Tables:**")
                    for tbl in group["tables"]:
                        st.markdown(f"*{tbl.display_title}* ({tbl.page_label}, {tbl.extraction_method})")
                        st.dataframe(dataframe_preview_copy(tbl.dataframe, max_rows=15), use_container_width=True, hide_index=True)


def _render_tables_tab(active_papers: list[dict]) -> None:
    active_ids = {p["paper_id"] for p in active_papers}
    all_pairs = [(p, t) for p, t in pm.db.get_all_tables() if p["paper_id"] in active_ids]
    if not all_pairs:
        st.info("No tables extracted for the current session.")
        return

    filter_options = ["All Active Papers"] + [f"{p.get('title') or p['filename']} ({p['filename']})" for p in active_papers]
    selected = st.selectbox("Filter by research paper", filter_options, key="tab_tbl_filter")
    if selected == "All Active Papers":
        shown = all_pairs
    else:
        target_pid = active_papers[filter_options.index(selected) - 1]["paper_id"]
        shown = [(p, t) for p, t in all_pairs if p["paper_id"] == target_pid]

    c1, c2 = st.columns(2)
    c1.download_button(
        "⬇️ Download Filtered Tables (Excel)",
        data=multi_paper_tables_to_excel_bytes(shown),
        file_name="ResearchTable_AI_V2_Tables.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    c2.download_button(
        "⬇️ Download Filtered Tables (CSV ZIP)",
        data=multi_paper_tables_to_csv_zip_bytes(shown),
        file_name="ResearchTable_AI_V2_Tables_CSV.zip",
        mime="application/zip",
        use_container_width=True,
    )

    for idx, (paper, tbl) in enumerate(shown):
        with st.expander(f"{paper.get('filename')} • {tbl.table_id} — {tbl.page_label} [{tbl.validation_status}]", expanded=(idx < 2)):
            st.markdown(f"**Caption:** {tbl.caption or '(Not detected)'}  |  **Method:** {tbl.extraction_method}")
            st.dataframe(dataframe_preview_copy(tbl.dataframe), use_container_width=True, hide_index=True)
            b1, b2, _ = st.columns([1.2, 1.2, 4])
            b1.download_button(
                "CSV",
                data=table_to_csv_bytes(tbl),
                file_name=build_export_filename(paper.get("filename", "paper"), tbl.table_id, "csv"),
                mime="text/csv",
                key=f"dl_csv_{paper['paper_id']}_{idx}",
            )
            b2.download_button(
                "Excel",
                data=table_to_excel_bytes(tbl),
                file_name=build_export_filename(paper.get("filename", "paper"), tbl.table_id, "xlsx"),
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                key=f"dl_xlsx_{paper['paper_id']}_{idx}",
            )


def _render_individual_summary_tab(active_papers: list[dict]) -> None:
    labels = [f"{p.get('title') or p['filename']} ({p['filename']})" for p in active_papers]
    default_idx = 0
    if st.session_state.selected_summary_paper_id:
        for i, p in enumerate(active_papers):
            if p["paper_id"] == st.session_state.selected_summary_paper_id:
                default_idx = i
                break

    chosen_label = st.selectbox("Select Research Paper", labels, index=default_idx, key="tab_ind_sel")
    paper = active_papers[labels.index(chosen_label)]
    summary = pm.db.get_summary(paper["paper_id"])
    if not summary:
        st.warning("No summary saved for this paper yet.")
        return

    st.markdown(f"#### {summary.get('title', paper.get('title'))}")
    st.caption(
        f"**Filename:** `{paper.get('filename')}` | "
        f"**Authors:** {summary.get('authors', 'Not identified')} | "
        f"**Year:** {summary.get('publication_year', 'Not identified')}"
    )
    d1, d2, _ = st.columns([1.3, 1.3, 4])
    d1.download_button(
        "⬇️ Download TXT",
        data=summary_to_txt_bytes(paper, summary),
        file_name=build_export_filename(paper["filename"], "summary", "txt"),
        mime="text/plain",
        key=f"sum_txt_{paper['paper_id']}",
    )
    d2.download_button(
        "⬇️ Download PDF",
        data=summary_to_pdf_bytes(paper, summary),
        file_name=build_export_filename(paper["filename"], "summary", "pdf"),
        mime="application/pdf",
        key=f"sum_pdf_{paper['paper_id']}",
    )

    for sec_name, info in summary.get("sections", {}).items():
        pages = info.get("pages") or []
        pg_lbl = f" — Pages {', '.join(map(str, pages))}" if pages else ""
        with st.expander(f"{sec_name}{pg_lbl}", expanded=(sec_name in ("Abstract Summary", "Results", "Conclusion"))):
            st.write(info.get("text", "Not found in document."))


def _render_combined_summary_tab(active_papers: list[dict]) -> None:
    bundles = [
        {
            "paper": p,
            "summary": pm.db.get_summary(p["paper_id"]) or {},
            "pages": pm.db.get_pages(p["paper_id"]),
            "tables_count": len(pm.db.get_tables(p["paper_id"])),
        }
        for p in active_papers
    ]
    combined = generate_combined_summary(bundles)
    st.caption(f"Analyzing **{combined.get('paper_count', 0)}** active paper(s) collectively.")
    for sec_title, items in combined.get("sections", {}).items():
        with st.expander(sec_title, expanded=True):
            for item in items:
                st.markdown(f"- {item}")


def _render_current_session() -> None:
    st.title("Current Session")

    # Step 1: Choose a Workflow (two clean cards matching the user's screenshot)
    st.markdown("### Choose a Workflow")
    left, right = st.columns(2)
    with left:
        st.markdown(
            """
            <div class="rt-card">
                <h3>OPTION 1: KEYWORD-BASED SEARCH</h3>
                <p>Search across uploaded papers for specific sections (Abstract, Results, Methodology, Conclusion) or custom keywords like "Compressive Strength" or "Accuracy", with highlighted matches and page numbers.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Open Keyword Search", type="primary", use_container_width=True, key="pick_search"):
            st.session_state.session_workflow = "search"
            st.rerun()

    with right:
        st.markdown(
            """
            <div class="rt-card">
                <h3>OPTION 2: MULTIPLE PAPER UPLOAD &amp; ANALYSIS</h3>
                <p>Upload multiple research paper PDFs in a single batch. Each paper is validated independently, parsed into sections, table-extracted, summarized individually, and compared collectively.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("Upload & Analyze Papers", type="primary", use_container_width=True, key="pick_upload"):
            st.session_state.session_workflow = "upload"
            st.rerun()

    wf = st.session_state.session_workflow
    if wf is None:
        st.info("Select **Option 1** or **Option 2** above to upload your research papers and begin.")
        return

    st.markdown("---")
    hdr1, hdr2 = st.columns([4, 1.5])
    hdr1.subheader("Workflow: Keyword-Based Search" if wf == "search" else "Workflow: Multiple Paper Upload & Analysis")
    if hdr2.button("🔄 New Extraction", key="cs_new_ext", use_container_width=True):
        _start_new_extraction()
        st.rerun()

    # Step 2: Upload & Process
    _render_upload_block(wf)

    active_papers = _get_active_papers()

    # If Keyword Search workflow, show the search interface right below upload
    if wf == "search":
        st.markdown("---")
        _render_keyword_search_block(active_papers)

    # Step 3: ALWAYS show Extracted Tables, Individual Summaries, and Combined Summary below
    if active_papers:
        st.markdown("---")
        st.markdown(f"### Session Results ({len(active_papers)} active paper(s))")
        tab_tbl, tab_ind, tab_comb = st.tabs(
            ["📊 Extracted Tables", "📝 Individual Summaries", "🔗 Combined Summary"]
        )
        with tab_tbl:
            _render_tables_tab(active_papers)
        with tab_ind:
            _render_individual_summary_tab(active_papers)
        with tab_comb:
            _render_combined_summary_tab(active_papers)


def _render_paper_collection() -> None:
    st.title("Paper Collection (History)")
    st.caption("All previously processed papers are stored here. Load any paper into your Current Session or clear history permanently.")
    papers = pm.list_papers()
    if not papers:
        st.info("Your paper collection is empty.")
        return

    hc1, hc2, hc3 = st.columns(3)
    if hc1.button("Load All into Current Session", key="load_all_hist", use_container_width=True):
        st.session_state.active_batch_ids = [
            p["paper_id"] for p in papers if p.get("processing_status") == "completed"
        ]
        if not st.session_state.session_workflow:
            st.session_state.session_workflow = "upload"
        _goto("Current Session")
    if hc2.button("🔄 Clear Active Session", key="hist_clear_active", use_container_width=True):
        _start_new_extraction()
        st.rerun()
    if hc3.button("🗑️ Clear All History", key="hist_clear_all", use_container_width=True):
        pm.db.clear_all_papers()
        _start_new_extraction()
        st.success("All papers removed from history.")
        st.rerun()

    st.markdown("---")
    for p in papers:
        pid = p["paper_id"]
        tbl_count = len(pm.db.get_tables(pid))
        raw_title = (p.get("title") or p.get("filename") or "Untitled").strip()
        short_title = raw_title if len(raw_title) <= 65 else raw_title[:62] + "..."
        status = (p.get("processing_status") or "unknown").upper()
        badge = " | ACTIVE" if pid in st.session_state.active_batch_ids else ""
        label = f"📄 {short_title}  —  {p['filename']}  [{status}{badge}]"
        with st.expander(label, expanded=False):
            st.markdown(f"**Title:** {raw_title}")
            st.write(
                f"**File:** {p['filename']}  •  **ID:** {pid}  •  "
                f"**Pages:** {p.get('total_pages', 0)}  •  "
                f"**Size:** {format_file_size(p.get('file_size_bytes', 0))}  •  "
                f"**Year:** {p.get('publication_year', 'Not identified')}  •  "
                f"**Tables:** {tbl_count}"
            )
            if p.get("error_message"):
                st.error(p["error_message"])
            b1, b2, b3, b4 = st.columns(4)
            if b1.button("Load into Session", key=f"load_ws_{pid}", use_container_width=True):
                if pid not in st.session_state.active_batch_ids:
                    st.session_state.active_batch_ids.append(pid)
                if not st.session_state.session_workflow:
                    st.session_state.session_workflow = "upload"
                _goto("Current Session")
            if b2.button("Open Summary", key=f"open_sum_{pid}", use_container_width=True):
                if pid not in st.session_state.active_batch_ids:
                    st.session_state.active_batch_ids.append(pid)
                st.session_state.selected_summary_paper_id = pid
                if not st.session_state.session_workflow:
                    st.session_state.session_workflow = "upload"
                _goto("Current Session")
            if b3.button("Reprocess", key=f"reproc_{pid}", use_container_width=True):
                res = pm.reprocess_paper(pid)
                if res["status"] == "completed":
                    st.success(res["message"])
                else:
                    st.error(res["message"])
                st.rerun()
            if b4.button("Remove", key=f"del_{pid}", use_container_width=True):
                pm.remove_paper(pid)
                st.session_state.active_batch_ids = [
                    x for x in st.session_state.active_batch_ids if x != pid
                ]
                st.rerun()


def main() -> None:
    page = _render_sidebar()
    if page == "Dashboard":
        _render_dashboard()
    elif page == "Current Session":
        _render_current_session()
    elif page == "Paper Collection":
        _render_paper_collection()


if __name__ == "__main__":
    main()
