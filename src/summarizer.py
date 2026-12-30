"""Modular offline extractive summarization engine for ResearchTable AI V2.

Uses TF-IDF sentence scoring + TextRank (cosine-similarity graph centrality)
combined with section-aware extraction. Requires zero paid APIs or API keys.
Designed behind a clean function contract so a local or external LLM can be
plugged in cleanly in a future version.
"""

from __future__ import annotations

import io
import math
import re
from collections import Counter
from typing import Any

import numpy as np

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    _HAS_SKLEARN = False

try:
    import networkx as nx

    _HAS_NETWORKX = True
except ImportError:  # pragma: no cover
    _HAS_NETWORKX = False

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    _HAS_REPORTLAB = True
except ImportError:  # pragma: no cover
    _HAS_REPORTLAB = False


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")
_NUM_RESULT_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:%|MPa|GPa|kPa|kN|N|mm|cm|m|kg|g|mg|ml|L|°C|K|ms|s|Hz|kHz|MHz|dB|ppm|wt%|vol%|±\s*\d+(?:\.\d+)?)\b"
)
_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "were", "was", "are", "is",
    "have", "has", "had", "not", "but", "can", "also", "been", "their", "which",
    "into", "more", "than", "such", "when", "then", "using", "used", "based", "between",
    "study", "paper", "research", "results", "table", "figure", "fig",
}


def split_sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []
    parts = _SENT_SPLIT_RE.split(cleaned)
    return [p.strip() for p in parts if len(p.strip()) >= 25]


def extractive_summarize(text: str, max_sentences: int = 4) -> str:
    """Summarize text using TF-IDF + TextRank without inventing information."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    if len(sentences) <= max_sentences:
        return " ".join(sentences)

    scores: np.ndarray
    if _HAS_SKLEARN:
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=3000)
            matrix = vec.fit_transform(sentences)
            sim = cosine_similarity(matrix)
            np.fill_diagonal(sim, 0.0)
            if _HAS_NETWORKX:
                graph = nx.from_numpy_array(sim)
                pr = nx.pagerank(graph, max_iter=200)
                scores = np.array([pr.get(i, 0.0) for i in range(len(sentences))])
            else:
                scores = sim.sum(axis=1)
            # Slight bonus for earlier sentences (lead bias in academic sections)
            for i in range(len(sentences)):
                scores[i] *= 1.0 + 0.15 * (1.0 - i / max(len(sentences), 1))
        except ValueError:
            scores = np.arange(len(sentences), 0, -1, dtype=float)
    else:
        word_freq = Counter(
            w.lower()
            for s in sentences
            for w in re.findall(r"[a-zA-Z]{3,}", s)
            if w.lower() not in _STOPWORDS
        )
        raw_scores = []
        for s in sentences:
            words = [w.lower() for w in re.findall(r"[a-zA-Z]{3,}", s) if w.lower() not in _STOPWORDS]
            raw_scores.append(sum(word_freq[w] for w in words) / max(math.sqrt(len(words) + 1), 1.0))
        scores = np.array(raw_scores, dtype=float)

    top_idx = sorted(np.argsort(scores)[::-1][:max_sentences].tolist())
    return " ".join(sentences[i] for i in top_idx)


def extract_top_keywords(text: str, top_n: int = 12) -> list[str]:
    words = [
        w.lower()
        for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", text or "")
        if w.lower() not in _STOPWORDS
    ]
    return [w for w, _ in Counter(words).most_common(top_n)]


def extract_numerical_results(pages: list[dict[str, Any]], max_items: int = 10) -> list[dict[str, Any]]:
    """Extract sentences containing quantitative metrics with exact page references."""
    findings: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in pages:
        pnum = int(page.get("page_number", 1))
        for sent in split_sentences(page.get("text", "")):
            matches = _NUM_RESULT_RE.findall(sent)
            if matches and sent not in seen and 30 <= len(sent) <= 320:
                seen.add(sent)
                findings.append({"page": pnum, "sentence": sent, "values": list(dict.fromkeys(matches))[:5]})
                if len(findings) >= max_items:
                    return findings
    return findings


def _find_section_content(sections: list[dict[str, Any]], names: list[str]) -> tuple[str, list[int]]:
    texts: list[str] = []
    pages: list[int] = []
    wanted = {n.lower() for n in names}
    for sec in sections:
        if sec.get("canonical_name", "").lower() in wanted:
            content = sec.get("content", "").strip()
            if content:
                texts.append(content)
                pages.extend(range(int(sec.get("page_start", 1)), int(sec.get("page_end", 1)) + 1))
    return "\n\n".join(texts), sorted(set(pages))


def _keyword_sentences(pages: list[dict[str, Any]], cue_words: list[str], max_sentences: int = 3) -> tuple[str, list[int]]:
    matched: list[str] = []
    pgs: list[int] = []
    pattern = re.compile("|".join(re.escape(c) for c in cue_words), re.I)
    for page in pages:
        pnum = int(page.get("page_number", 1))
        for sent in split_sentences(page.get("text", "")):
            if pattern.search(sent):
                matched.append(sent)
                pgs.append(pnum)
                if len(matched) >= max_sentences:
                    return " ".join(matched), sorted(set(pgs))
    return " ".join(matched), sorted(set(pgs))


def generate_paper_summary(
    paper_meta: dict[str, Any],
    pages: list[dict[str, Any]],
    sections: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a structured 10-category individual research paper summary.

    Missing sections are explicitly marked 'Not found in document.' rather than fabricated.
    """
    full_text = "\n\n".join(p.get("text", "") for p in pages)
    if not full_text.strip():
        empty_msg = "Not found in document (no extractable text available)."
        return {
            "title": paper_meta.get("title", "Untitled Paper"),
            "authors": paper_meta.get("authors", "Not identified"),
            "publication_year": paper_meta.get("publication_year", "Not identified"),
            "engine": "TF-IDF + TextRank Extractive Summarizer (Offline)",
            "sections": {
                k: {"text": empty_msg, "pages": [], "found": False}
                for k in (
                    "Abstract Summary",
                    "Research Problem",
                    "Research Objectives",
                    "Methodology",
                    "Materials or Dataset Used",
                    "Important Findings",
                    "Results",
                    "Conclusion",
                    "Limitations",
                    "Future Scope",
                )
            },
            "key_numerical_results": [],
            "top_keywords": [],
        }

    def _build(
        sec_names: list[str],
        cue_words: list[str] | None = None,
        max_sents: int = 4,
    ) -> dict[str, Any]:
        raw, pgs = _find_section_content(sections, sec_names)
        if raw:
            summary_txt = extractive_summarize(raw, max_sentences=max_sents)
            return {"text": summary_txt, "pages": pgs, "found": True}
        if cue_words:
            cue_txt, cue_pgs = _keyword_sentences(pages, cue_words, max_sentences=min(3, max_sents))
            if cue_txt:
                return {"text": cue_txt, "pages": cue_pgs, "found": True}
        return {"text": "Not found in document.", "pages": [], "found": False}

    summary_sections = {
        "Abstract Summary": _build(["Abstract"], max_sents=4),
        "Research Problem": _build(
            ["Research Problem", "Introduction"],
            cue_words=["problem", "challenge", "gap", "lack of", "remains unclear", "however"],
            max_sents=3,
        ),
        "Research Objectives": _build(
            ["Research Objectives"],
            cue_words=["objective", "aim of this", "this study aims", "purpose of this", "goal is to", "we investigate"],
            max_sents=3,
        ),
        "Methodology": _build(
            ["Methodology"],
            cue_words=["methodology", "proposed method", "experimental setup", "procedure", "we use", "we propose"],
            max_sents=4,
        ),
        "Materials or Dataset Used": _build(
            ["Materials and Dataset"],
            cue_words=["dataset", "materials used", "specimens", "samples were", "mix proportion", "cement", "data collected"],
            max_sents=3,
        ),
        "Important Findings": _build(
            ["Results", "Experimental Results", "Discussion"],
            cue_words=["finding", "demonstrated", "showed that", "indicated that", "observed that", "achieved"],
            max_sents=4,
        ),
        "Results": _build(
            ["Experimental Results", "Results"],
            cue_words=["results show", "achieved", "accuracy", "strength", "performance", "increased by", "decreased by"],
            max_sents=4,
        ),
        "Conclusion": _build(
            ["Conclusion"],
            cue_words=["in conclusion", "we conclude", "to conclude", "overall,", "these results confirm"],
            max_sents=4,
        ),
        "Limitations": _build(
            ["Limitations"],
            cue_words=["limitation", "constrained by", "restricted to", "drawback", "weakness", "small sample"],
            max_sents=3,
        ),
        "Future Scope": _build(
            ["Future Work"],
            cue_words=["future work", "future research", "future studies", "further investigation", "recommended that"],
            max_sents=3,
        ),
    }

    return {
        "title": paper_meta.get("title", "Untitled Paper"),
        "authors": paper_meta.get("authors", "Not identified"),
        "publication_year": paper_meta.get("publication_year", "Not identified"),
        "engine": "TF-IDF + TextRank Extractive Summarizer (Offline)",
        "sections": summary_sections,
        "key_numerical_results": extract_numerical_results(pages, max_items=10),
        "top_keywords": extract_top_keywords(full_text, top_n=12),
    }


def summary_to_txt_bytes(paper: dict[str, Any], summary: dict[str, Any]) -> bytes:
    """Export an individual paper summary as UTF-8 TXT bytes."""
    lines = [
        "ResearchTable AI — Individual Paper Summary",
        "=" * 60,
        f"Title: {summary.get('title', paper.get('title', ''))}",
        f"Filename: {paper.get('filename', '')}",
        f"Authors: {summary.get('authors', 'Not identified')}",
        f"Publication Year: {summary.get('publication_year', 'Not identified')}",
        f"Summarization Engine: {summary.get('engine', 'Offline Extractive')}",
        "",
    ]
    for sec_name, info in summary.get("sections", {}).items():
        pages = info.get("pages") or []
        pg_label = f" (Pages: {', '.join(map(str, pages))})" if pages else ""
        lines.append(f"## {sec_name}{pg_label}")
        lines.append(info.get("text", "Not found in document."))
        lines.append("")

    num_results = summary.get("key_numerical_results") or []
    if num_results:
        lines.append("## Key Numerical Results")
        for item in num_results:
            lines.append(f"- [Page {item['page']}] {item['sentence']}")
        lines.append("")

    return "\n".join(lines).encode("utf-8")


def summary_to_pdf_bytes(paper: dict[str, Any], summary: dict[str, Any]) -> bytes:
    """Export an individual paper summary as a clean PDF using ReportLab."""
    if not _HAS_REPORTLAB:
        return summary_to_txt_bytes(paper, summary)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.7 * inch, bottomMargin=0.7 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle("RTTitle", parent=styles["Heading1"], fontSize=16, spaceAfter=6)
    h2_style = ParagraphStyle("RTH2", parent=styles["Heading2"], fontSize=12, spaceBefore=10, spaceAfter=4)
    body_style = ParagraphStyle("RTBody", parent=styles["BodyText"], fontSize=10, leading=14)

    def _esc(s: str) -> str:
        return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    story = [
        Paragraph("ResearchTable AI — Individual Paper Summary", title_style),
        Paragraph(f"<b>Title:</b> {_esc(str(summary.get('title', paper.get('title', ''))))}", body_style),
        Paragraph(f"<b>Filename:</b> {_esc(str(paper.get('filename', '')))}", body_style),
        Paragraph(
            f"<b>Authors:</b> {_esc(str(summary.get('authors', 'Not identified')))} | "
            f"<b>Year:</b> {_esc(str(summary.get('publication_year', 'Not identified')))}",
            body_style,
        ),
        Spacer(1, 0.15 * inch),
    ]

    for sec_name, info in summary.get("sections", {}).items():
        pages = info.get("pages") or []
        pg_label = f" (Pages: {', '.join(map(str, pages))})" if pages else ""
        story.append(Paragraph(_esc(f"{sec_name}{pg_label}"), h2_style))
        story.append(Paragraph(_esc(str(info.get("text", "Not found in document."))), body_style))

    num_results = summary.get("key_numerical_results") or []
    if num_results:
        story.append(Paragraph("Key Numerical Results", h2_style))
        for item in num_results:
            story.append(Paragraph(_esc(f"• [Page {item['page']}] {item['sentence']}"), body_style))

    doc.build(story)
    return buf.getvalue()
