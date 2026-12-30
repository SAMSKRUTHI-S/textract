"""Detect standard academic research paper sections from extracted page text."""

from __future__ import annotations

import re
from typing import Any

# Canonical section names mapped to heading match patterns
_CANONICAL_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("Abstract", re.compile(r"^(?:abstract|summary)$", re.I)),
    ("Introduction", re.compile(r"^(?:introduction|background|overview)$", re.I)),
    (
        "Literature Review",
        re.compile(r"^(?:literature\s+review|related\s+work|prior\s+work|previous\s+studies)$", re.I),
    ),
    (
        "Research Problem",
        re.compile(r"^(?:problem\s+statement|research\s+problem|motivation)$", re.I),
    ),
    (
        "Research Objectives",
        re.compile(r"^(?:objectives|research\s+objectives|aims?\s+and\s+objectives|scope\s+and\s+objectives)$", re.I),
    ),
    (
        "Materials and Dataset",
        re.compile(
            r"^(?:materials?(?:\s+and\s+methods)?|materials?\s+used|datasets?|data\s+collection|data\s+and\s+materials?)$",
            re.I,
        ),
    ),
    (
        "Methodology",
        re.compile(
            r"^(?:methodology|methods?|research\s+methodology|experimental\s+(?:setup|program|procedure|methods?)|proposed\s+(?:method|approach|framework)|approach)$",
            re.I,
        ),
    ),
    (
        "Experimental Results",
        re.compile(r"^(?:experimental\s+results?|test\s+results?)$", re.I),
    ),
    (
        "Results",
        re.compile(r"^(?:results?|findings?|results?\s+and\s+discussion|experimental\s+results?\s+and\s+discussion)$", re.I),
    ),
    ("Discussion", re.compile(r"^(?:discussion|analysis\s+and\s+discussion|analysis)$", re.I)),
    ("Limitations", re.compile(r"^(?:limitations?|study\s+limitations?|threats\s+to\s+validity)$", re.I)),
    (
        "Future Work",
        re.compile(r"^(?:future\s+(?:work|scope|research|directions?)|recommendations?)$", re.I),
    ),
    (
        "Conclusion",
        re.compile(r"^(?:conclusions?|concluding\s+remarks?|conclusions?\s+and\s+future\s+work|summary\s+and\s+conclusions?)$", re.I),
    ),
    ("References", re.compile(r"^(?:references?|bibliography|works\s+cited)$", re.I)),
    ("Acknowledgements", re.compile(r"^(?:acknowledg(?:e)?ments?|funding)$", re.I)),
]

# Matches optional section numbering like "1.", "2.1", "III.", "IV -"
_HEADING_PREFIX_RE = re.compile(r"^(?:(?:\d+(?:\.\d+)*|[IVXivx]+)\.?\s*[-–—]?\s+)?(.+?)\s*:?\s*$")

PREDEFINED_SECTIONS: list[str] = [
    "Abstract",
    "Introduction",
    "Literature Review",
    "Research Problem",
    "Research Objectives",
    "Methodology",
    "Materials and Dataset",
    "Experimental Results",
    "Results",
    "Discussion",
    "Limitations",
    "Future Work",
    "Conclusion",
]


def _match_canonical_heading(line: str) -> tuple[str, str] | None:
    """Return `(original_heading, canonical_name)` if line looks like a section heading."""
    cleaned = line.strip()
    if not cleaned or len(cleaned) > 85 or len(cleaned) < 4:
        return None
    # Headings rarely end with sentence periods
    if cleaned.endswith(".") and not re.match(r"^\d+\.", cleaned):
        return None
    m = _HEADING_PREFIX_RE.match(cleaned)
    if not m:
        return None
    candidate = m.group(1).strip().rstrip(":").strip()
    # Ignore candidates that look like body sentences
    if len(candidate.split()) > 6:
        return None
    for canonical, pattern in _CANONICAL_PATTERNS:
        if pattern.match(candidate):
            return cleaned.rstrip(":").strip(), canonical
    return None


def detect_sections(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Detect ordered research paper sections across all pages."""
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for page in pages:
        page_num = int(page.get("page_number", 1))
        text = page.get("text", "")
        if not text:
            continue
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line:
                if current is not None:
                    current["_lines"].append("")
                continue
            matched = _match_canonical_heading(line)
            if matched is not None:
                heading, canonical = matched
                if current is not None:
                    content = "\n".join(current.pop("_lines")).strip()
                    current["content"] = re.sub(r"\n{3,}", "\n\n", content)
                    if current["content"]:
                        sections.append(current)
                current = {
                    "section_name": heading,
                    "canonical_name": canonical,
                    "page_start": page_num,
                    "page_end": page_num,
                    "_lines": [],
                }
            elif current is not None:
                current["page_end"] = page_num
                current["_lines"].append(line)

    if current is not None:
        content = "\n".join(current.pop("_lines")).strip()
        current["content"] = re.sub(r"\n{3,}", "\n\n", content)
        if current["content"]:
            sections.append(current)

    return sections
