"""Combined multi-paper comparative summarization for ResearchTable AI V2.

Produces sections A through I grounded strictly in the uploaded papers,
distinguishing findings per source paper and never inventing numbers or
merging contradictory statements.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    _HAS_SKLEARN = True
except ImportError:  # pragma: no cover
    _HAS_SKLEARN = False


def generate_combined_summary(
    paper_bundles: list[dict[str, Any]],
) -> dict[str, Any]:
    """Generate a combined summary across multiple processed papers.

    Each item in `paper_bundles` should contain:
    `{"paper": dict, "summary": dict, "pages": list[dict], "tables_count": int}`.
    """
    if not paper_bundles:
        return {
            "paper_count": 0,
            "paper_titles": [],
            "sections": {},
            "similarity_matrix": [],
            "note": "No processed papers available for combined summarization.",
        }

    titles = [b["paper"].get("title") or b["paper"].get("filename", "Untitled") for b in paper_bundles]
    filenames = [b["paper"].get("filename", "") for b in paper_bundles]

    # Collect per-paper keyword overlap
    all_keywords: Counter[str] = Counter()
    paper_kw_sets: list[set[str]] = []
    for b in paper_bundles:
        kws = set(b.get("summary", {}).get("top_keywords") or [])
        paper_kw_sets.append(kws)
        for kw in kws:
            all_keywords[kw] += 1

    shared_keywords = [kw for kw, count in all_keywords.most_common(15) if count >= 2] if len(paper_bundles) > 1 else [
        kw for kw, _ in all_keywords.most_common(10)
    ]

    # TF-IDF similarity matrix across papers
    sim_matrix: list[list[float]] = []
    if _HAS_SKLEARN and len(paper_bundles) >= 2:
        docs = [
            " ".join(p.get("text", "") for p in b.get("pages", []))[:25000] or b["paper"].get("title", "")
            for b in paper_bundles
        ]
        try:
            vec = TfidfVectorizer(stop_words="english", max_features=3000)
            mat = vec.fit_transform(docs)
            raw_sim = cosine_similarity(mat)
            sim_matrix = [[round(float(val), 3) for val in row] for row in raw_sim]
        except ValueError:
            sim_matrix = []

    def _per_paper_section(sec_key: str) -> list[str]:
        items: list[str] = []
        for b in paper_bundles:
            p = b["paper"]
            label = p.get("title") or p.get("filename", "Untitled")
            fname = p.get("filename", "")
            sec = b.get("summary", {}).get("sections", {}).get(sec_key, {})
            if sec.get("found") and sec.get("text"):
                pages = sec.get("pages") or []
                pg_str = f" [Pages {', '.join(map(str, pages))}]" if pages else ""
                items.append(f"**{label}** (`{fname}`){pg_str}: {sec['text']}")
            else:
                items.append(f"**{label}** (`{fname}`): Not found in document.")
        return items

    # A. Overall Research Overview
    overview_lines = [
        f"This combined analysis covers **{len(paper_bundles)}** research paper(s): "
        + "; ".join(f"{t} (`{fn}`)" for t, fn in zip(titles, filenames))
        + "."
    ]
    if shared_keywords:
        overview_lines.append(
            "Common recurring topics/terms across the collection: " + ", ".join(shared_keywords[:10]) + "."
        )

    # B. Common Research Objectives
    obj_items = _per_paper_section("Research Objectives")

    # C. Methodology Comparison
    meth_items = _per_paper_section("Methodology")

    # D. Important Findings
    find_items = _per_paper_section("Important Findings")

    # E. Results Comparison (strictly per-paper numerical values)
    res_items: list[str] = []
    for b in paper_bundles:
        p = b["paper"]
        label = p.get("title") or p.get("filename", "Untitled")
        num_res = b.get("summary", {}).get("key_numerical_results") or []
        if num_res:
            snippets = "; ".join(f"[p.{nr['page']}] {', '.join(nr['values'])}" for nr in num_res[:4])
            res_items.append(f"**{label}**: Quantitative values reported — {snippets}.")
        else:
            sec = b.get("summary", {}).get("sections", {}).get("Results", {})
            if sec.get("found"):
                res_items.append(f"**{label}**: {sec['text']}")
            else:
                res_items.append(f"**{label}**: Insufficient numerical results extracted for comparison.")

    # F. Similarities
    sim_items: list[str] = []
    if len(paper_bundles) < 2:
        sim_items.append("At least two processed papers are required to identify cross-paper similarities.")
    else:
        if shared_keywords:
            sim_items.append("Shared domain terminology across papers: " + ", ".join(shared_keywords[:12]) + ".")
        if sim_matrix:
            for i in range(len(paper_bundles)):
                for j in range(i + 1, len(paper_bundles)):
                    score = sim_matrix[i][j] * 100.0
                    sim_items.append(
                        f"Lexical/TF-IDF content similarity between **{titles[i]}** and **{titles[j]}**: **{score:.1f}%**."
                    )

    # G. Differences
    diff_items: list[str] = []
    if len(paper_bundles) < 2:
        diff_items.append("At least two processed papers are required to highlight cross-paper differences.")
    else:
        for idx, b in enumerate(paper_bundles):
            unique_kws = sorted(paper_kw_sets[idx] - set().union(*(s for k, s in enumerate(paper_kw_sets) if k != idx)))
            if unique_kws:
                diff_items.append(f"**{titles[idx]}** distinctive terms: " + ", ".join(unique_kws[:8]) + ".")
        diff_items.append(
            "Dataset sizes, methodologies, and reported numerical metrics are preserved separately per paper "
            "above to avoid merging potentially non-comparable or contradictory outcomes."
        )

    # H. Research Gaps (only explicitly stated limitations & future work)
    gap_items: list[str] = []
    for b in paper_bundles:
        p = b["paper"]
        label = p.get("title") or p.get("filename", "Untitled")
        lim = b.get("summary", {}).get("sections", {}).get("Limitations", {})
        fut = b.get("summary", {}).get("sections", {}).get("Future Scope", {})
        if lim.get("found"):
            gap_items.append(f"**{label}** (Explicit Limitation): {lim['text']}")
        if fut.get("found"):
            gap_items.append(f"**{label}** (Explicit Future Work): {fut['text']}")
        if not lim.get("found") and not fut.get("found"):
            gap_items.append(f"**{label}**: No explicit limitations or future scope statements identified.")

    # I. Overall Conclusion
    conc_items = _per_paper_section("Conclusion")

    return {
        "paper_count": len(paper_bundles),
        "paper_titles": titles,
        "similarity_matrix": sim_matrix,
        "sections": {
            "A. Overall Research Overview": overview_lines,
            "B. Common Research Objectives": obj_items,
            "C. Methodology Comparison": meth_items,
            "D. Important Findings": find_items,
            "E. Results Comparison": res_items,
            "F. Similarities": sim_items,
            "G. Differences": diff_items,
            "H. Research Gaps": gap_items,
            "I. Overall Conclusion": conc_items,
        },
    }
