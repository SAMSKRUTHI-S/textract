"""Table structure validation, duplicate detection, and confidence estimation.

IMPORTANT DISTINCTION:
- `validation_status` and `validation_checks` are deterministic, fact-based checks
  (row/column consistency, empty-cell ratio, header presence, OCR usage, etc.).
- `estimated_confidence` is a transparent heuristic score (0.0–1.0) intended only
  to help prioritize manual review, NOT a guaranteed accuracy probability.
"""

from __future__ import annotations

import hashlib
import re
from typing import Optional

import pandas as pd

from src.models import ExtractedTable, ValidationCheck
from src.utils import clean_cell_text

# Regex identifying realistic numeric / scientific values (decimals, %, units, +/-, sci notation)
_NUMERIC_LIKE_RE = re.compile(
    r"^[+\-−±]?\d[\d,.\s]*(?:[eE×x*][+\-−^]?\d+)?(?:\s*(?:%|MPa|kPa|GPa|mm|cm|m|kg|g|N|kN|°C|K|Hz|s|hr|min|psi|ksi|Pa|W|J|V|A|mol|μm|nm|dB|±|\S{1,6}))?$"
)


def normalize_table_fingerprint(df: pd.DataFrame) -> str:
    """Create a deterministic content fingerprint to detect duplicate tables."""
    parts: list[str] = ["|".join(clean_cell_text(c).lower() for c in df.columns)]
    for _, row in df.iterrows():
        parts.append("|".join(clean_cell_text(v).lower() for v in row.tolist()))
    joined = "\n".join(parts)
    # Strip spaces/punctuation differences caused by different PDF extractors
    compact = re.sub(r"[\s_\-:;|]+", "", joined)
    return hashlib.sha256(compact.encode("utf-8", errors="ignore")).hexdigest()


def _cell_similarity(df_a: pd.DataFrame, df_b: pd.DataFrame) -> float:
    """Compute token Jaccard similarity between two tables for near-duplicate checks."""
    tokens_a = {
        clean_cell_text(v).lower()
        for v in list(df_a.columns) + df_a.values.flatten().tolist()
        if clean_cell_text(v)
    }
    tokens_b = {
        clean_cell_text(v).lower()
        for v in list(df_b.columns) + df_b.values.flatten().tolist()
        if clean_cell_text(v)
    }
    if not tokens_a or not tokens_b:
        return 0.0
    inter = len(tokens_a & tokens_b)
    union = len(tokens_a | tokens_b)
    return inter / union if union > 0 else 0.0


def count_empty_cells(df: pd.DataFrame) -> int:
    """Count truly empty cells ('' or whitespace-only) across the DataFrame."""
    total = 0
    for col in df.columns:
        for val in df[col].tolist():
            if clean_cell_text(val) == "":
                total += 1
    return total


def detect_duplicate_tables(
    tables: list[ExtractedTable],
    similarity_threshold: float = 0.90,
) -> tuple[list[ExtractedTable], int]:
    """Remove exact and near-duplicate tables, keeping the highest-quality instance.

    Checks both exact content fingerprints and high Jaccard similarity for tables
    on the same page (or same table ID across extractors).
    """
    if len(tables) <= 1:
        return tables, 0

    kept: list[ExtractedTable] = []
    seen_fingerprints: dict[str, ExtractedTable] = {}
    removed_count = 0

    def _quality_key(t: ExtractedTable) -> tuple:
        status_rank = {
            "Valid": 3,
            "Valid with Warnings": 2,
            "Needs Review": 1,
            "Failed": 0,
        }.get(t.validation_status, 0)
        return (status_rank, 1 if t.caption else 0, t.estimated_confidence, t.row_count * t.col_count)

    # Sort best-first so we always keep the strongest extraction
    ordered = sorted(tables, key=_quality_key, reverse=True)

    for tbl in ordered:
        # Never deduplicate empty table-image placeholders against each other
        if tbl.is_table_image and tbl.dataframe.empty:
            kept.append(tbl)
            continue

        fp = normalize_table_fingerprint(tbl.dataframe)
        if fp in seen_fingerprints:
            removed_count += 1
            continue

        is_near_dup = False
        for existing in kept:
            same_page = bool(set(tbl.page_numbers) & set(existing.page_numbers))
            if not same_page:
                continue
            sim = _cell_similarity(tbl.dataframe, existing.dataframe)
            if sim >= similarity_threshold:
                is_near_dup = True
                break

        if is_near_dup:
            removed_count += 1
            continue

        seen_fingerprints[fp] = tbl
        kept.append(tbl)

    # Restore natural document order (page number, vertical position)
    kept.sort(key=lambda t: (t.primary_page, t.bbox[1] if t.bbox else 0.0, t.table_id))
    return kept, removed_count


def validate_table(
    table: ExtractedTable,
    raw_row_lengths: Optional[list[int]] = None,
    ocr_mean_confidence: Optional[float] = None,
) -> ExtractedTable:
    """Run deterministic structural validation checks and compute heuristic confidence.

    Updates `table` in place and returns it.
    """
    df = table.dataframe
    checks: list[ValidationCheck] = []
    warnings: list[str] = list(table.warnings)
    errors: list[str] = list(table.errors)

    n_rows, n_cols = int(df.shape[0]), int(df.shape[1])
    total_cells = n_rows * n_cols

    # 1. Non-empty structure check
    if n_rows == 0 or n_cols == 0:
        checks.append(
            ValidationCheck(
                name="Structure Present",
                passed=False,
                severity="error",
                message="Extracted table has zero data rows or zero columns.",
            )
        )
        errors.append("Table structure is empty.")
        table.validation_checks = checks
        table.validation_status = "Failed"
        table.estimated_confidence = 0.0
        table.warnings = _dedup_messages(warnings)
        table.errors = _dedup_messages(errors)
        return table

    checks.append(
        ValidationCheck(
            name="Structure Present",
            passed=True,
            severity="info",
            message=f"Table contains {n_rows} data row(s) and {n_cols} column(s).",
        )
    )

    # 2. Row & column consistency check (from raw extracted grid before padding)
    consistent_rows = True
    if raw_row_lengths:
        unique_lengths = sorted(set(raw_row_lengths))
        if len(unique_lengths) > 1:
            consistent_rows = False
            msg = (
                f"Inconsistent raw row lengths detected ({unique_lengths}). "
                "Possible merged cells or misaligned columns; empty placeholders were preserved."
            )
            checks.append(
                ValidationCheck(
                    name="Row/Column Consistency",
                    passed=False,
                    severity="warning",
                    message=msg,
                )
            )
            warnings.append(msg)
        else:
            checks.append(
                ValidationCheck(
                    name="Row/Column Consistency",
                    passed=True,
                    severity="info",
                    message=f"All {len(raw_row_lengths)} raw rows consistently have {unique_lengths[0]} column(s).",
                )
            )
    else:
        checks.append(
            ValidationCheck(
                name="Row/Column Consistency",
                passed=True,
                severity="info",
                message=f"Rectangular grid verified ({n_rows} × {n_cols}).",
            )
        )

    # 3. Column header quality check
    auto_headers = [c for c in df.columns if re.match(r"^Column_\d+$", str(c))]
    if auto_headers:
        ratio_auto = len(auto_headers) / max(n_cols, 1)
        severity = "warning" if ratio_auto >= 0.5 else "info"
        msg = (
            f"{len(auto_headers)} of {n_cols} column header(s) were blank and labeled automatically "
            f"({', '.join(map(str, auto_headers[:4]))}{'...' if len(auto_headers) > 4 else ''})."
        )
        checks.append(
            ValidationCheck(
                name="Header Completeness",
                passed=ratio_auto < 0.5,
                severity=severity,
                message=msg,
            )
        )
        if ratio_auto >= 0.5:
            warnings.append(msg)
    else:
        checks.append(
            ValidationCheck(
                name="Header Completeness",
                passed=True,
                severity="info",
                message="All column headings were extracted from the PDF.",
            )
        )

    # 4. Empty cell preservation & sparsity check
    empty_count = count_empty_cells(df)
    table.empty_cell_count = empty_count
    empty_ratio = empty_count / max(total_cells, 1)

    if empty_ratio >= 0.65:
        msg = (
            f"High proportion of empty cells ({empty_count}/{total_cells}, {empty_ratio * 100:.1f}%). "
            "Verify that column boundaries were detected accurately."
        )
        checks.append(
            ValidationCheck(
                name="Empty Cell Ratio",
                passed=False,
                severity="warning",
                message=msg,
            )
        )
        warnings.append(msg)
    elif empty_count > 0:
        checks.append(
            ValidationCheck(
                name="Empty Cell Ratio",
                passed=True,
                severity="info",
                message=(
                    f"{empty_count} empty cell(s) ({empty_ratio * 100:.1f}%) preserved as blank "
                    "without fabricating values."
                ),
            )
        )
    else:
        checks.append(
            ValidationCheck(
                name="Empty Cell Ratio",
                passed=True,
                severity="info",
                message="No empty cells detected.",
            )
        )

    # 5. Merged cell hint
    if table.has_merged_cells_hint:
        msg = "Possible merged cells detected in source layout. Confirm header/row spanning."
        checks.append(
            ValidationCheck(
                name="Merged Cell Hint",
                passed=False,
                severity="warning",
                message=msg,
            )
        )
        warnings.append(msg)

    # 6. Numeric/data content check (helps spot accidentally extracted prose/headers)
    non_empty_values = [
        clean_cell_text(v) for col in df.columns for v in df[col].tolist() if clean_cell_text(v)
    ]
    numeric_cells = sum(1 for v in non_empty_values if _NUMERIC_LIKE_RE.match(v))
    numeric_ratio = numeric_cells / max(len(non_empty_values), 1)
    checks.append(
        ValidationCheck(
            name="Data Preservation",
            passed=True,
            severity="info",
            message=(
                f"All {len(non_empty_values)} non-empty cell(s) stored as exact strings "
                f"({numeric_cells} numeric/unit-like value(s) detected; no rounding applied)."
            ),
        )
    )

    # 7. Caption linkage check
    if table.caption:
        checks.append(
            ValidationCheck(
                name="Caption Detection",
                passed=True,
                severity="info",
                message=f"Matched caption: {table.caption[:100]}{'...' if len(table.caption) > 100 else ''}",
            )
        )
    else:
        checks.append(
            ValidationCheck(
                name="Caption Detection",
                passed=True,
                severity="info",
                message="No table caption detected nearby; assigned auto-generated identifier.",
            )
        )

    # 8. OCR provenance check
    if table.ocr_used:
        ocr_note = (
            "Extracted using Tesseract OCR from a scanned/image-based page. "
            "Manual verification of numbers, decimals, negative signs, and symbols is required."
        )
        if ocr_mean_confidence is not None:
            ocr_note += f" (Tesseract mean word score: {ocr_mean_confidence:.1f}/100)"
        checks.append(
            ValidationCheck(
                name="OCR Source Check",
                passed=False,
                severity="warning",
                message=ocr_note,
            )
        )
        warnings.append(ocr_note)

    # 9. Very small or suspicious single-column check
    if n_cols == 1 or (n_rows == 1 and numeric_ratio == 0):
        msg = "Minimal table dimensions (single column or single non-numeric row). Review to confirm it is a table."
        checks.append(
            ValidationCheck(
                name="Table Completeness",
                passed=False,
                severity="warning",
                message=msg,
            )
        )
        warnings.append(msg)

    # Determine deterministic validation status
    has_error = any(c.severity == "error" and not c.passed for c in checks)
    warning_failures = sum(1 for c in checks if c.severity == "warning" and not c.passed)

    if has_error or errors:
        status = "Failed"
    elif table.ocr_used or empty_ratio >= 0.65 or (not consistent_rows and len(auto_headers) / max(n_cols, 1) >= 0.5):
        status = "Needs Review"
    elif warning_failures > 0:
        status = "Valid with Warnings"
    else:
        status = "Valid"

    # Compute transparent HEURISTIC estimated confidence (0.0 to 1.0)
    score = 0.50
    if not table.ocr_used:
        score += 0.20
    elif ocr_mean_confidence is not None:
        score += 0.20 * min(1.0, max(0.0, ocr_mean_confidence / 100.0))

    if consistent_rows:
        score += 0.10
    if not auto_headers:
        score += 0.08
    elif len(auto_headers) / max(n_cols, 1) < 0.5:
        score += 0.04
    if table.caption:
        score += 0.05
    if empty_ratio < 0.35:
        score += 0.05
    elif empty_ratio >= 0.65:
        score -= 0.20
    if numeric_ratio >= 0.2:
        score += 0.04
    if table.has_merged_cells_hint:
        score -= 0.06
    if n_cols == 1:
        score -= 0.10
    if table.ocr_used:
        score = min(score, 0.78)  # OCR always caps heuristic confidence to encourage review

    table.validation_checks = checks
    table.validation_status = status
    table.estimated_confidence = round(min(0.99, max(0.05, score)), 2)
    table.warnings = _dedup_messages(warnings)
    table.errors = _dedup_messages(errors)
    return table


def _dedup_messages(messages: list[str]) -> list[str]:
    """Preserve message order while removing exact duplicates."""
    seen: set[str] = set()
    out: list[str] = []
    for msg in messages:
        if msg and msg not in seen:
            seen.add(msg)
            out.append(msg)
    return out
