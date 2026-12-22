# Sample PDFs

## Included Sample Paper

- **`sample_civil_engineering_paper.pdf`**  
  A synthetic, legally reusable (public domain / CC0) 4-page Civil Engineering research paper created specifically for verifying ResearchTable AI. It includes:
  - **Page 1 — Table 1:** Bordered grid table with physical material properties, units, trailing decimals (`340.0`), percentages (`0.20%`), and intentional empty cells.
  - **Page 2 — Table 2:** Academic *booktabs* table (horizontal rules only, no vertical borders) with negative shrinkage values (`-0.042%`), scientific notation (`1.45E-12`), and an empty cell (`FA-40` compressive strength).
  - **Pages 3–4 — Table 3 & Table 3 (continued):** A multi-page bordered table split across two consecutive pages to verify continuation merging.
  - Body prose paragraphs on every page to verify that unrelated text is excluded.

## Testing With Your Own Research Papers

To test with real academic PDFs (e.g. from IEEE, Springer, ScienceDirect, ASCE, arXiv):

1. Launch the app (`streamlit run app.py`).
2. Upload any single PDF (digital or scanned) through the drag-and-drop uploader.
3. Click **Process PDF & Extract Tables**.
4. Use the **Verify Against Original PDF Page** expander under each extracted table to compare rows, columns, and numbers against the source page.

> **Tip:** Open-access PDFs from [arXiv.org](https://arxiv.org) or [DOAJ](https://doaj.org) are great legal sources for additional real-world testing.
