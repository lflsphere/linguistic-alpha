# PDF generation and validation

**Healthcare Sector PEAD Analysis** · December 2026

The editable companion `Healthcare_Linguistic_Alpha_Final_Report_Source.html` contains all text, tables, styling, equations, and inline vector graphics. It can be printed directly from Chromium to PDF. Use the document’s CSS page sizes, default scale, and background graphics, and turn off browser-supplied headers and footers. The verified build used Chromium’s headless `--print-to-pdf` and `--no-pdf-header-footer` switches. The layout uses 36 portrait and two landscape US Letter pages. The landscape pages hold the wide model-comparison tables.

## Inputs

- **Primary study** — `Healthcare_Linguistic_Alpha_Final_Report.md`, `experiment_manifest.json`, `execution_status.csv`, and `quantitative_validation.json`.
- **Results and inference** — `annual_rank_ic.csv`, `mean_annual_rank_ic.csv`, `quarterly_rank_ic.csv`, `paired_rank_ic_intervals.csv`, and `paired_quintile_intervals.csv`.
- **Selections and diagnostics** — `selection_stability.csv`, `selection_frequency.csv`, `combined_candidate_validation.csv`, `feature_significance.csv`, `feature_sign_stability.csv`, `quintile_car.csv`, and `quintile_spreads.csv`.
- **Methods and figures** — the saved benchmark coverage validation and financial and linguistic feature documentation. Seven existing vector figures were adapted to the reference palette. The coefficient heatmap was redrawn from the saved t-statistics to make its labels readable.
- **Reference documents** — the previous Healthcare Executive Summary supplied the cover, typography, navy and teal palette, shaded tables, and page design. The 22-page IT Sector PEAD Analysis supplied an example of model-by-model organization and explanatory depth. Its performance, fitted recipes, and investment conclusions were not used as Healthcare evidence.

## Release checks

- Reopened the delivered PDF and rendered all 38 pages. Reviewed each page for readability, section breaks, captions, equations, page numbers, and clipping. Confirmed 34 numbered tables, eight figures, and 14 working contents links.
- Matched all 32 full result rows to the original Markdown, and checked the consolidated matrix and headline numbers against the saved tables. Checked 100 annual quintile entries, 220 heatmap t-statistics, and all 20 Model D selections. The final PDF identifies the 2026 results as partial and includes no other training window or target horizon.
- S&P 500 Benchmark / Expanding / Model A has a saved mean IC of −0.06815118333152562. The report shows **−0.0682** at four decimals, matching the existing research Markdown.
- C* quintile point estimates are reported using the saved aggregates. A paired C* spread interval was unavailable in the completed diagnostics. No additional bootstrap or model fitting was performed.
- Checked visible text and metadata for anonymity, benchmark names, and the absence of an author field. The PDF embeds no raw transcripts or event-level prediction records. Its supporting-data references point to an internal sources page, with the research outputs kept in the local workspace.
- Rechecked SHA-256 for all 67 preexisting final-alignment files. All matched. The original Markdown, predictions, results, and figures remain unchanged. No models, cross-validation, or inference were rerun. No commit or push was made.
