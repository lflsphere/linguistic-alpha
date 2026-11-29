---
name: presentation
description: Build Slidev client presentation slides for a sector's PEAD results. Reads the sector's README and result files, cross-checks numbers, writes RESULTS_SOURCE.md, then builds slides.md.
---

# Presentation Skill — Sector PEAD Results

## Setup (already done)
- Slidev is installed in `presentation/` with Times New Roman styling
- Branch: `presentation-it` (created from `it-sector-analysis`)
- Preview: `cd presentation && npm run dev` → http://localhost:3030
- Export: `npm run export-pdf` or `npm run export-pptx`

## Style rules (every slide)
- Font: Times New Roman everywhere (titles, body, tables, captions, chart labels)
- Black text on white; light-gray table borders; one accent color (dark navy `#1a2744`) for key numbers
- 16:9; slide numbers in footer
- Each slide title is a **full-sentence takeaway** stating the result
- One main message per slide: one chart OR one table, plus at most 4 short bullets
- Details go in speaker notes (`<!-- notes -->`)
- Spell out abbreviations on first use
- Report numbers exactly as README/results files give them (same rounding), with units

## Content rules
- NEVER invent or estimate a number. Every number must appear in RESULTS_SOURCE.md
- Anything missing gets `[RESULT PENDING: <what>]`, listed in `presentation/TODO.md`
- State results honestly: if language does NOT help, the title says so
- Charts: reuse figures from result files if they exist (copy to `presentation/public/figures/`); otherwise write Python scripts in `presentation/scripts/` to regenerate from result files
- Times New Roman on charts, black/gray, labeled axes with units
- No tradability/backtest section

## To build slides for a sector

1. **Find the sector branch** and read its README without switching: `git show <branch>:README.md`
2. **Write `presentation/RESULTS_SOURCE.md`** listing every number to use: the value, what it means, the sample/period, and the README section it came from
3. **Cross-check** each number against JSON/CSV result files on that branch. Flag mismatches with `[CHECK: …]`
4. **Show RESULTS_SOURCE.md** to the user and wait for OK
5. **Build slides** in `presentation/slides.md` following the slide outline below
6. **Export PDF**: `npm run export-pdf`

## Slide outline (adapt per sector)

1. Title slide: "Linguistic Alpha from Earnings Calls: {Sector}", client, date
2. Executive summary: main answer in 3-4 key numbers
3. What we tested: predict CAR[+2,+20]; Model A (controls) vs Model B/C (+ language)
4. Why this sector: sector-specific hypothesis
5. Data sources: CRSP, Compustat, I/B/E/S, Capital IQ transcripts via WRDS
6. Pipeline diagram (Mermaid): pull → link → features → model
7. Linking datasets: CIQ → Compustat → CRSP → I/B/E/S
8. Sample and bias controls: calls/companies/years, PIT membership, train/test split
9. Target and controls: Day 0 rule, CAR formula, control variables
10. Transcript to features: sections, speaker roles, example
11. Linguistic features: what was tested (LM dictionary, FinBERT)
12. Modeling approach: expanding-window CV, forward selection, ranked target
13. Results: Model A vs B vs C with Rank IC, OOS R², Hit Rate
14. Best model details: selected features, forward selection path
15. Limitations: sample size, language adaptation, effect decay
16. Recommendation and next steps
17. Appendix: definitions, data dictionary, full per-feature results

## Key metrics to always report
- **Rank IC** (primary): Spearman rank correlation of predictions vs actual CAR
- **OOS R²**: Campbell-Thompson baseline (ŷ=0), Platt-calibrated
- **MAE**: Mean absolute error of calibrated predictions
- **Hit Rate**: Direction accuracy vs majority-sign baseline
- **Q5-Q1 Spread**: Top quintile minus bottom quintile mean CAR
