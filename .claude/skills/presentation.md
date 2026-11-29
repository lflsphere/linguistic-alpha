---
name: presentation
description: Build Slidev presentation slides for a sector's PEAD results. Reads a filled-in sector source markdown file and generates slides.md from it.
---

# Presentation Skill — Sector PEAD Results

## How it works

Each sector gets a **source markdown file** (`presentation/sources/{sector}.md`) that contains every number, finding, and context needed for the slides. The skill reads this file and generates `presentation/slides.md` from it. No number appears in slides unless it's in the source file.

**Template:** `presentation/templates/sector_source_template.md`

## Setup
- Slidev is installed in `presentation/` with Times New Roman styling
- Branch: `presentation-it`
- Preview: `cd presentation && npm run dev` → http://localhost:3030
- Export: `npm run export-pdf` or `npm run export-pptx`

## Workflow

### Step 1: Create the sector source file

Copy the template and fill it in:

```
cp presentation/templates/sector_source_template.md presentation/sources/{sector}.md
```

Fill every table from the sector's README and JSON result files:
- `git show {branch}:README.md` — read without switching branches
- Cross-check every number against JSON/CSV files on that branch
- Flag mismatches with `[CHECK: …]`
- Mark unavailable data as `[PENDING]` or `[N/A]`

### Step 2: Show source file to user

Present `presentation/sources/{sector}.md` and wait for OK before building slides.

### Step 3: Build slides from source file

Read the filled source file and generate `presentation/slides.md`:

- Every number comes from the source file — never from memory or the README directly
- `[PENDING]` entries become placeholder slides with the pending label
- `[N/A]` sections are skipped entirely
- The slide outline below determines structure; the source file determines content

### Step 4: Export

```bash
cd presentation && npm run export-pdf
```

## Style rules (every slide)
- Font: Times New Roman everywhere (titles, body, tables, captions, chart labels)
- Black text on white; light-gray table borders; one accent color (dark navy `#1a2744`) for key numbers
- 16:9; slide numbers in footer
- Each slide title is a **full-sentence takeaway** stating the result
- One main message per slide: one chart OR one table, plus at most 4 short bullets
- Details go in speaker notes (`<!-- notes -->`)
- Spell out abbreviations on first use
- Report numbers exactly as the source file gives them (same rounding), with units

## Content rules
- NEVER invent or estimate a number
- Every number must trace to a row in the source file
- State results honestly: if language does NOT help, the title says so
- **ALL diagrams must use Mermaid** (`\`\`\`mermaid` blocks) — no ASCII art, no inline SVG, no images for diagrams. Slidev renders Mermaid natively.
- Charts: reuse figures from result files if they exist (copy to `presentation/public/figures/`); otherwise write Python scripts in `presentation/scripts/` to regenerate
- Times New Roman on charts, black/gray, labeled axes with units
- No tradability/backtest section

## Slide outline (adapt per sector — read from source file sections)

1. **Title** — from `Meta` section: sector name, client, date
2. **Executive summary** — from `Scoreboard`: best model, key Δ, 3-4 numbers
3. **What we tested** — standard: CAR[+2,+20], Model A vs B/C
4. **Why this sector** — from `Sector Hypothesis`
5. **Data sources** — standard: CRSP, Compustat, I/B/E/S, Capital IQ via WRDS
6. **Pipeline diagram** — standard Mermaid: pull → link → features → model
7. **Linking datasets** — standard: CIQ → Compustat → CRSP → I/B/E/S
8. **Sample** — from `Dataset`: calls, firms, years, bias controls
9. **Target and controls** — standard: Day 0 rule, CAR formula, 16 controls
10. **Transcript features** — standard: prepared vs Q&A, LM vs FinBERT
11. **Linguistic features** — standard: LM dictionary (9) + FinBERT (13)
12. **Modeling approach** — from `Dataset.CV method`: expanding/rolling, forward selection
13. **LM results** — from `Model B` + `Model B v2`: table, finding
14. **FinBERT results** — from `Model C` + `Model C v2`: table, finding, selected features
15. **Best model detail** — from `Model C/C v2` best option: forward selection path
16. **Rolling window comparison** — from `Rolling Window Comparison` (skip if N/A)
17. **Model hierarchy diagram** — from `Scoreboard`: Mermaid flow A → B → C
18. **Limitations** — from `Limitations`
19. **Recommendations** — from `Recommendations & Next Steps`
20. **Appendix: metrics** — standard definitions table
21. **Appendix: full results** — from all Model sections: complete table both options
22. **Appendix: design choices** — from `Design Choices vs Full S&P 500`
23. **Appendix: controls** — standard: 16 control features table

## Key metrics to always report
- **Rank IC** (primary): Spearman rank correlation of predictions vs actual CAR
- **OOS R²**: Campbell-Thompson baseline (ŷ=0), Platt-calibrated
- **MAE**: Mean absolute error of calibrated predictions
- **Hit Rate**: Direction accuracy vs majority-sign baseline
- **Q5-Q1 Spread**: Top quintile minus bottom quintile mean CAR

## File structure

```
presentation/
├── package.json          # Slidev scripts (dev, build, export-pdf, export-pptx)
├── style.css             # Times New Roman, navy accent, table styles
├── slides.md             # Generated slides (output — built from source file)
├── .gitignore            # node_modules, dist, exports, .slidev
├── templates/
│   └── sector_source_template.md   # Empty template to copy per sector
├── sources/
│   └── {sector}.md       # Filled source file per sector (input)
├── public/
│   └── figures/          # Charts and images referenced by slides
└── scripts/              # Python scripts to regenerate charts from result data
```
