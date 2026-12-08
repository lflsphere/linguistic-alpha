# linguistic-alpha — Consumer Discretionary Sector Analysis

Subsample analysis: do earnings-call language features predict post-call drift
for **Consumer Discretionary** (GICS 25) firms specifically?

This branch extends the full S&P 500 pipeline (`main`) to a single-sector test.
Data comes from WRDS: Capital IQ transcripts, CRSP, Compustat and I/B/E/S.

- Full S&P 500 pipeline and design: [`main` branch](../../tree/main)
- Original pipeline architecture: [docs/pipeline.md](docs/pipeline.md)
- Presentation: [slides](../../tree/presentation-it/presentation/slides.md)

## Finding

**Null result.** Under the corrected CV protocol, no model beats Model A significantly.
All confidence intervals for Δ vs A include zero. Initial gains from LM dictionary features
(B* Opt 2 +0.085) did not survive the proper holdout evaluation with time-series CV and purging.

## Dataset

| Property | Value |
|----------|-------|
| Universe | S&P 500 Consumer Discretionary firms (GICS sector code 25) |
| Period | 2010–2026 |
| Total calls | 3,902 |
| Train split | 2010–2023 (3,736 calls; 3,728 after 35-day purge) |
| Test split | 2024–2026 (166 calls, 52 firms) |
| Target | Cumulative Abnormal Return CAR[+2, +20] trading days |

### Two CAR Benchmark Options

| | Option 1 — Market Benchmark | Option 2 — CD Sector Benchmark |
|---|---|---|
| **Formula** | CAR = firm return − S&P 500 return | CAR = firm return − CD sector VW index |
| **What it isolates** | Total abnormal return vs. broad market | Firm-specific drift, net of sector-level moves |

## Corrected CV Protocol Results

All choices (feature selection, algorithm, strategy) made by train-only time-series CV with 35-day purge.
Holdout scored once — never used to select.

### Option 1 — CAR vs S&P 500

| Model | Selected on CV | Algo | CV Rank IC | Holdout Rank IC | p-value | 95% CI Δ vs A |
|-------|---------------|------|:----------:|:---------------:|:-------:|:-------------:|
| **A** (16 controls) | A | RandomForest | +0.011 | −0.088 | 0.26 | — |
| **B** (LM fwd sel.) | B forward selection | GradientBoosting | +0.043 | −0.020 | 0.80 | [−0.064, +0.186] |
| **B*** (all 9 LM) | B* all 9 LM | RandomForest | +0.026 | −0.074 | 0.34 | [−0.087, +0.107] |
| **C** (FinBERT fwd sel.) | C forward selection | GradientBoosting | +0.032 | −0.051 | 0.51 | [−0.082, +0.152] |
| **C*** (all 13 FinBERT) | C* all 13 FinBERT | GradientBoosting | +0.009 | −0.022 | 0.78 | [−0.053, +0.185] |

No model's confidence interval excludes zero. All holdout Rank ICs are negative.

### Option 2 — CAR vs CD Sector Index

| Model | Selected on CV | Algo | CV Rank IC | Holdout Rank IC | p-value | 95% CI Δ vs A |
|-------|---------------|------|:----------:|:---------------:|:-------:|:-------------:|
| **A** (16 controls) | A | Ridge_a10 | +0.017 | −0.002 | 0.98 | — |
| **B** (LM fwd sel.) | B forward selection | Ridge | +0.027 | +0.057 | 0.46 | [−0.018, +0.138] |
| **B*** (all 9 LM) | B* all 9 LM | RidgeCV | +0.016 | +0.090 | 0.25 | [+0.003, +0.182] |
| **C** (FinBERT fwd sel.) | C forward selection | Ridge_a10 | +0.045 | −0.040 | 0.61 | [−0.134, +0.056] |
| **C*** (all 13 FinBERT) | C* all 13 FinBERT | Ridge_a50 | +0.015 | −0.008 | 0.91 | [−0.101, +0.087] |

B* Option 2 shows a marginal CI barely excluding zero [+0.003, +0.182], but with p = 0.25 and no other supporting evidence, this is not a reliable signal.

## Earlier (Uncorrected) Model Results

These results used the original methodology (before the corrected CV protocol) and are retained for reference.
The corrected protocol above supersedes these.

### Model A — Financial Controls Only

- **Option 1** (S&P 500 bench): RidgeCV → Rank IC **−0.181**
- **Option 2** (CD sector bench): RidgeCV → Rank IC **−0.005**

### Model B — LM Dictionary Features

- **Option 1 best**: Combined Good Features, RidgeCV → Rank IC −0.137 (6 LM features selected: `tone_answers`, `hedging_prepared`, `tone_answers_chg`, `tone_gap`, `hedging_answers`, `uncertainty_answers`)
- **Option 2 best**: All Ling + RidgeCV → Rank IC +0.085 (all 9 LM features)

### Model C — FinBERT Features

- **Option 1 best**: FinBERT + LM Combined, GradientBoosting → Rank IC −0.010
- **Option 2 best**: FinBERT + LM Combined, GradientBoosting → Rank IC +0.097

## Key Findings

1. **Null result under corrected protocol** — No model significantly beats 16 financial controls. The initial B* result (+0.085 on Option 2) was an artifact of methodology, not a real signal.
2. **LM dictionary features** — 6 features selected (tone, hedging, changes) but confidence intervals all include zero on holdout.
3. **FinBERT features** — Forward selection chose features but holdout Rank IC is negative on both options.
4. **Contrast with IT** — The same methodology produces +37% improvement in IT (Model D). Consumer Discretionary earnings calls may contain less linguistically distinctive content.
5. **Option 2 marginally better** — Sector benchmark strips sector-level moves, but even here the signal is not significant.

## Feature Significance

Feature significance analysis is in [`cd_results/cd_feature_significance.json`](cd_results/cd_feature_significance.json).

Diagnostic plots are in [`cd_results/plots/`](cd_results/plots/):
- `eda_calls.png` — call distribution over time
- `eda_features.png` — feature distributions
- `eda_target.png` — CAR target distribution
- `feat_significance.png` — feature significance heatmap
- `res_cv_vs_holdout.png` — CV vs holdout comparison
- `res_delta.png` — delta vs Model A
- `res_folds.png` — fold-level results
- `res_protocols.png` — protocol comparison
- `res_rankic.png` — Rank IC comparison
- `best_vs_baseline_quintiles.png` — quintile sort comparison

## Scripts

| File | Description |
|------|-------------|
| [`cd_diagnostics.py`](cd_diagnostics.py) | Diagnostic analysis and visualization |
| [`cd_feature_significance.py`](cd_feature_significance.py) | Feature significance testing |
| [`cd_merge_finbert.py`](cd_merge_finbert.py) | Merge FinBERT features into CD dataset |
| [`cd_plots.py`](cd_plots.py) | Generate result plots |

## Results (committed in `cd_results/`)

| File | Description |
|------|-------------|
| `cd_cv_protocol_report.txt` | Corrected CV protocol — full report |
| `cd_cv_protocol_results.json` | Corrected CV protocol — machine-readable |
| `cd_model_a_option_1_s&p_500_bench_report.txt` | Model A results — Option 1 |
| `cd_model_a_option_2_cd_sector_bench_report.txt` | Model A results — Option 2 |
| `cd_model_b_improved_option_1_s&p_500_bench_report.txt` | Model B results — Option 1 |
| `cd_model_b_improved_option_2_cd_sector_bench_report.txt` | Model B results — Option 2 |
| `cd_model_c_option_1_s&p_500_bench_report.txt` | Model C results — Option 1 |
| `cd_model_c_option_2_cd_sector_bench_report.txt` | Model C results — Option 2 |
| `cd_diagnostics.json` | Diagnostic statistics |
| `cd_feature_significance.json` | Feature significance results |
| `feature_importance.json` | Feature importance rankings |
| `model_a_features_option_1_s&p_500_bench.json` | Model A feature list — Option 1 |
| `model_a_features_option_2_cd_sector_bench.json` | Model A feature list — Option 2 |

### Datasets (committed in `cd_results/`)

| File | Description |
|------|-------------|
| `model_table_opt1.parquet` | CD firms, CAR relative to S&P 500 |
| `model_table_opt2.parquet` | CD firms, CAR relative to CD sector VW index |
| `finbert_features.parquet` | FinBERT features (13 columns) |
| `finbert_features.csv` | FinBERT features (CSV format) |
