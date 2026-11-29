# Results Source — IT Sector

Every number used in the slides must appear here with its source.
Cross-checked against JSON result files on `it-sector-analysis` branch on 2026-11-29.

## Dataset

| Fact | Value | Source |
|------|-------|--------|
| Total IT earnings calls | 4,156 | README §IT Dataset |
| IT firms (approx) | ~129 | README §IT Dataset |
| GICS code | 45 (point-in-time) | README §IT Dataset |
| Date range | 2010–2026 | README §IT Dataset |
| Train set | 2010–2023 (3,487 calls) | README §IT Dataset; JSON `train_end: 2023-12-31` |
| Test set | 2024–2026 (204 calls with realized CARs) | README §IT Dataset |
| Primary target | CAR[+2,+20] | README throughout |
| CV method | Expanding-window, 3 folds (val 2021/2022/2023) | README §IT Dataset |
| FinBERT coverage | 3,501/4,156 (84.2%) | `it_model_c_option_1_*_report.txt` line 5 |

## Full S&P 500 Baseline (context)

| Fact | Value | Source |
|------|-------|--------|
| Total S&P 500 calls | 29,698 | README §Dataset summary |
| Train/test | 2010–2021 / 2022–2024 | README §Dataset summary |
| Model A test Rank IC | +0.047 | README §Test results |
| Model B (rank filter) test Rank IC | +0.038 | README §Results at a glance |
| Model B** (fwd sel) test Rank IC | +0.047 (0 ling added) | README §Model B** |
| Model C (FinBERT fwd sel) test Rank IC | +0.047 (0 FinBERT added) | README §Model C |
| Finding | Neither LM nor FinBERT helps on full S&P 500 | README §Finding |

## IT Model A — Controls Only

### Option 1 (CAR vs S&P 500)

| Metric | Value | Source JSON |
|--------|-------|-------------|
| Algorithm | RidgeCV | `it_model_b_improved_option_1_*_results.json` → model_a.algo |
| Rank IC | +0.0725 | JSON: 0.072458 ✓ README rounds to +0.0725 |
| OOS R² | +0.0146 | JSON: 0.014582 ✓ |
| MAE | 0.0541 | JSON: 0.054055 ✓ |
| Hit Rate | 53.9% | JSON: 0.539216 ✓ |
| Hit Rate baseline | 55.6% | JSON: 0.555779 ✓ |
| Features | 16 controls (all, no selection) | JSON: 16 features listed ✓ |

### Option 2 (CAR vs IT Sector Index)

| Metric | Value | Source JSON |
|--------|-------|-------------|
| Algorithm | RidgeCV | `it_model_c_option_2_*_results.json` → model_a_baseline.algo |
| Rank IC | +0.0778 | JSON: 0.077759 ✓ README: +0.0778 |
| OOS R² | +0.0311 | JSON: 0.031129 ✓ |
| MAE | 0.0578 | JSON: 0.057827 ✓ |
| Hit Rate | 52.0% | JSON: 0.519608 ✓ (README rounds to 52.0%) |
| Hit Rate baseline | 53.6% | JSON: 0.535704 ✓ |

## IT Model B — LM Dictionary Features

### Option 1

| Model | Algorithm | Rank IC | Source |
|-------|-----------|---------|--------|
| Model B (Ensemble, 6 LM) | Ensemble | +0.0704 | JSON: model_b.metrics.rank_ic = 0.0704 ✓ |
| Model B* (all 9 LM forced) | RidgeCV | +0.0042 | JSON: model_b_star.metrics.rank_ic = 0.0042 ✓ |

### Option 2

| Model | Algorithm | Rank IC | Source |
|-------|-----------|---------|--------|
| Model B (Ensemble, LM) | Ensemble | +0.0712 | JSON ✓ |
| Model B* (all 9 LM forced) | RidgeCV | +0.0305 | JSON ✓ |

**Finding:** LM bag-of-words features do NOT improve over Model A in either option.

## IT Model C — FinBERT Features

### Option 1 (S&P 500 bench)

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Model C (fwd sel, 2 feats) | RidgeCV | +0.0719 | −0.0005 | JSON: 0.0719 ✓ |
| Model C* (all 13 forced) | RidgeCV | +0.0565 | −0.0160 | JSON: 0.0565 ✓ |
| FinBERT Ensemble (11) | Ensemble | +0.0400 | −0.0325 | JSON ✓ |
| FinBERT + LM Combined | GBM | +0.0136 | −0.0589 | JSON ✓ |

Selected features (Opt 1): `fb_sent_prepared`, `fb_sent_answers`

### Option 2 (IT sector bench) — BEST MODEL

| Metric | Model A | Model C | Δ | Source |
|--------|---------|---------|---|--------|
| **Rank IC** | +0.0778 | **+0.0846** | +0.0068 (+9%) | JSON ✓ |
| OOS R² | +0.0311 | **+0.0324** | +0.0013 | JSON ✓ |
| MAE | 0.0578 | **0.0578** | 0.0000 | JSON ✓ |
| Hit Rate | 52.0% | **54.9%** | +2.9pp | JSON: 0.549 ✓ |

Selected features (Opt 2): `fb_neg_pct_answers`, `fb_n_sent_prepared`

**Forward selection path (Opt 2):**
- Baseline (16 controls): CV Rank IC = +0.0004
- Step 1: +fb_neg_pct_answers → CV = +0.0037
- Step 2: +fb_n_sent_prepared → CV = +0.0089 (STOP)

## IT Design Choices vs Full S&P 500

| Choice | Full S&P 500 | IT Sector |
|--------|-------------|-----------|
| Feature selection (A) | 3-method ensemble → 12/18 | All 16 controls, no selection |
| Best algorithm | GradientBoosting | Ridge/ElasticNet |
| Sector dummies | Yes (11 sectors) | No (single sector) |
| Target training | Standard | Ranked (rankdata) |
| EA window | CAR[0,+1] | CAR[−1,+1] with 4pm ET day0 cutoff |

## Key Cross-Pipeline Findings (from README)

1. LM dictionary features don't help in either universe
2. FinBERT shows modest improvement within IT (Option 2 only): +0.0068 Rank IC
3. Linear models beat trees on the smaller IT sample (~3,500 train obs)
4. The sector benchmark (Option 2) isolates stronger signal

## Numbers NOT yet verified / pending

- Model B v2 results (LM interactions, on `main` branch — newer than IT branch)
- Model C v2 results (FinBERT interactions, on `main` branch)
- Rolling window CV results (running on VM now)
- Within-IT breakdown by industry group (software, semis, hardware) — NOT in README
