# {SECTOR_NAME} — Presentation Source

> This file drives slide generation. Fill in every section below with verified numbers.
> The `/presentation` skill reads this file and builds `slides.md` from it.
> Any field marked `[PENDING]` becomes a placeholder slide; `[N/A]` skips the section.

## Meta

| Field | Value |
|-------|-------|
| Sector | {e.g., Information Technology} |
| GICS Code | {e.g., 45} |
| Branch | {e.g., it-sector-analysis} |
| Client | Orchid AI |
| Date | {presentation date} |
| Author | {name} |

## Dataset

| Field | Value |
|-------|-------|
| Total calls | |
| Firms (approx) | |
| Date range | |
| Train set | {years, call count} |
| Test set | {years, call count} |
| FinBERT coverage | {count/total, %} |
| CV method | Expanding-window / Rolling-window (5yr) |
| CV folds | {val years} |

## Sector Hypothesis

> Why might language features matter more in this sector than in the pooled S&P 500?

{1-3 sentences}

## Full S&P 500 Context

| Metric | Value |
|--------|-------|
| Total S&P 500 calls | 29,698 |
| Model A test Rank IC | +0.047 |
| Linguistic alpha (LM) | None |
| Linguistic alpha (FinBERT) | None |

## Model A — Controls Only

### Option 1 (CAR vs S&P 500)

| Metric | Value | Source |
|--------|-------|--------|
| Algorithm | | |
| Rank IC | | |
| OOS R² | | |
| MAE | | |
| Hit Rate | | |
| Hit Rate baseline | | |
| Features | 16 controls | |

### Option 2 (CAR vs Sector Index)

| Metric | Value | Source |
|--------|-------|--------|
| Algorithm | | |
| Rank IC | | |
| OOS R² | | |
| MAE | | |
| Hit Rate | | |
| Hit Rate baseline | | |

## Model B — LM Dictionary

### Option 1

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Model B (best LM strategy) | | | | |
| Model B* (all LM forced) | | | | |

### Option 2

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Model B (best LM strategy) | | | | |
| Model B* (all LM forced) | | | | |

### Finding

{Does LM help? One sentence.}

## Model B v2 — LM Interactions

### Option 1

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Best B v2 strategy | | | | |
| Meta-Ensemble | | | | |

### Option 2

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Best B v2 strategy | | | | |
| Meta-Ensemble | | | | |

### Finding

{One sentence.}

## Model C — FinBERT

### Option 1

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Model C (fwd sel) | | | | |
| Model C* (all forced) | | | | |
| FinBERT Ensemble | | | | |

Selected features (Opt 1): {list}

### Option 2

| Metric | Model A | Model C | Δ | Source |
|--------|---------|---------|---|--------|
| Rank IC | | | | |
| OOS R² | | | | |
| MAE | | | | |
| Hit Rate | | | | |

Selected features (Opt 2): {list}

### Forward Selection Path (best option)

| Step | Feature Added | CV Rank IC | Δ |
|------|--------------|-----------|---|
| Baseline (controls) | — | | |
| Step 1 | | | |
| Step 2 | | | |

### Finding

{One sentence.}

## Model C v2 — FinBERT Interactions

### Option 1

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Best C v2 strategy | | | | |
| Meta-Ensemble | | | | |

### Option 2

| Model | Algorithm | Rank IC | Δ vs A | Source |
|-------|-----------|---------|--------|--------|
| Best C v2 strategy | | | | |
| Meta-Ensemble | | | | |

### Finding

{One sentence.}

## Rolling Window Comparison (if available)

| Model | Option | Expanding IC | Rolling IC | Δ | Winner |
|-------|--------|-------------|-----------|---|--------|
| Model B | Opt 1 | | | | |
| Model B | Opt 2 | | | | |
| Model C | Opt 1 | | | | |
| Model C | Opt 2 | | | | |
| Model B v2 | Opt 1 | | | | |
| Model B v2 | Opt 2 | | | | |
| Model C v2 | Opt 1 | | | | |
| Model C v2 | Opt 2 | | | | |

### Finding

{Does rolling window improve results? One sentence.}

## Scoreboard

> Rank all models by test Rank IC for each option. Bold the winner.

### Option 1

| Rank | Model | Rank IC | Δ vs A |
|------|-------|---------|--------|
| 1 | | | |
| 2 | | | |
| ... | | | |

### Option 2

| Rank | Model | Rank IC | Δ vs A |
|------|-------|---------|--------|
| 1 | | | |
| 2 | | | |
| ... | | | |

## Design Choices vs Full S&P 500

| Choice | Full S&P 500 | This Sector |
|--------|-------------|-------------|
| Feature selection (A) | | |
| Best algorithm | | |
| Sector dummies | | |
| Target training | | |
| EA window | | |

## Limitations

{Bullet list of key caveats: test set size, effect size, benchmark sensitivity, etc.}

## Recommendations & Next Steps

{3-5 bullet points}
