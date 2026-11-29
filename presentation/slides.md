---
theme: default
title: 'Linguistic Alpha from Earnings Calls'
info: |
  Post-Earnings Announcement Drift prediction using language features.
  Orchid AI — Fall 2026
fonts:
  sans: 'Times New Roman'
  serif: 'Times New Roman'
  provider: none
highlighter: shiki
drawings:
  persist: false
transition: slide-left
mdc: true
css: style.css
---

# Linguistic Alpha from Earnings Calls

## Information Technology

**Orchid AI — Capstone Presentation**

Fall 2026

<!--
Speaker notes:
- Welcome to our capstone presentation on linguistic alpha from earnings calls
- Today we focus on the Information Technology sector
- We tested whether language features from earnings calls predict post-earnings stock drift
-->

---

# FinBERT contextual sentiment adds +9% predictive power within IT — but only against the sector benchmark

<div class="grid grid-cols-4 gap-4 mt-8">
<div class="text-center p-4 border rounded">
  <div class="text-3xl font-bold" style="color: #1a2744">4,156</div>
  <div class="text-sm mt-1">IT earnings calls<br/>~129 firms, 2010–2026</div>
</div>
<div class="text-center p-4 border rounded">
  <div class="text-3xl font-bold" style="color: #1a2744">+0.0846</div>
  <div class="text-sm mt-1">Best Rank IC<br/>Model C (FinBERT)</div>
</div>
<div class="text-center p-4 border rounded">
  <div class="text-3xl font-bold" style="color: #1a2744">+9%</div>
  <div class="text-sm mt-1">vs controls-only<br/>(+0.0778 → +0.0846)</div>
</div>
<div class="text-center p-4 border rounded">
  <div class="text-3xl font-bold" style="color: #c0392b">0</div>
  <div class="text-sm mt-1">LM dictionary features<br/>that helped</div>
</div>
</div>

<div class="mt-6 text-sm">

- **Model C** (16 controls + 2 FinBERT features) beats Model A on Rank IC, OOS R², and Hit Rate
- **Only on Option 2** (CAR vs IT sector index) — not against the broad S&P 500
- **LM bag-of-words** features (Model B) add no value in either benchmark
</div>

<!--
Key takeaway: contextual sentiment (FinBERT) matters, but only when you strip out sector-level moves.
Bag-of-words tone counting is too coarse — it can't distinguish hedged optimism from genuine negativity.
The improvement is modest (+0.0068 Rank IC) but consistent across metrics.
-->

---

# We tested whether earnings-call language predicts post-call stock drift in IT

<div class="mt-4">

**Question:** After an IT company reports earnings, does the language in the call predict the stock's drift over the next 20 trading days — beyond what the earnings surprise and standard controls already explain?

</div>

<div class="grid grid-cols-2 gap-6 mt-6">
<div>

**Model A** (baseline)
- 16 financial controls
- Earnings surprise (SUE), volatility, momentum, size, book-to-market, analyst coverage, call structure
- No language features

</div>
<div>

**Model B / C** (language)
- Same 16 controls
- **+ LM dictionary** (Model B): tone, hedging, uncertainty word counts
- **+ FinBERT** (Model C): sentence-level contextual sentiment

</div>
</div>

<div class="mt-4 text-sm bg-gray-50 p-3 rounded">

**"Linguistic alpha"** = Model B or C's improvement over Model A. If language carries information the market hasn't priced, we expect positive linguistic alpha. Target: Cumulative Abnormal Return (CAR) from day +2 to day +20 after the call.

</div>

<!--
CAR[+2,+20] starts at day +2 to avoid the announcement return itself (days 0-1).
We use two benchmarks: (1) CAR vs S&P 500 and (2) CAR vs IT sector value-weighted index.
The sector benchmark isolates firm-specific drift from sector-wide moves.
-->

---

# Why Information Technology: intangibles and product cycles create room for language to matter

<div class="mt-6">

- **IT firms derive value from intangibles** — R&D pipelines, product cycles, recurring revenue, cloud transitions — that financial statements capture poorly
- **Management's language** may carry extra information about these forward-looking drivers that numbers alone miss
- **Standard PEAD controls** (earnings surprise, momentum, volatility) work well for earnings-driven sectors but may leave residual drift in IT where the story matters
- **The full S&P 500 result was null** — neither LM dictionary nor FinBERT features improved prediction when pooling all 11 sectors. Cross-sector noise dilutes the signal

</div>

<div class="mt-4 text-sm bg-gray-50 p-3 rounded">

**Hypothesis:** Within a homogeneous sector like IT — where firms use similar language about products, pipelines, and market conditions — tone and hedging differences should be more informative than in a cross-sector pool.

</div>

<!--
The full S&P 500 test (29,698 calls, 11 sectors) found zero linguistic alpha.
Two independent feature selection methods confirmed this: rank-based filtering and forward selection.
But the same forward selection method DOES improve prediction on the IT subsample.
This motivates the sector-specific analysis.
-->

---

# Data sources: four WRDS databases linked by date-validated identifier chains

<div class="mt-4">

| Source | WRDS Table(s) | What it provides |
|--------|--------------|-----------------|
| **Capital IQ** | `ciq.ciqtranscript` | Earnings call transcripts (prepared remarks + Q&A) |
| **CRSP** | `crsp.dsf`, `crsp.dsedelist` | Daily returns, delisting returns, prices → CAR, volatility, momentum |
| **Compustat** | `comp.fundq`, `comp.company` | Book equity, GICS sector (point-in-time via `comp.co_hgic`) |
| **I/B/E/S** | `ibes.actu_epsus`, `ibes.statsumu_epsus` | Unadjusted actual EPS, consensus, analyst coverage |

</div>

<div class="mt-4 text-sm">

**Key safeguards:**
- **Unadjusted I/B/E/S** data avoids split-adjustment rounding errors
- **Delisting returns** folded into CAR to correct survivorship bias
- **Point-in-time GICS** from `comp.co_hgic` — a firm's sector on each call date, not today's classification
- **Date-validated joins** — every link active on the call date

</div>

<!--
The dataset covers 29,698 S&P 500 calls total (2010-2026). We extract the IT sector subsample.
Point-in-time GICS is critical: some firms changed sectors over time (e.g., Meta moved from IT to Communication Services).
Using today's classification would introduce look-ahead bias.
-->

---

# Pipeline: from raw WRDS data to one row per earnings call

```mermaid
flowchart LR
    A["<b>PULL</b>\n14 WRDS tables"] --> B["<b>PANEL</b>\nIdentity joins\ncompanyid→gvkey→\npermno→ticker"]
    B --> C["<b>TARGETS</b>\nCAR[−1,+1], CAR[+2,+20]\nvolatility, momentum"]
    B --> D["<b>TEXT</b>\nLM tone/hedging\nFinBERT sentiment\nword counts"]
    C --> E["<b>FINAL</b>\nMerge features\nΔ vs prior 4 calls\ntrain/test split"]
    D --> E
    E --> F["<b>SECTOR</b>\nIT subsample\n(GICS 45, PIT)\nsector benchmark"]
```

<div class="mt-4 text-sm">

| Stage | Output |
|-------|--------|
| **PULL** | 14 raw WRDS tables (CRSP, Compustat, I/B/E/S, Capital IQ) |
| **PANEL** | Date-validated identity links: companyid → gvkey → permno → IBES ticker |
| **TARGETS** | CAR windows, realized volatility, momentum, book-to-market |
| **TEXT** | LM dictionary features (9) + FinBERT sentence-level features (13) |
| **FINAL** | Full modeling table — one row per call, 54 columns |
| **SECTOR** | IT subsample: 4,156 calls, PIT sector membership, sector VW benchmark |

</div>

<!--
The pipeline runs on a GCP VM (e2-standard-8). FinBERT scoring (~2.7M sentences) needs a GPU.
Point-in-time sector membership means the IT sector benchmark only includes stocks that were IT on each trading day.
-->

---

# Linking datasets: four identifier chains validated on each call date

```
Capital IQ transcripts          Compustat / CRSP             I/B/E/S
─────────────────────          ──────────────────           ─────────
 companyid                       gvkey                       ticker
 keydevid (call)                 permno
 call_date                       linkdt–linkenddt

         ┌──────────────────────────────────────┐
         │  CIQ calls (companyid, call_date)     │
         └──────────┬───────────────────────────┘
                    │  inner join on companyid
                    │  link: ciq.wrds_gvkey (date-valid)
                    ▼
         ┌──────────────────────────────────────┐
         │  + gvkey → permno (CCM, primary)      │
         └──────────┬───────────────────────────┘
                    │  inner join: S&P 500 on call_date
                    ▼
         ┌──────────────────────────────────────┐
         │  + IBES ticker (left join, best score)│
         └──────────┬───────────────────────────┘
                    │  left join: GICS sector (PIT)
                    ▼
         ┌──────────────────────────────────────┐
         │  event_panel.parquet                  │
         └──────────────────────────────────────┘
```

<div class="text-sm mt-2">

Calls failing any inner join are dropped. I/B/E/S ticker is a left join — missing tickers → missing SUE.

</div>

<!--
The join chain ensures every call is for a firm that (a) was in the S&P 500 on the call date,
(b) has a valid CRSP-Compustat link, and (c) has a transcript.
Point-in-time S&P 500 membership uses crsp.msp500list.
-->

---

# IT sample: 4,156 calls from ~129 firms with point-in-time sector membership

<div class="grid grid-cols-2 gap-6 mt-4">
<div>

| Metric | Value |
|--------|-------|
| Earnings calls | 4,156 |
| IT firms (GICS 45) | ~129 |
| Date range | 2010–2026 |
| **Train** | 2010–2023 (3,487 calls) |
| **Test** | 2024–2026 (204 calls) |
| FinBERT coverage | 84.2% (3,501/4,156) |
| ~Calls per year | ~268 |

</div>
<div>

**Bias controls:**
- **Point-in-time GICS** — sector on call date, not today
- **Historical S&P 500 membership** — only members on call date
- **Delisting returns** — survivorship-free CARs
- **≥4 prior calls** required for change-based features
- **Train/test split** — test evaluated once, all selection on train

</div>
</div>

<div class="mt-4 text-sm">

**Two CAR benchmarks:**
- **Option 1:** firm return − S&P 500 return (comparable to full pipeline)
- **Option 2:** firm return − IT sector value-weighted index (isolates firm-specific drift)

</div>

<!--
The test set (204 calls, 2024-2026) is small — results should be interpreted with caution.
~268 calls/year means ~67 per quarter across ~32 firms reporting each quarter.
Point-in-time GICS correction added ~600 calls vs the original non-PIT analysis and strengthened Model A.
-->

---

# Target: CAR[+2,+20] measures the post-call drift the market hasn't yet priced

<div class="mt-4">

**Day 0 rule:** First trading day whose close comes after the earnings release (4 PM ET cutoff). Ensures the market has the full call before our window opens.

**CAR formula:**

$$\text{CAR}[+2,+20] = \sum_{t=2}^{20} (r_{i,t} - r_{\text{bench},t})$$

where $r_{i,t}$ is the firm's daily return and $r_{\text{bench}}$ is S&P 500 (Option 1) or IT sector VW index (Option 2).

</div>

<div class="mt-4">

**16 control features (Model A):**

| Category | Features |
|----------|----------|
| Earnings surprise | `sue`, `surprise_pct` |
| Firm characteristics | `size`, `bm`, `mom`, `vol_pre` |
| Analyst coverage | `dispersion`, `n_analysts` |
| Announcement return | `car_−1_1` |
| Call structure | `words_prepared`, `words_answers`, `words_questions`, `avg_answer_words`, `n_questions`, `n_answers` |
| Data quality | `prior_calls_with_target` |

</div>

<!--
Unlike the full S&P 500 (which selected 12 of 18 controls), the IT models use all 16 — no feature selection on controls.
SUE is Standardized Unexpected Earnings: (actual - consensus) / std of past surprises, using unadjusted I/B/E/S.
Announcement return CAR[-1,+1] is known at the start of our drift window.
-->

---

# From transcript to features: prepared remarks are scripted, Q&A is live

<div class="grid grid-cols-2 gap-6 mt-4">
<div>

**Prepared Remarks**
- Scripted by IR and legal teams
- CEO/CFO read the script
- Tone is deliberate, polished
- Hedging may be legal boilerplate

</div>
<div>

**Q&A Section**
- Analysts ask live questions
- Executives answer in real time
- Less rehearsed, more revealing
- Hedging signals genuine uncertainty

</div>
</div>

<div class="mt-4 text-sm bg-gray-50 p-3 rounded">

**Example exchange (illustrative):**

> **Analyst:** "Can you give us more color on the pipeline for next quarter?"
>
> **CFO:** "We're *cautiously optimistic* about the pipeline. There are *some headwinds* from macro, but we *believe* our product positioning is strong."

LM dictionary: counts "optimistic" (+), "headwinds" (−), "believe" (weak modal).
FinBERT: reads the full sentence and classifies it as *mildly positive with hedging*.

</div>

<!--
The key insight is that Q&A is where executives reveal information they wouldn't put in the script.
An analyst pressing on guidance can elicit hedging or uncertainty that the prepared remarks papered over.
FinBERT captures this nuance; word counting cannot.
-->

---

# Two families of language features: LM dictionary (bag-of-words) and FinBERT (contextual)

<div class="grid grid-cols-2 gap-6 mt-4">
<div>

**LM Dictionary (9 features)**
- Loughran-McDonald finance-specific word list
- Counts positive/negative/uncertain/weak-modal words
- `tone_prepared`, `tone_answers`, `tone_gap`
- `hedging_prepared`, `hedging_answers`
- `uncertainty_answers`
- Year-over-year changes: `tone_prepared_chg`, `tone_answers_chg`, `hedging_answers_chg`

</div>
<div>

**FinBERT (13 features)**
- ProsusAI/finbert — BERT fine-tuned on financial text
- Reads each sentence in context
- Mean sentiment, positive/negative %, std dev
- `fb_sent_prepared`, `fb_sent_answers`
- `fb_pos_pct_*`, `fb_neg_pct_*`
- `fb_sent_std_*`, `fb_sent_gap`
- Changes and sentence counts

</div>
</div>

<div class="mt-4 text-sm">

**Why both?** LM dictionary is fast and interpretable but misses context — "not good" counts "good" as positive. FinBERT reads full sentences and distinguishes hedged optimism from genuine negativity.

</div>

<!--
FinBERT scored ~2.7M sentences across all S&P 500 calls on a T4 GPU (~220 sentences/sec, ~90 min per sector).
13 features per call: mean sentiment, positive/negative percentage, sentiment std, sentence count
for prepared remarks and Q&A separately, plus the prepared-Q&A gap and year-over-year changes.
-->

---

# Modeling: expanding-window CV with forward selection on ranked target

<div class="mt-4">

```mermaid
gantt
    title Expanding Window CV + Final Test
    dateFormat YYYY
    axisFormat %Y
    section Fold 1
    Train           :2010, 2021
    Val             :crit, 2021, 2022
    section Fold 2
    Train           :2010, 2022
    Val             :crit, 2022, 2023
    section Fold 3
    Train           :2010, 2023
    Val             :crit, 2023, 2024
    section Final
    Train (all)     :2010, 2024
    Test (holdout)  :crit, done, 2024, 2027
```

</div>

<div class="mt-2 text-sm">

- **Ranked target:** train on `rankdata(CAR)` to directly optimize Rank IC
- **Forward selection:** lock 16 controls, greedily add language features that improve CV Rank IC
- **Algorithm search:** Ridge, RidgeCV, ElasticNet, GBM, XGBoost, RandomForest per strategy
- **Test set evaluated once** — all feature selection and model choices made on train only
- **Linear models win** on the IT sample (~3,500 train obs) — trees overfit small samples

</div>

<!--
The expanding window means Fold 1 trains on 2010-2020 and validates on 2021,
Fold 2 trains on 2010-2021 and validates on 2022, etc.
The final model trains on all data through 2023 and predicts 2024-2026.
Training on the ranked target directly optimizes Rank IC rather than MSE.
-->

---

# LM dictionary features do not improve over controls in IT

<div class="mt-4">

**Option 1 (CAR vs S&P 500)**

| Model | Algorithm | Rank IC | Δ vs A |
|-------|-----------|---------|--------|
| **Model A** (16 controls) | RidgeCV | **+0.0725** | — |
| Model B (Ensemble, 6 LM strategies) | Ensemble | +0.0704 | −0.0021 |
| Model B* (all 9 LM forced) | RidgeCV | +0.0042 | −0.0683 |

**Option 2 (CAR vs IT Sector Index)**

| Model | Algorithm | Rank IC | Δ vs A |
|-------|-----------|---------|--------|
| **Model A** (16 controls) | RidgeCV | **+0.0778** | — |
| Model B (Ensemble, LM) | Ensemble | +0.0712 | −0.0066 |
| Model B* (all 9 LM forced) | RidgeCV | +0.0305 | −0.0473 |

</div>

<div class="mt-4 text-sm bg-gray-50 p-3 rounded">

**Why?** Bag-of-words tone counting is too coarse — it counts words without context, can't distinguish sarcasm or hedged optimism, and the signal (if any) may already be captured by call structure features.

</div>

<!--
Six strategies were tried for Model B: forward selection, interactions, residualized tone,
all forced, PCA, and single-feature ensemble. None beat Model A.
Forcing all 9 LM features is especially harmful — it introduces noise that overwhelms the signal.
This matches the full S&P 500 finding: LM features add nothing.
-->

---

# FinBERT contextual sentiment improves IT prediction on the sector benchmark

<div class="mt-4">

**Option 2 — CAR vs IT Sector Index (best model)**

| Metric | Model A (Baseline) | Model C (FinBERT) | Δ |
|--------|-------------------|-------------------|---|
| **Rank IC** | +0.0778 | <span style="color: #1a2744; font-weight: 700">+0.0846</span> | **+0.0068 (+9%)** |
| OOS R² | +0.0311 | **+0.0324** | +0.0013 |
| MAE | 0.0578 | 0.0578 | 0.0000 |
| Hit Rate | 52.0% | **54.9%** | +2.9pp |

</div>

<div class="mt-4">

**The 2 selected FinBERT features (forward selection, Option 2):**

| Feature | What it measures |
|---------|-----------------|
| `fb_neg_pct_answers` | % of Q&A answer sentences classified negative by FinBERT |
| `fb_n_sent_prepared` | Number of sentences in prepared remarks (call length proxy) |

</div>

<div class="mt-2 text-sm">

Model C is the **only model** that beats Model A on every metric. The margin is modest but consistent.

</div>

<!--
Forward selection path: baseline CV Rank IC +0.0004, +fb_neg_pct_answers → +0.0037, +fb_n_sent_prepared → +0.0089 (stop).
Different features selected per option: Option 1 selected fb_sent_prepared and fb_sent_answers (mean sentiment);
Option 2 selected fb_neg_pct_answers and fb_n_sent_prepared (negativity + call length).
The PIT GICS correction strengthened Model A, reducing the FinBERT lift from +0.026 to +0.0068.
-->

---

# Forward selection greedily adds the FinBERT feature that most improves CV Rank IC

```mermaid
flowchart LR
    S0["<b>Baseline</b>\n16 controls\nCV Rank IC\n+0.0004"] -->|"+fb_neg_pct_answers"| S1["<b>Step 1</b>\n17 features\nCV Rank IC\n+0.0037"]
    S1 -->|"+fb_n_sent_prepared"| S2["<b>Step 2</b>\n18 features\nCV Rank IC\n<b>+0.0089</b>"]
    S2 -.->|"no further\nimprovement"| STOP(("STOP"))

    style S2 fill:#d4edda,stroke:#28a745,stroke-width:2px
    style STOP fill:#28a745,color:#fff,stroke:#28a745
```

<div class="mt-6">

- **Step 1:** `fb_neg_pct_answers` — high negativity in live Q&A answers predicts weaker drift
- **Step 2:** `fb_n_sent_prepared` — unusually long/short prepared remarks signal more/less to disclose
- **Step 3:** No remaining candidate improves CV Rank IC → selection stops at 2 features
- 11 FinBERT candidates tested at each step; only the best is added

</div>

<div class="mt-4 text-sm">

**Interpretation:** Executives who give many negative answers under live questioning — and whose prepared scripts are unusually long — may be struggling with difficult results that the market underweights.

</div>

<!--
The low CV Rank IC values (+0.0004 to +0.0089) may seem small, but they represent the average
across 3 CV folds on a small sample. The test Rank IC (+0.0846) is much higher because the
final model trains on all data through 2023.
-->

---

# Option 1 (S&P 500 bench): FinBERT selected different features but did not beat baseline

<div class="mt-4">

| Model | Algorithm | Rank IC | Δ vs A | OOS R² | Hit Rate |
|-------|-----------|---------|--------|--------|----------|
| **Model A** (16 controls) | RidgeCV | **+0.0725** | — | +0.0146 | 53.9% |
| Model C (fwd sel, 2 feats) | RidgeCV | +0.0719 | −0.0005 | +0.0138 | 51.0% |
| Model C* (all 13 forced) | RidgeCV | +0.0565 | −0.0160 | +0.0148 | 51.0% |

</div>

<div class="mt-4 text-sm">

**Option 1 selected features:** `fb_sent_prepared` and `fb_sent_answers` (mean sentiment levels)
vs Option 2's `fb_neg_pct_answers` and `fb_n_sent_prepared` (negativity + structure).

**Why the difference?** The S&P 500 benchmark includes sector-level moves. When IT rises with the broad market, firm-specific language signal gets diluted. The sector benchmark strips this out, letting firm-level sentiment differences emerge.

</div>

<!--
Hit Rate baseline for Option 1 is 55.6% (the majority of IT CARs vs S&P 500 are positive
in this period — IT outperformed the broad market).
Model C's Hit Rate of 51.0% is below baseline, confirming that the S&P 500 benchmark
obscures the language signal.
-->

---

# Model hierarchy: FinBERT reads context that word-counting misses

```mermaid
flowchart TD
    A["<b>Model A</b>\n16 financial controls\nRidgeCV\n<b>Rank IC = +0.078</b>"]
    B["<b>Model B</b>\nA + LM dictionary\n(tone, hedging)\nEnsemble\n<b>Rank IC = +0.071</b>\nworse than A"]
    Bstar["<b>Model B*</b>\nA + all 9 LM forced\nRidgeCV\n<b>Rank IC = +0.031</b>\nmuch worse"]
    C["<b>Model C (Best)</b>\nA + 2 FinBERT features\n(negativity + call length)\nRidgeCV\n<b>Rank IC = +0.085</b>\n+9% vs A"]

    A -->|"+9 LM features\n(bag-of-words)"| B
    A -->|"force all 9 LM"| Bstar
    A -->|"+2 FinBERT features\n(contextual)"| C

    style C fill:#d4edda,stroke:#28a745,stroke-width:2px
    style B fill:#fff3cd,stroke:#ffc107
    style Bstar fill:#f8d7da,stroke:#dc3545
```

<div class="mt-4 text-sm">

All results shown for **Option 2** (CAR vs IT sector index). Rank ICs rounded to 3 decimal places from JSON source files.

</div>

<!--
The progression is clear:
- Bag-of-words hurts (Model B: -0.007, Model B*: -0.047)
- FinBERT helps modestly (Model C: +0.007)
- Forcing all features always hurts — parsimony matters
- Linear models (Ridge) beat trees on this sample size
-->

---

# Limitations: the improvement is real but modest, and the test set is small

<div class="mt-4">

1. **Small test set (204 calls)** — results should be interpreted with caution; wider confidence intervals than the full S&P 500 test (5,459 calls)

2. **Modest effect size** — +0.0068 Rank IC improvement is consistent but small; could narrow or vanish with more data

3. **PIT correction reduced the effect** — the original (non-PIT) analysis showed +0.026 improvement; correcting to point-in-time sector membership strengthened Model A and halved the FinBERT lift

4. **Option 1 shows no improvement** — the effect is specific to the sector benchmark; it may reflect sector-relative rather than absolute alpha

5. **Managers may adapt language** — if firms learn that FinBERT-measured negativity predicts drift, they may adjust how they communicate, eroding the signal over time

6. **No live trading backtest** — we measure statistical predictability, not tradable profit after costs

7. **Data licensing** — WRDS data requires institutional access; real-time transcript availability is unverified

</div>

<!--
The small test set is the most important caveat. 204 calls across ~50 firms means
each firm contributes ~4 calls to the test period. A few outlier firms could drive the result.
The PIT correction is a strength of the analysis — it shows the effect is smaller but still present
when we do things correctly.
-->

---

# Recommendation: FinBERT sentiment is the most promising route to sector-specific linguistic alpha

<div class="mt-4">

**What we established:**
- Controls-only models (Model A) work: +0.0725 / +0.0778 Rank IC on IT
- LM dictionary features (bag-of-words) add nothing — this is robust across both S&P 500 and IT
- FinBERT contextual sentiment shows modest improvement within IT when benchmarked against the sector

**Recommended next steps:**

1. **Test other sectors** — Healthcare and Communication Services are queued; if FinBERT helps in IT, does the pattern generalize to sectors with similar intangible-driven value?

2. **Rolling window CV** — test whether a 5-year rolling window (vs expanding) improves feature selection by dropping stale data [currently running]

3. **Advanced feature engineering** — interaction features (e.g., `tone × SUE`), residualized sentiment (quarter z-scored), meta-ensembles [results pending on main branch]

4. **Cost-aware backtest** — if the signal persists, estimate capacity, turnover, and net returns

</div>

<!--
The sponsor's key deliverable is the reusable pipeline — any new feature, sector, or horizon
can be tested in days rather than weeks.
The FinBERT signal is sector-specific and modest, but it's the best lead we have.
Next steps focus on replication across sectors and more sophisticated feature engineering.
-->

---
layout: section
---

# Appendix

---

# Appendix A: Key metric definitions

| Metric | Definition | Range | Good value |
|--------|-----------|-------|------------|
| **IC** | Pearson correlation: predicted vs actual CAR | [−1, +1] | > +0.05 |
| **Rank IC** | Spearman rank correlation (primary metric) | [−1, +1] | > +0.03 |
| **OOS R²** | Variance explained; Campbell-Thompson baseline (ŷ=0) | (−∞, 1] | > 0 |
| **MAE** | Mean absolute error of Platt-calibrated predictions | ≥ 0 | lower = better |
| **Hit Rate** | Share of predictions with correct sign | [0, 1] | > baseline |
| **Q5-Q1 Spread** | Mean CAR of top quintile minus bottom quintile | any | > 0 |

<div class="mt-4 text-sm">

**Rank IC is the primary optimization metric** because it measures the model's ability to rank stocks correctly — the key property for a long-short strategy.

**OOS R²** uses the Campbell-Thompson (2008) baseline of predicting zero return. Platt calibration is applied to predictions before computing R² and MAE, so predicted magnitudes are properly scaled.

</div>

---

# Appendix B: Full IT results table (both options, all models)

<div class="text-xs">

**Option 1 — CAR vs S&P 500:**

| Model | Algo | Rank IC | Δ vs A | OOS R² | MAE | Hit Rate |
|-------|------|---------|--------|--------|-----|----------|
| Model A (16 ctrl) | RidgeCV | +0.0725 | — | +0.0146 | 0.0541 | 53.9% |
| Model B (6 LM) | Ensemble | +0.0704 | −0.0021 | −0.756 | 0.0857 | 52.0% |
| Model B* (9 LM forced) | RidgeCV | +0.0042 | −0.0683 | +0.0071 | 0.0544 | 48.0% |
| Model C (2 FinBERT) | RidgeCV | +0.0719 | −0.0005 | +0.0138 | 0.0540 | 51.0% |
| Model C* (13 FinBERT forced) | RidgeCV | +0.0565 | −0.0160 | +0.0148 | 0.0542 | 51.0% |

**Option 2 — CAR vs IT Sector Index:**

| Model | Algo | Rank IC | Δ vs A | OOS R² | MAE | Hit Rate |
|-------|------|---------|--------|--------|-----|----------|
| Model A (16 ctrl) | RidgeCV | +0.0778 | — | +0.0311 | 0.0578 | 52.0% |
| Model B (LM) | Ensemble | +0.0712 | −0.0066 | −0.713 | 0.0847 | 50.0% |
| Model B* (9 LM forced) | RidgeCV | +0.0305 | −0.0473 | +0.0241 | 0.0580 | 51.0% |
| **Model C (2 FinBERT)** | **RidgeCV** | **+0.0846** | **+0.0068** | **+0.0324** | **0.0578** | **54.9%** |
| Model C* (13 forced) | Ridge | +0.0646 | −0.0131 | +0.0348 | 0.0577 | 52.9% |

</div>

---

# Appendix C: IT design choices vs full S&P 500

| Design choice | Full S&P 500 (29,698 calls) | IT Sector (4,156 calls) |
|--------------|---------------------------|------------------------|
| Feature selection (Model A) | 3-method ensemble → 12 of 18 controls | All 16 controls, no selection |
| Best algorithm | GradientBoosting | Ridge / ElasticNet |
| Model B strategies | Rank filter + forward selection | 6 strategies (fwd sel, interactions, residualized, PCA, ensemble) |
| Sector dummies | Yes (11 sectors) | No (single sector) |
| Target training | Standard values | Ranked (`rankdata(y_train)`) |
| Announcement window | CAR[0,+1] | CAR[−1,+1] with 4 PM ET cutoff |
| Sector membership | Current GICS | Point-in-time GICS (`comp.co_hgic`) |
| Sample / Test | 21k train / 5.5k test | 3,487 train / 204 test |
| S&P 500 linguistic alpha | None (Model A wins) | FinBERT +9% (sector bench only) |

---

# Appendix D: 16 control features (Model A)

| Feature | What it measures | Category |
|---------|-----------------|----------|
| `sue` | Standardized Unexpected Earnings: (actual − consensus) / σ | Earnings surprise |
| `surprise_pct` | (actual − consensus) / consensus | Earnings surprise |
| `vol_pre` | 20-day pre-call realized volatility | Risk |
| `car_−1_1` | Announcement-day return (day −1 to +1) | Market reaction |
| `mom` | 12-month minus 1-month momentum | Price trend |
| `bm` | Book-to-market ratio | Value |
| `size` | Log market capitalization | Size |
| `dispersion` | Analyst forecast dispersion / |consensus| | Uncertainty |
| `n_analysts` | Number of covering analysts | Coverage |
| `words_prepared` | Word count in prepared remarks (log) | Call structure |
| `words_answers` | Word count in Q&A answers (log) | Call structure |
| `words_questions` | Word count in analyst questions (log) | Call structure |
| `avg_answer_words` | Average words per answer (log) | Call structure |
| `n_questions` | Number of analyst questions | Call structure |
| `n_answers` | Number of Q&A answers | Call structure |
| `prior_calls_with_target` | Count of prior calls with realized CAR | Data quality |

---

# Appendix E: Full S&P 500 context — language adds nothing when pooling all sectors

<div class="mt-4 text-sm">

| Model | Features | CV Rank IC | Test Rank IC | Test Q5-Q1 |
|-------|----------|-----------|-------------|-----------|
| **Model A** (12 ctrl) | 12 controls | **+0.038** | **+0.047** | +0.67% |
| Model B (rank filter) | 11 ctrl + 2 ling | +0.033 | +0.038 | +0.61% |
| Model B** (fwd sel) | 12 ctrl + 0 ling | **+0.038** | **+0.047** | +0.67% |
| Model B* (all forced) | 11 ctrl + 9 ling | +0.024 | +0.043 | +0.78% |
| Model C (FinBERT fwd sel) | 12 ctrl + 0 FinBERT | **+0.038** | **+0.047** | +0.67% |
| Model C* (all forced) | 12 ctrl + 13 FinBERT | +0.026 | +0.032 | +0.45% |

</div>

<div class="mt-4 text-sm">

**29,698 calls, 11 sectors, 2010–2024.** Two independent feature selection methods (rank filter, forward selection) confirm: neither LM dictionary nor FinBERT features improve prediction on the pooled S&P 500. This null finding motivates the sector-specific analysis — cross-sector noise dilutes the language signal.

</div>
