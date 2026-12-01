---
theme: default
title: 'Linguistic Alpha from Earnings Calls'
info: |
  Post-Earnings Announcement Drift prediction using language features.
  Orchid AI — Capstone Presentation, Fall 2026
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

<div class="mt-4 text-center p-6 rounded-lg" style="border: 3px solid #1a2744; background: linear-gradient(135deg, #f8f9fb 0%, #e8ecf1 100%)">
<div class="text-lg font-semibold" style="color: #1a2744">Predicting Post-Earnings Drift with Linguistic Features</div>
<div class="mt-4 text-sm" style="color: #555">

**Orchid AI — Capstone Presentation** · Fall 2026

</div>
<div class="mt-3 text-xs" style="color: #666">

Ariel · Pierre · Louis · Bhuvi

**Mentor:** Andrea

</div>
</div>

<!--
Welcome to our capstone presentation on linguistic alpha from earnings calls.
We tested whether the language used in earnings calls — tone, hedging, sentiment —
predicts post-call stock drift beyond what financial controls already capture.
We analyzed the full S&P 500, then three individual sectors: IT, Consumer Discretionary, and Healthcare.
-->

---

# Language features fail on broad S&P 500 — but succeed within sectors

<div class="grid grid-cols-4 gap-2 mt-3">
<div class="text-center p-2 rounded" style="background: #e8ecf1; border: 2px solid #1a2744">
  <div class="text-2xl font-bold" style="color: #1a2744">29,698</div>
  <div class="text-xs">S&P 500 calls, 2010–2026</div>
</div>
<div class="text-center p-2 rounded" style="background: #e8ecf1; border: 1px solid #ccc">
  <div class="text-2xl font-bold" style="color: #1a2744">0%</div>
  <div class="text-xs">Improvement on full S&P</div>
</div>
<div class="text-center p-2 rounded" style="background: #e8ecf1; border: 2px solid #1a2744">
  <div class="text-2xl font-bold" style="color: #1a2744">+37%</div>
  <div class="text-xs">Best IT (D vs controls)</div>
</div>
<div class="text-center p-2 rounded" style="background: #e8ecf1; border: 2px solid #1a2744">
  <div class="text-2xl font-bold" style="color: #1a2744">+0.103</div>
  <div class="text-xs">Best Rank IC (IT)</div>
</div>
</div>

<div class="mt-3">

| Analysis | Calls | Best Model | Rank IC | vs Baseline |
|----------|------:|------------|--------:|:-----------:|
| **S&P 500** (all sectors) | 29,698 | A (controls only) | +0.047 | — |
| **IT** (GICS 45) | 3,561 | D (LM + FinBERT interactions) | **+0.103** | **+33%** |
| **Consumer Discr.** (GICS 25) | 4,246 | A (controls only) | −0.088 / −0.002 | — |
| **Healthcare** (GICS 35) | 3,551 | C* (all FinBERT forced) | **+0.227** | **+145%** |

</div>

<div class="mt-2 text-xs" style="color: #888">

Rank IC = Spearman correlation between predicted and actual stock drift (CAR[+2,+20]). IT uses two benchmarks: Option 1 (stock return vs S&P 500) and Option 2 (vs IT sector index). HC result is 2025 annual cohort.

</div>

<!--
The core story: language features add nothing when you pool all 11 sectors together.
But within individual sectors — especially IT and Healthcare — they carry real signal.
IT is our deepest analysis: interaction features (NLP × financial state) produce +37% improvement.
Healthcare shows FinBERT dominance. Consumer Discretionary is a null result under corrected methodology.
-->

---

# Can earnings-call language predict post-call stock drift?

<div class="grid grid-cols-2 gap-4 mt-3">
<div>

**The question**

Can earnings-call *language* predict post-call stock drift beyond financial controls?

**Post-Earnings Announcement Drift (PEAD)**

$$\text{CAR}[+2,+20] = \sum_{t=2}^{20} (r_{i,t} - r_{\text{bench},t})$$

Cumulative abnormal return from day +2 to +20, skipping announcement window.

</div>
<div>

**Model hierarchy — each adds a layer of language**

<div class="p-1 rounded mt-1 text-xs" style="background: #f5f5f5">

**Model A** — 16 financial controls only (earnings surprise, volatility, momentum, firm size, book-to-market, analyst coverage, call length)

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1">

**Model B** — A + LM dictionary features (word-count tone, hedging, uncertainty)

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1">

**Model C** — A + FinBERT transformer features (sentence-level sentiment scores)

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1">

**B v2 / C v2** — A + **interaction features**: NLP × financial state (e.g. tone × earnings surprise). Tests whether language is informative only in the context of the financial event.

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1; border: 1px solid #1a2744">

**Model D** — Combines B v2 + C v2 (both LM and FinBERT interactions together)

</div>
</div>
</div>

<!--
PEAD is one of the most robust anomalies in finance — stocks continue to drift in the direction
of the earnings surprise for weeks after the announcement. We test whether language adds
information beyond the standard PEAD predictors.
Day 0 is set via a 4pm ET cutoff to ensure the market has the full call before our window opens.
-->

---

# Pipeline: four WRDS databases → one row per earnings call

```mermaid
flowchart LR
    A["Data Pull"] --> B["Panel Build"]
    B --> C["Return Targets"]
    B --> D["NLP Scoring"]
    C --> E["Merged Dataset"]
    D --> E
    E --> F["Sector Filter"]
```

<div class="grid grid-cols-6 gap-2 mt-2 text-xs">
<div class="p-1 rounded text-center" style="background: #e8ecf1">

**14 WRDS tables** across 4 databases

</div>
<div class="p-1 rounded text-center" style="background: #e8ecf1">

**Identity joins** companyid → gvkey → permno

</div>
<div class="p-1 rounded text-center" style="background: #e8ecf1">

**CAR windows** volatility, momentum, B/M

</div>
<div class="p-1 rounded text-center" style="background: #e8ecf1">

**LM dictionary** (9) + **FinBERT** (13) features

</div>
<div class="p-1 rounded text-center" style="background: #e8ecf1">

**29,698 calls** 54 columns, train/test

</div>
<div class="p-1 rounded text-center" style="background: #e8ecf1">

**PIT GICS** sector subsample

</div>
</div>

<div class="mt-2 text-xs" style="color: #666">

**Safeguards:** unadjusted I/B/E/S (no split-rounding), delisting returns (survivorship-free), point-in-time GICS (no look-ahead), date-validated joins.

</div>

<!--
The pipeline runs on a GCP VM. FinBERT scoring of ~2.7M sentences needs a T4 GPU.
Point-in-time GICS is critical — 13% of S&P 500 firms changed GICS sector after 2010.
Using today's classification would introduce look-ahead bias.
-->

---

# Two NLP approaches: dictionary word counting vs transformer sentence classification

<div class="grid grid-cols-2 gap-3 mt-2">
<div class="p-2 rounded" style="border: 1px solid #e0e0e0">

**Loughran-McDonald Dictionary — 9 features** ⚠ No context

Finance-specific word lists applied to **prepared remarks** (scripted) and **Q&A** (live).

| Feature | What it measures |
|---------|-----------------|
| `tone_prepared/ans` | (positive − negative) / total words per section |
| `hedging_prepared/ans` | Weak-modal words ("might", "could") per 1,000 |
| `uncertainty_answers` | Uncertain words ("risk", "unclear") per 1,000 |
| `tone_gap` | Tone shift: prepared minus Q&A |
| `*_chg` (×3) | Change vs prior 4-call average |

</div>
<div class="p-2 rounded" style="border: 1px solid #e0e0e0">

**FinBERT Transformer — 13 features** ✓ Context-aware

Deep learning model fine-tuned on financial text. Classifies each sentence as positive, negative, or neutral. Scored ~2.7M sentences on a GPU.

| Feature | What it measures |
|---------|-----------------|
| `fb_sent_prepared/ans` | Average sentence-level sentiment per section |
| `fb_pos/neg_pct_*` | Fraction of sentences classified positive / negative |
| `fb_sent_std_*` | Sentiment consistency within a section |
| `fb_sent_gap` | Sentiment shift: prepared vs Q&A |
| `fb_sent_*_chg` | Change vs prior earnings call |
| `fb_n_sent_*` | Sentence counts per section (call length) |

</div>
</div>

<!--
The key difference: LM counts words in isolation, FinBERT reads full sentences.
Prepared remarks are scripted by IR teams — Q&A is where executives reveal information under pressure.
Both approaches generate features for prepared remarks and Q&A separately, plus the gap between them.
-->

---

# Methodology: cross-validation, feature selection, and algorithm search

<div class="grid grid-cols-2 gap-2 mt-1">
<div>

<div class="text-xs font-bold mb-0" style="color: #1a2744">Expanding Window — training grows each fold</div>

```mermaid
gantt
    dateFormat YYYY
    axisFormat %Y
    section Fold 1
    Train :2010, 2021
    Val   :crit, 2021, 2022
    section Fold 2
    Train :2010, 2022
    Val   :crit, 2022, 2023
    section Fold 3
    Train :2010, 2023
    Val   :crit, 2023, 2024
    section Test
    Train all :2010, 2024
    Hold-out  :crit, done, 2024, 2026
```

</div>
<div>

<div class="text-xs font-bold mb-0" style="color: #1a2744">Rolling 5-Year Window — fixed-size, recent data only</div>

```mermaid
gantt
    dateFormat YYYY
    axisFormat %Y
    section Fold 1
    Train :2016, 2021
    Val   :crit, 2021, 2022
    section Fold 2
    Train :2017, 2022
    Val   :crit, 2022, 2023
    section Fold 3
    Train :2018, 2023
    Val   :crit, 2023, 2024
    section Test
    Train 5yr :2019, 2024
    Hold-out  :crit, done, 2024, 2026
```

</div>
</div>

<div class="grid grid-cols-3 gap-2 mt-1 text-xs">
<div class="p-1 rounded" style="background: #f5f5f5; border-left: 3px solid #1a2744">

**Ranked target** — convert raw CAR values to ranks before training. Model optimizes Rank IC (Spearman correlation) directly.

</div>
<div class="p-1 rounded" style="background: #f5f5f5; border-left: 3px solid #1a2744">

**Forward selection** — start with 16 controls locked in. Add language features one at a time; keep only if CV score improves. Prevents overfitting.

</div>
<div class="p-1 rounded" style="background: #f5f5f5; border-left: 3px solid #1a2744">

**Algorithm search** — Ridge, ElasticNet, XGBoost, GBM, RF tested. Best chosen by CV. **Test set evaluated once** — no peeking.

</div>
</div>

<!--
The expanding window means each fold trains on all data up to the validation year.
Rolling window is a robustness check — it uses less data but adapts to changing market regimes.
Forward selection is parsimonious: it adds features one at a time and stops when nothing helps.
-->

---

# Hypothesis: cross-sector noise dilutes the signal — test within sectors

<div class="grid grid-cols-2 gap-4 mt-3">
<div>

**Why the full S&P 500 fails**

- 11 sectors with **different languages** — pooling washes out patterns
- Call structure features proxy for the same NLP information

</div>
<div>

**Within-sector hypothesis**

- Homogeneous language → tone differences more **informative**
- Sector benchmark strips sector-level moves → **firm-specific** drift

</div>
</div>

<div class="grid grid-cols-3 gap-2 mt-3 text-xs">
<div class="p-2 rounded text-center" style="background: #e8ecf1; border: 2px solid #1a2744">

**Information Technology**
~106 firms · 3,561 calls · A–D

</div>
<div class="p-2 rounded text-center" style="background: #e0efef; border: 2px solid #1a5c5c">

**Consumer Discretionary**
~123 firms · 4,246 calls · A–C

</div>
<div class="p-2 rounded text-center" style="background: #f0e4ec; border: 2px solid #5c1a44">

**Healthcare**
3,551 calls · A–C*

</div>
</div>

<!--
IT is the deepest analysis — we tested all the way through interaction features and Model D.
CD and Healthcare were tested with the base framework. CD also received a corrected protocol
that eliminated look-ahead bias from algorithm and strategy selection.
-->

---
layout: center
---

<div class="text-center p-8 rounded-lg" style="border: 3px solid #1a2744; background: linear-gradient(135deg, #f8f9fb 0%, #e8ecf1 100%); min-width: 60%">
<div class="text-2xl font-bold" style="color: #1a2744">Information Technology</div>
<div class="mt-2 text-sm" style="color: #1a2744">GICS Sector 45</div>
<div class="mt-3 text-xs" style="color: #666">~106 firms · 3,561 calls · Models A–D</div>
</div>

---

<div style="border-top: 4px solid #1a2744; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# IT baseline and direct features: LM adds nothing, FinBERT helps modestly

<div class="text-xs mt-1">

3,561 IT earnings calls from ~106 firms (point-in-time GICS sector 45). Train: 2,892 calls (2010–2023). Test: 204 calls (2024–2026, evaluated once).

</div>

<div class="grid grid-cols-2 gap-1 mt-1 text-xs">
<div class="p-1 rounded" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Option 1** — CAR = stock return minus **S&P 500 index**. Measures drift relative to the broad market. Simple, but includes sector-wide moves unrelated to the firm's own earnings.

</div>
<div class="p-1 rounded" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Option 2** — CAR = stock return minus **IT sector index** (value-weighted). Strips out sector-wide momentum, isolating the **firm-specific** drift that language features should predict.

</div>
</div>

<div class="text-xs mt-0 p-1 rounded" style="background: #f5f5f5; border: 1px dashed #999">

**Why both?** If a tech sell-off drags all IT stocks down, Option 1 mixes that with earnings signal. Option 2 removes it — any remaining drift is specific to *this firm's* call. We expect language features to work better under Option 2.

</div>

<div class="grid grid-cols-2 gap-3 mt-1">
<div>

**Option 1 — CAR vs S&P 500**

| Model | Algo | Rank IC | Δ vs A |
|-------|------|--------:|-------:|
| **A** (16 controls) | RidgeCV | +0.0725 | — |
| B (6 LM features) | Ensemble | +0.0704 | −0.002 |
| B* (all 9 LM forced) | RidgeCV | +0.0042 | <span class="negative">−0.068</span> |
| C (2 FinBERT selected) | RidgeCV | +0.0719 | −0.001 |

</div>
<div>

**Option 2 — CAR vs IT Sector Index**

| Model | Algo | Rank IC | Δ vs A |
|-------|------|--------:|-------:|
| **A** (16 controls) | RidgeCV | +0.0778 | — |
| B (LM selected) | Ensemble | +0.0712 | −0.007 |
| B* (all 9 LM forced) | RidgeCV | +0.0305 | <span class="negative">−0.047</span> |
| **C** (2 FinBERT sel.) | RidgeCV | **+0.0846** | <span class="positive">+0.007</span> |

</div>
</div>

<div class="mt-1 p-1 rounded text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Pattern:** LM word counts flat or harmful. FinBERT shows +9% only under Option 2, where the sector benchmark strips out sector-wide noise. Can we do better with interaction features?

</div>

<!--
Six LM strategies tested (forward selection, interactions, residualized tone, PCA, all forced, single-feature ensemble). None beat Model A.
FinBERT forward selection picks fb_neg_pct_answers and fb_n_sent_prepared for Option 2.
Linear models (Ridge/ElasticNet) dominate on this sample size — trees overfit ~3,500 observations.
-->

---

# The breakthrough: interaction features (NLP × financial state)

<div class="text-xs mt-1">

**Key insight:** language features that add nothing on their own become powerful when **multiplied by financial variables** like earnings surprise or announcement return. These interactions capture *contradictions* — e.g. a CEO speaking optimistically after a bad earnings report.

</div>

<div class="grid grid-cols-2 gap-3 mt-2 text-xs">
<div class="p-2 rounded" style="background: #e8ecf1; border: 1px solid #1a2744">

**B v2 — LM × Control** | LASSO pre-screen + fwd sel

| Setting | Rank IC | Δ vs A | Features |
|---------|--------:|-------:|----------|
| **EW Opt 1** | **+0.096** | +32% | `tone_ans×car_-1_1`, `tone_prep×sue` |
| RW Opt 2 | +0.096 | +24% | `tone_gap×surp_pct`, `hedg_ans×sue` |

</div>
<div class="p-2 rounded" style="background: #e8ecf1; border: 1px solid #1a2744">

**C v2 — FinBERT × Control** | Same method, FB × 4 controls

| Setting | Rank IC | Δ vs A | Features |
|---------|--------:|-------:|----------|
| EW Opt 1 | +0.081 | +12% | `fb_std_prep×vol`, `fb_gap×sue` |
| **EW Opt 2** | **+0.092** | +18% | Meta-ensemble of 3 strategies |

</div>
</div>

<div class="mt-2 text-xs">

**Why:** `tone × car_-1_1` = positive tone after negative announcement → underweighted contradiction. `hedging × sue` = heavy hedging on earnings beat → unsustainable. XGBoost captures nonlinear thresholds linear models miss.

</div>

<!--
The interaction candidates cross every linguistic feature with sue, surprise_pct, car_-1_1, and vol_pre.
LASSO pre-screening removes noise, then forward selection picks the best 2-3.
EW = expanding window CV, RW = rolling 5-year window CV. Both are tested; different settings win.
-->

---

# Model D Option 1: prediction ensemble reaches +0.0997 (+37% vs baseline)

<div class="text-xs mt-1">

**Option 1** measures stock drift against the **S&P 500 index**. Model D averages the predictions of two independently trained interaction models — each captures different signals, and the ensemble is better than either alone.

</div>

<div class="p-2 rounded mt-1" style="background: #e8ecf1; border: 2px solid #1a2744">
<div class="grid grid-cols-2 gap-3 text-xs">
<div>

**B v2** (LM × Controls) — XGBoost | `tone_answers × car_-1_1` + `tone_prepared × sue` | Alone: +0.0876

</div>
<div>

**C v2** (FinBERT × Controls) — ElasticNet | `fb_sent_std_prepared × vol_pre` + `fb_sent_gap × sue` | Alone: +0.0928

</div>
</div>
</div>

<div class="text-center text-xs mt-1">Equal-weight average of B v2 + C v2 predictions</div>

<div class="grid grid-cols-3 gap-3 mt-2">
<div class="p-2 rounded text-center" style="background: #f5f5f5">
<div class="text-xl font-bold" style="color: #1a2744">+0.0725</div>
<div class="text-xs">Model A</div>
</div>
<div class="p-2 rounded text-center" style="background: #f5f5f5">
<div class="text-xl font-bold" style="color: #1a2744">+0.0997</div>
<div class="text-xs">D Ensemble</div>
</div>
<div class="p-2 rounded text-center" style="background: #e8ecf1; border: 2px solid #1a2744">
<div class="text-xl font-bold" style="color: #1a2744">+37.5%</div>
<div class="text-xs">Improvement</div>
</div>
</div>

<!--
Neither B v2 nor C v2 alone reaches +0.0997 — the ensemble is strictly better.
LM interactions capture tone-surprise contradictions.
FinBERT interactions capture sentiment volatility-risk relationships.
The two feature families are complementary — they measure overlapping constructs through different lenses.
-->

---

# Model D Option 2: combined forward selection reaches +0.1031 (+33% vs baseline)

<div class="text-xs mt-1">

**Option 2** measures stock drift against the **IT sector index**, isolating firm-specific signal. Instead of averaging two models, this approach pools all LM and FinBERT interaction candidates and greedily selects the best 7 (XGBoost, 16 controls + 7 interactions):

</div>

<div class="mt-2">

| # | Feature | Type | Captures |
|:-:|---------|:----:|----------|
| 1 | `tone_answers × vol_pre` | LM | Tone in volatile stocks |
| 2 | `fb_sent_gap × car_-1_1` | FB | Sentiment shift × announcement return |
| 3 | `fb_neg_pct_answers × sue` | FB | Negativity × earnings surprise |
| 4 | `fb_sent_std_answers × sue` | FB | Sentiment volatility × surprise |
| 5–7 | `fb_{pos,neg,std}_ans × surprise_pct` | FB | Sentiment features × surprise magnitude |

</div>

<div class="mt-2 p-2 rounded text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**1 LM + 6 FinBERT interactions.** FinBERT dominates, but LM selected **first** — captures signal FB misses. Rank IC: **+0.1031** vs A's +0.0778 (**+33%**).

</div>

<!--
This is the single-model champion for Option 2.
The forward selection path reveals that linguistic signal is primarily about how NLP features
interact with earnings surprise (sue, surprise_pct) and market reaction (car_-1_1, vol_pre).
XGBoost captures the nonlinear thresholds that Ridge/ElasticNet miss on interaction features.
-->

---

# IT scoreboard: interactions and ensembles dominate

<div class="text-xs mt-2">

**Option 2 — CAR vs IT Sector Index** (all models, test 204 calls)

</div>

<div class="text-xs">

| Rank | Model | Algo | Rank IC | Δ vs A |
|:----:|-------|------|--------:|-------:|
| 🥇 | **D Combined EW** (1 LM + 6 FB interactions) | XGBoost | **+0.1031** | **+33%** |
| 🥈 | **D Pred. Ensemble** (B v2 RW + C v2 RW) | Ensemble | +0.0986 | +27% |
| 3 | B v2 LM×Ctrl (RW) | XGBoost | +0.0962 | +24% |
| 4 | C v2 Meta-Ensemble (EW) | Ensemble | +0.0915 | +18% |
| 5 | C v2 Meta-Ensemble (RW) | Ensemble | +0.0848 | +9% |
| 6 | C FinBERT fwd sel | RidgeCV | +0.0846 | +9% |
| 7 | C v2 FB×Ctrl (RW) | RidgeCV | +0.0805 | +3% |
| — | **A (baseline)** | RidgeCV | **+0.0778** | — |

</div>

<div class="mt-1 text-xs" style="color: #666">

EW = expanding-window CV, RW = rolling 5-year. Below baseline: B ensemble +0.0712 (−8%), B* forced +0.0305 (−61%).

</div>

<!--
Clear pattern: interactions beat raw features, ensembles beat individual models, Model D beats all.
B v2 alone can beat C v2 alone — LM interactions are surprisingly strong when properly conditioned.
The worst models are those forcing all features in without selection (B*).
-->

---

# IT model hierarchy: from null result to +37% improvement

```mermaid
flowchart LR
    A["A: +0.078"] --> B["B: +0.071"]
    A --> Bv2["B v2: +0.096"]
    A --> C["C: +0.085"]
    A --> Cv2["C v2: +0.092"]
    Bv2 --> D["D: +0.103"]
    Cv2 --> D

    style D fill:#c8d3e3,stroke:#1a2744,stroke-width:3px
    style Bv2 fill:#dce2ed,stroke:#1a2744,stroke-width:2px
    style Cv2 fill:#dce2ed,stroke:#1a2744,stroke-width:2px
    style C fill:#e8ecf1,stroke:#1a2744,stroke-width:1px
    style B fill:#f5f5f5,stroke:#999
```

<div class="grid grid-cols-6 gap-1 mt-1 text-xs text-center">
<div>**A** Controls only</div>
<div>**B** + LM dictionary</div>
<div>**B v2** LM × Control</div>
<div>**C** + FinBERT</div>
<div>**C v2** FB × Control</div>
<div>**D** Combined ↑33%</div>
</div>

<div class="mt-2 text-xs">

**The signal is in the interaction, not the word count.** `tone_gap` alone adds nothing — but `tone_ans × vol_pre` and `fb_sent_gap × car_-1_1` are strong predictors. Linguistic content matters only in context of the earnings event.

</div>

<!--
Raw features (B, C) show modest or zero improvement.
Interaction features (B v2, C v2) are the breakthrough.
Combining both families (D) is strictly better than either alone.
XGBoost captures the nonlinear thresholds; linear models work for raw features but miss interaction effects.
-->

---
layout: center
---

<div class="text-center p-8 rounded-lg" style="border: 3px solid #1a5c5c; background: linear-gradient(135deg, #f5fafa 0%, #e0efef 100%); min-width: 60%">
<div class="text-2xl font-bold" style="color: #1a5c5c">Consumer Discretionary</div>
<div class="mt-2 text-sm" style="color: #1a5c5c">GICS Sector 25</div>
<div class="mt-3 text-xs" style="color: #666">~123 firms · 4,246 calls · Models A–C*</div>
</div>

---

<div style="border-top: 4px solid #1a5c5c; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# Consumer Discretionary: null result under corrected methodology

<div class="text-xs mt-1">

4,246 calls, 123 firms (PIT GICS 25). Train 3,728, test 166 (52 firms). **Corrected protocol:** all choices by train-only CV — no holdout selection.

</div>

<div class="mt-3">

| Model | Opt 1 Rank IC [95% CI] | Opt 2 Rank IC [95% CI] |
|-------|:----------------------:|:----------------------:|
| **A** (16 controls) | −0.088 [−0.26, +0.09] | −0.002 [−0.16, +0.16] |
| B (best on CV) | −0.020 [−0.17, +0.13] | +0.057 [−0.10, +0.22] |
| B* (all 9 LM) | −0.074 [−0.25, +0.10] | +0.090 [−0.06, +0.25] |
| C (best on CV) | −0.051 [−0.21, +0.11] | −0.040 [−0.19, +0.11] |
| C* (all 13 FB) | −0.022 [−0.18, +0.14] | −0.008 [−0.16, +0.14] |

</div>

<div class="mt-2 p-2 rounded text-xs" style="background: #e0efef; border-left: 3px solid #1a5c5c">

**No model beats A with confidence.** All CIs include zero. Earlier FinBERT "gains" were artifacts of holdout-based strategy selection.

</div>

<div class="mt-1 text-xs" style="color: #666">

Firm-clustered bootstrap CIs (5,000 draws). CD index: Amazon 41%, Tesla 13% in 2024.

</div>

<!--
The earlier CD analysis showed FinBERT gains — but those came from picking the best strategy on the holdout.
The corrected protocol freezes all choices using train-only CV. Under this discipline, nothing works.
A placebo with random FinBERT labels gave Δ +0.029 on Option 2 under the old protocol.
The 166-call test needs Rank IC ≈ ±0.15 to distinguish from zero.
-->

---
layout: center
---

<div class="text-center p-8 rounded-lg" style="border: 3px solid #5c1a44; background: linear-gradient(135deg, #faf6f9 0%, #f0e4ec 100%); min-width: 60%">
<div class="text-2xl font-bold" style="color: #5c1a44">Healthcare</div>
<div class="mt-2 text-sm" style="color: #5c1a44">GICS Sector 35</div>
<div class="mt-3 text-xs" style="color: #666">3,551 calls · 2010–2026 · Models A–C*</div>
</div>

---

<div style="border-top: 4px solid #5c1a44; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# Healthcare: FinBERT dominates, especially in recent years

<div class="text-xs mt-1">

3,551 calls, 2010–2026. Annual cohorts, expanding training, HC-adjusted CAR[+2,+20]. Ridge/ElasticNet.

</div>

<div class="mt-2">

| Year | Calls | A | B | B* | C | C* |
|------|------:|----:|----:|-----:|----:|-----:|
| **2024** | 204 | 0.020 | 0.054 | 0.040 | 0.070 | **0.101** |
| **2025** | 211 | 0.092 | 0.097 | 0.098 | 0.156 | <span class="positive">**0.227**</span> |
| **2026** | 104 | 0.273 | 0.271 | 0.268 | **0.306** | 0.262 |

</div>

<div class="grid grid-cols-3 gap-2 mt-2">
<div class="p-2 rounded text-center text-xs" style="background: #f0e4ec; border: 1px solid #5c1a44">
<div class="font-bold">C > B in 20/24 settings</div>
FinBERT beats LM consistently
</div>
<div class="p-2 rounded text-center text-xs" style="background: #f0e4ec; border: 1px solid #5c1a44">
<div class="font-bold">C* = 0.227 (2025)</div>
+145% vs A — all 13 FinBERT forced
</div>
<div class="p-2 rounded text-center text-xs" style="background: #f0e4ec; border: 1px solid #5c1a44">
<div class="font-bold">Most CIs include zero</div>
Exploratory — small annual cohorts
</div>
</div>

<div class="mt-1 text-xs" style="color: #666">

2025 C* vs A: +0.134, 95% CI [+0.035, +0.231]. Interaction features not yet tested on HC.

</div>

<!--
Healthcare is the strongest FinBERT result — C* at 0.227 in 2025 is remarkable.
Unlike IT, forcing all 13 features in (C*) outperforms forward selection (C) in some years.
This may reflect the richer language in healthcare: clinical trial outcomes, FDA decisions, pipeline updates.
But the evidence is exploratory — confidence intervals are wide with annual cohorts of ~200 calls.
-->

---

# Cross-sector pattern: linguistic signal is sector-specific

<div class="mt-2">

| | IT (GICS 45) | Consumer Discr. (GICS 25) | Healthcare (GICS 35) |
|---|:---:|:---:|:---:|
| **Calls (train / test)** | 2,892 / 204 | 3,728 / 166 | ~3,200 / ~200 per year |
| **Opt 1 Baseline A** | +0.0725 | −0.088 | 0.020 (2024) |
| **Opt 2 Baseline A** | +0.0778 | −0.002 | — |
| **LM helps?** | No (raw) / Yes (interactions) | No | No |
| **FinBERT helps?** | Opt 2 only (+9% raw, +18% interactions) | No (corrected protocol) | Yes — C* +145% vs A (2025) |
| **Interactions tested?** | Yes — **+37% (Model D)** | Not yet | Not yet |
| **Best Opt 1 Rank IC** | **+0.0997** (D Ensemble) | −0.051 (C) | 0.070 (C, 2024) |
| **Best Opt 2 Rank IC** | **+0.1031** (D Combined) | +0.090 (B*, CI includes 0) | — |

</div>

<div class="mt-1 p-1 rounded text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Pattern:** (1) Within sectors, **FinBERT > LM** consistently. (2) **Interactions** (NLP × financial state) produce the largest gains — only tested on IT so far. (3) **Option 2** (sector benchmark) isolates stronger signal than Option 1 (S&P benchmark). (4) **Methodology matters** — CD gains vanished under corrected protocol.

</div>

<!--
Option 1 = stock return vs S&P 500 (broad market benchmark).
Option 2 = stock return vs sector index (firm-specific signal).
IT is the proof of concept; replication of interaction features across sectors is the next priority.
-->

---

# Key findings

<div class="mt-4">

<div class="grid grid-cols-2 gap-3">
<div class="p-2 rounded" style="background: #f5f5f5; border-left: 3px solid #1a2744">

### 1. Language fails broad, works narrow

Pooling 11 sectors drowns signal. Within sectors — shared vocabulary and dynamics — signal emerges.

</div>
<div class="p-2 rounded" style="background: #e8ecf1; border-left: 3px solid #1a2744">

### 2. Interactions are the key mechanism

Raw NLP adds little. But `tone × surprise` and `sentiment_gap × car` capture contradictions the market underweights.

</div>
<div class="p-2 rounded" style="background: #f5f5f5; border-left: 3px solid #1a5c5c">

### 3. FinBERT > LM dictionary

Context-aware classification outperforms bag-of-words. FinBERT captures hedging, negation, nuance.

</div>
<div class="p-2 rounded" style="background: #f5f5f5; border-left: 3px solid #5c1a44">

### 4. Parsimony beats kitchen-sink

Forcing all features hurts (B* worst in IT & S&P 500). Forward selection picks 2–7 and wins.

</div>
</div>
</div>

<!--
These four findings are robust across analyses. The interaction finding is the most novel —
it explains why prior academic work on tone and sentiment has mixed results.
The linguistic content is not informative on its own; it's informative in the context of
what the market already knows (earnings surprise, announcement return, volatility).
-->

---

# Limitations

<div class="mt-4">

| Limitation | Mitigation |
|-----------|------------|
| **Small test sets** (IT: 204, CD: 166, HC: ~200/yr) | Report CIs; interpret cautiously |
| **No live backtest** — Rank IC ≠ tradable profit | Measure statistical predictability only |
| **Overlapping return windows** in same quarter | Standard in PEAD literature |
| **Single methodology** — no causal claims | Transparent protocol; all choices train-only |
| **Partial 2026** in HC and IT test periods | Report call counts; note data vintage |
| **CD index concentration** (AMZN 41%, TSLA 13%) | Firm-clustered bootstrap CIs |

</div>

<div class="mt-2 text-xs" style="color: #666">

WRDS data requires institutional access. Real-time transcript availability is unverified. All models assume simultaneous access to the full transcript — partial or delayed availability would reduce the signal.

</div>

<!--
The small test set is the most important caveat. 204 IT calls means ~50 firms × ~4 calls each.
The CD correction is itself a finding: holdout-based strategy selection inflates results.
No transaction costs are modeled — this is research, not a backtest.
-->

---

# Next steps

<div class="grid grid-cols-2 gap-4 mt-3">
<div>

**Immediate priorities**

<div class="p-2 rounded mt-1" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**1. Interactions on CD & HC** — Run B v2 / C v2 / D. Do interactions generalize beyond IT?

</div>

<div class="p-2 rounded mt-1" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**2. Additional sectors** — Comm Services, Financials, Industrials. Pipeline reusable, days not weeks.

</div>

<div class="p-2 rounded mt-1" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**3. Cost-aware backtest** — Portfolio capacity, turnover, net returns if signal persists.

</div>

</div>
<div>

**Research extensions**

- **New features**: readability, question aggressiveness, evasion detection
- **Rolling window tuning**: optimal length by sector
- **Temporal decay**: does signal weaken as NLP adoption grows?
- **Cross-sector transfer**: IT interactions → Healthcare?

</div>
</div>

<div class="mt-2 text-xs text-center" style="color: #666">

The reusable pipeline is the key deliverable — any new feature, sector, or horizon can be tested in days.

</div>

<!--
The interaction model is the most promising lead. The pipeline makes testing cheap.
The sponsor's key deliverable is the reusable infrastructure, not just the IT result.
Cross-sector transfer is an interesting question — if tone×sue works in IT, does it work in healthcare?
-->

---
layout: section
---

# Appendix

---

# Appendix A: metric definitions and 16 control features

<div class="grid grid-cols-2 gap-4 mt-2">
<div>

**Evaluation metrics**

| Metric | Definition | Good |
|--------|-----------|:----:|
| **Rank IC** | Spearman ρ(pred, actual) — **primary** | > +0.03 |
| **OOS R²** | Campbell-Thompson (ŷ=0) | > 0 |
| **MAE** | Mean abs error (Platt-cal.) | lower |
| **Hit Rate** | Direction accuracy vs baseline | > base |
| **Q5−Q1** | Top − bottom quintile CAR | > 0 |

</div>
<div>

**16 control features (Model A)**

| Category | Features |
|----------|----------|
| Earnings | `sue`, `surprise_pct` |
| Firm chars | `size`, `bm`, `mom`, `vol_pre` |
| Announcement | `car_-1_1` |
| Analysts | `dispersion`, `n_analysts` |
| Call structure | `words_prep/ans/q`, `avg_ans_words`, `n_q`, `n_ans` |
| Data quality | `prior_calls_with_target` |

</div>
</div>

---

# Appendix B: full IT results (both options, all models A through D)

<div class="text-xs" style="color: #666">Option 1 = stock return vs S&P 500 (broad market benchmark). Option 2 = stock return vs IT sector index (firm-specific signal).</div>

<div class="grid grid-cols-2 gap-3 mt-1 text-xs">
<div>

**Option 1 — CAR vs S&P 500**

| Model | Rank IC | Δ vs A |
|-------|--------:|-------:|
| A (16 ctrl) | +0.0725 | — |
| B (LM ens) | +0.0704 | −0.002 |
| B* (9 LM) | +0.0042 | −0.068 |
| **B v2 LM×Ctrl** | **+0.0959** | **+0.023** |
| C (2 FB) | +0.0719 | −0.001 |
| C v2 FB×Ctrl | +0.0808 | +0.008 |
| **D Pred. Ens** | **+0.0997** | **+0.027** |

</div>
<div>

**Option 2 — CAR vs IT Sector Index**

| Model | Rank IC | Δ vs A |
|-------|--------:|-------:|
| A (16 ctrl) | +0.0778 | — |
| B (LM ens) | +0.0712 | −0.007 |
| B* (9 LM) | +0.0305 | −0.047 |
| B v2 LM×Ctrl | +0.0962 | +0.018 |
| C (2 FB) | +0.0846 | +0.007 |
| C v2 Meta-Ens | +0.0915 | +0.014 |
| **D Combined / Ens** | **+0.1031** / +0.0986 | **+0.025** / +0.021 |

</div>
</div>

<div class="mt-1 text-xs" style="color: #666">

EW = expanding window, RW = rolling 5-yr. D Ens = avg B v2 + C v2 predictions. D Combined = joint fwd sel.

</div>

---

# Appendix C: IT design choices vs full S&P 500

<div class="mt-2">

| Choice | S&P 500 (29,698) | IT (3,561) |
|--------|-----------------|-----------|
| Feature sel. (A) | Ensemble → 12/18 ctrl | All 16, no selection |
| Best algo | GradientBoosting | Ridge (raw) / XGBoost (interactions) |
| Models B/C | Rank filter + fwd sel (0 ling) | 6 strategies + interactions (v2) |
| Model D | — | Pred ensemble + combined fwd sel |
| Target training | Standard | Ranked (`rankdata`) |
| EA window | CAR[0,+1] | CAR[−1,+1], 4pm ET cutoff |
| GICS | Current | Point-in-time |
| **Linguistic alpha** | **None** | **+37% (Model D)** |

</div>

<div class="mt-1 text-xs" style="color: #666">

IT uses ranked targets + interaction features (NLP × financial state) = source of all gains. Linear models win on raw features; XGBoost wins on interactions.

</div>
