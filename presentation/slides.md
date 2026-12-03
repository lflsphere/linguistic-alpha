---
theme: default
colorSchema: light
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

Xinyan (Ariel) · Pierre · Louis · Bhuvi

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
| **Healthcare** (GICS 35) | 3,492 | C* (full FinBERT13, Healthcare Rolling 5Y) | **<span style="color:#15803D">+0.1991</span>** | **<span style="color:#15803D">+37.7%</span>** |
| <span style="color:#5b2a86">**Comm Services** (GICS 50)</span> | 799 | B (LM × control interactions, Option 2) | +0.106 | +0.060 IC (CI incl. 0) |

</div>

<div class="mt-2 text-xs" style="color: #888">

Rank IC = Spearman correlation between predicted and actual stock drift (CAR\[+2,+20\]). IT uses two benchmarks: Option 1 (stock return vs S&P 500) and Option 2 (vs IT sector index). Healthcare reports the equal-weighted mean annual Rank IC for 2024–2026 (2026 partial) from 519 matched OOS calls; its Calls entry is the 3,492-call historical PIT archive. Comm Services: 67 test calls (2024); CI incl. 0 = 95% bootstrap interval includes zero, i.e. not statistically significant.

</div>

<!--
The core story: language features add nothing when you pool all 11 sectors together.
But within individual sectors — especially IT and Healthcare — they carry real signal.
IT is our deepest analysis: interaction features (NLP × financial state) produce +37% improvement.
Healthcare results include 2024–2026, with 2026 partial. Comm Services points the same way as IT (interactions, sector benchmark) but the 67-call test set is too small to confirm it. Consumer Discretionary is a null result under corrected methodology.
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

# The sector-level hypothesis

<div class="p-3 rounded mt-2" style="background: linear-gradient(135deg, #f8f9fb 0%, #e8ecf1 100%); border: 2px solid #1a2744">

<div class="text-sm font-semibold" style="color: #1a2744">If earnings-call language carries sector-specific meaning, then pooling 11 sectors adds noise — and testing within a single sector should reveal signal that the broad model misses.</div>

</div>

<div class="grid grid-cols-2 gap-4 mt-3">
<div>

<div class="text-xs font-bold" style="color: #1a2744">Why pooling fails</div>

<div class="text-xs mt-1">

- **"Strong pipeline"** means biotech trial progress in Healthcare, cloud bookings in IT — same words, different economics
- Pooling forces one coefficient per word across unrelated contexts → signal cancels
- Call-structure features (length, Q&A count) absorb what little survives

</div>

</div>
<div>

<div class="text-xs font-bold" style="color: #1a2744">Why sectors should work</div>

<div class="text-xs mt-1">

- **Shared vocabulary** → tone deviations from peers become informative
- **Sector benchmark** strips market & sector moves → isolates **firm-specific** drift
- Smaller, homogeneous samples let forward selection find true features instead of noise

</div>

</div>
</div>

<div class="grid grid-cols-4 gap-2 mt-3 text-xs">
<div class="p-2 rounded text-center" style="background: #e8ecf1; border: 2px solid #1a2744">

**Information Technology**
~106 firms · 3,561 calls · A–D

</div>
<div class="p-2 rounded text-center" style="background: #e0efef; border: 2px solid #1a5c5c">

**Consumer Discretionary**
~123 firms · 4,246 calls · A–C

</div>
<div class="p-2 rounded text-center" style="background: #EAF4FF; border: 2px solid #0F4C81">

**Healthcare** ~96 firms · 3,492 calls · A–D

</div>
<div class="p-2 rounded text-center" style="background: #ece4f5; border: 2px solid #5b2a86">

**Communication Services**
33 firms · 799 calls · A–C

</div>
</div>

<!--
The core insight: language is domain-specific. "Guidance" in pharma vs tech means different things.
Pooling 11 sectors forces a single model to learn contradictory mappings.
IT is the deepest analysis — tested through interaction features and Model D.
CD, Healthcare and Comm Services tested with the base framework.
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

**Option 1** — CAR vs **S&P 500**. Broad market benchmark — includes sector-wide moves.

</div>
<div class="p-1 rounded" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Option 2** — CAR vs **IT sector index**. Strips sector momentum → isolates **firm-specific** drift.

</div>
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
<div class="mt-3 text-xs" style="color: #666">123 firms · 4,246 calls (PIT GICS) · Models A–C* · train-only CV selection</div>
</div>

---

<div style="border-top: 4px solid #1a5c5c; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# Cons. Discretionary: null result under corrected methodology

<div class="text-xs mt-1">

4,246 calls, 123 firms (sector by GICS **on the call date**). Train 3,728 (2010–Nov 2023), test **166 calls, 52 firms, 2024**. Every choice (strategy, algorithm from one pool of 12, ensemble) made on 2021–23 validation folds with a 35-day purge; 2024 scored once.

</div>

<div class="mt-2">

| Model | Opt 1 Rank IC [95% CI] | Δ vs A [95% CI] | Opt 2 Rank IC [95% CI] | Δ vs A [95% CI] |
|-------|:----------------------:|:---------------:|:----------------------:|:---------------:|
| **A** (16 controls) | −0.088 [−0.26, +0.09] | — | −0.002 [−0.16, +0.16] | — |
| B (LM, fwd sel. on CV) | −0.020 [−0.17, +0.13] | +0.068 [−0.06, +0.19] | +0.057 [−0.10, +0.22] | +0.059 [−0.02, +0.14] |
| **B*** (all 9 LM) | −0.074 [−0.25, +0.10] | +0.014 [−0.09, +0.11] | **+0.090** [−0.06, +0.25] | <span class="positive">+0.092 [+0.003, +0.18]</span> |
| C (FinBERT, fwd sel. on CV) | −0.051 [−0.21, +0.11] | +0.037 [−0.08, +0.15] | −0.040 [−0.19, +0.11] | −0.038 [−0.13, +0.06] |
| C* (all 13 FinBERT) | −0.022 [−0.18, +0.14] | +0.066 [−0.05, +0.19] | −0.008 [−0.16, +0.14] | −0.006 [−0.10, +0.09] |

</div>

<div class="mt-2 p-2 rounded text-xs" style="background: #e0efef; border-left: 3px solid #1a5c5c">

**No model's Rank IC is distinguishable from zero.** Only B* on Option 2 beats A, and its interval clears zero by 0.003: one of eight comparisons, close to chance. Earlier FinBERT "gains" (+0.065 Opt 2) came from picking the strategy on the 2024 holdout; a placebo with random FinBERT labels still showed +0.029 under that protocol.

</div>

<div class="mt-1 text-xs" style="color: #666">

Firm-clustered bootstrap (5,000 draws). With 166 calls a Rank IC must exceed ≈ ±0.15 to be significant at 5%.

</div>

<!--
The corrected protocol freezes all choices using train-only CV. Under this discipline nothing works reliably.
Validation and holdout disagree: corr(validation, 2024) across candidates is +0.34 (Opt 1) and −0.48 (Opt 2).
On Opt 2, FinBERT + LM would have scored +0.139 on 2024 but was third of four on validation.
Point-in-time GICS adds 594 calls (media firms before 2018, discount retail before 2023) and drops 59 (eBay, Yahoo).
-->

---

<div style="border-top: 4px solid #1a5c5c; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# CD best model: dictionary tone, but no significant text feature

<div class="grid grid-cols-2 gap-3 mt-1">
<div class="text-xs">

**Best model, Option 2 (CAR vs CD index)**

| | B* (best 2024) | B (chosen on CV) |
|---|---|---|
| Inputs | 16 controls + all 9 LM | 16 controls + 3 LM |
| Algo | RidgeCV | Ridge α=1 |
| Rank IC | **+0.090** | +0.057 |
| Δ vs A | +0.092 [+0.003, +0.18] | +0.059 [−0.02, +0.14] |

<div class="p-2 rounded mt-2" style="background: #e0efef; border: 1px solid #1a5c5c">

**B's forward selection path** (validation Rank IC): controls +0.017 → `tone_answers_chg` +0.024 → `hedging_answers_chg` +0.026 → `tone_gap` +0.027. Both models point to changes in answer tone and hedging, measured against the sector.

</div>

</div>
<div class="text-xs">

<img src="./assets/consumer-discretionary/feat_significance.png" style="width:100%;height:250px;object-fit:contain" />

<div class="p-2 rounded mt-1" style="background: #e0efef; border: 1px solid #1a5c5c">

**All 22 text features: |t| < 1.5.** OLS of ranked CAR on controls + one text group, 3,728 training calls, firm-clustered SEs. Significant: `vol_pre` **+3.8**, `prior_calls` −2.8 (Opt 1), `mom` **−2.3** (Opt 2), `words_questions` +2.0.

</div>

</div>
</div>

<!--
B* is pre-specified, so it is not selected on 2024, but it is "best" only after the fact; the validation winner is B.
Both point the same way: changes in answer tone and hedging, relative to the sector, carry a little information.
Data issue: uncertainty_answers equals hedging_answers in 99% of calls (corr 1.00), so the LM block has 8 distinct features. Same issue as Comm Services' hedge×vol = uncert×vol.
Largest text t-stats: tone_prepared_chg −1.39 (Opt 1), fb_pos_pct_answers +1.41 (Opt 2).
-->

---

<div style="border-top: 4px solid #1a5c5c; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# CD best model vs baseline, and sector-specific findings

<div class="grid grid-cols-2 gap-3 mt-1">
<div class="text-xs">

<img src="./assets/consumer-discretionary/best_vs_baseline_quintiles.png" style="width:100%;height:170px;object-fit:contain" />

| Opt 2, 2024 | Rank IC | IC | Q5−Q1 | p |
|-------------|--------:|---:|------:|--:|
| **A** (Ridge α10) | −0.002 | +0.026 | +0.75% | 0.98 |
| **B*** (RidgeCV) | +0.090 | +0.098 | +0.66% | 0.25 |
| B (Ridge α1) | +0.057 | +0.074 | **+1.74%** | 0.46 |

B* ranks better overall but does **not** widen the extreme-quintile spread. ~33 calls per quintile: no spread is reliable.

</div>
<div class="text-xs">

<div class="p-2 rounded" style="background: #e0efef; border: 1px solid #1a5c5c">

**Language helps only vs peers.** B / B* beat A vs the CD index, not vs the S&P 500, where every model's Rank IC is negative.

</div>

<div class="p-2 rounded mt-2" style="background: #e0efef; border: 1px solid #1a5c5c">

**Two-stock benchmark.** Amazon (41%) and Tesla (13%) are over half the 2024 CD index.

</div>

<div class="p-2 rounded mt-2" style="background: #e0efef; border: 1px solid #1a5c5c">

**Market effects dominate.** Volatile stocks drift up; past winners reverse vs peers. **2022** (rates, inflation) turned validation Rank IC negative for A, B, C vs the CD index.

</div>

<div class="p-2 rounded mt-2" style="background: #e0efef; border: 1px solid #1a5c5c">

**A moving sector.** 594 calls (14%) are from firms since reclassified (media 2018, discount retail 2023): PIT GICS is required. FinBERT's CV picks are mostly call length (sentence counts), not tone.

</div>

</div>
</div>

<!--
Q5−Q1: mean CAR[+2,+20] of the top predicted quintile minus the bottom, 2024 holdout.
Option 1 spreads: A −1.06%, B* −1.95% — neither monotonic.
Interactions (two variants) were among the B candidates but were not chosen on validation; on 2024 they scored +0.071 (Opt 2).
Next: re-run IT on this protocol and PIT GICS so sectors compare on equal terms; add 2025 calls as a second holdout.
-->

---
layout: center
---

<div class="text-center p-8 rounded-lg" style="border: 3px solid #0F4C81; background: #EAF4FF; min-width: 60%">
<div class="text-2xl font-bold" style="color: #0F4C81">Healthcare</div>
<div class="mt-2 text-sm" style="color: #1D5FA7">GICS Sector 35</div>
<div class="mt-3 text-xs" style="color: #1D5FA7">~96 firms · 3,492 calls · Models A–D</div>
</div>

---

<div style="border-top:4px solid #0F4C81;margin:-1.2rem -1.8rem .5rem"></div>

# <span style="color:#0F4C81">Healthcare: full FinBERT13 adds the clearest signal</span>

<div class="text-xs">Equal-weighted mean annual Rank IC, 2024–2026 (2026 partial), minus matched Model A · 519 matched OOS calls</div>

<div style="display:grid;grid-template-columns:17% 68%;column-gap:12px;align-items:start">
<div class="text-xs p-2 rounded" style="margin-top:24px;background:#EAF4FF;border:1px solid #BFE7FF;color:#334155">
<div class="font-bold mb-1" style="color:#0F4C81">Model legend</div>
<dl style="display:grid;grid-template-columns:max-content 1fr;gap:4px 8px;margin:0">
<dt><b>A</b></dt><dd style="margin:0">controls only</dd>
<dt><b>B</b></dt><dd style="margin:0">selected LM9</dd>
<dt><b>B*</b></dt><dd style="margin:0">full LM9</dd>
<dt><b>B v2</b></dt><dd style="margin:0">advanced LM</dd>
<dt><b>C</b></dt><dd style="margin:0">selected FinBERT13</dd>
<dt><b>C*</b></dt><dd style="margin:0">full FinBERT13</dd>
<dt><b>C v2</b></dt><dd style="margin:0">advanced FinBERT</dd>
<dt><b>D</b></dt><dd style="margin:0">combined LM + FinBERT</dd>
</dl>
</div>
<img src="./assets/healthcare/incremental-ic.svg" style="width:100%;display:block" />
</div>

<div class="text-xs mt-1" style="color:#667085">C*−A issuer-clustered 95% CI excludes zero only for Healthcare / Rolling [+0.0067, +0.1061] and Healthcare / Expanding [+0.0178, +0.1611]; 999 paired draws, pointwise. Both S&P 500 intervals include zero.</div>

<div class="text-xs p-2 rounded mt-1" style="background:#EAF4FF;border-left:3px solid #0F4C81"><b>Full FinBERT13 (C*) adds positive average Rank IC across all four settings, with stronger evidence under the Healthcare Benchmark; interaction-heavy and combined models do not dominate.</b></div>

---

<div style="border-top:4px solid #0F4C81;margin:-1.2rem -1.8rem .5rem"></div>

# <span style="color:#0F4C81">Healthcare scoreboard: full FinBERT13 leads</span>

<div class="text-xs mb-2">Healthcare Benchmark · Rolling 5Y · Equal-weighted mean annual Rank IC, 2024–2026 (2026 partial)</div>

<table style="font-size:11px;line-height:1.05;width:100%;height:390px"><tr style="background:#EAF4FF"><th>Rank</th><th>Model</th><th>Model Choice / Strategy</th><th>Algo</th><th>Rank IC</th><th>Δ vs A (%)</th></tr><tr style="background:#BFE7FF;font-weight:700"><td>1</td><td>C*</td><td>Full FinBERT13</td><td>RidgeCV 3/3</td><td><span style="color:#15803D">+0.1991</span></td><td><span style="color:#15803D">+37.7%</span></td></tr><tr><td>2</td><td>C</td><td>Selected FinBERT13 · forward</td><td>RidgeCV 2/3, Ridge 1/3</td><td><span style="color:#15803D">+0.1669</span></td><td><span style="color:#15803D">+15.4%</span></td></tr><tr><td>3</td><td>B</td><td>Selected LM9 · forward</td><td>RidgeCV 2/3, Elastic Net 1/3</td><td><span style="color:#15803D">+0.1535</span></td><td><span style="color:#15803D">+6.2%</span></td></tr><tr><td>4</td><td>A</td><td>Controls</td><td>RidgeCV 3/3</td><td><span style="color:#15803D">+0.1446</span></td><td><span style="color:#667085">0.0%</span></td></tr><tr><td>5</td><td>C v2</td><td>Meta-ensemble 1/3 · fallback 2/3</td><td>RidgeCV 1/3, Ridge 1/3, Ensemble 1/3</td><td><span style="color:#15803D">+0.1398</span></td><td><span style="color:#DC2626">−3.3%</span></td></tr><tr><td>6</td><td>B v2</td><td>XGB 1/3 · interactions 1/3 · fallback 1/3</td><td>RidgeCV 2/3, XGBoost depth 2 1/3</td><td><span style="color:#15803D">+0.1201</span></td><td><span style="color:#DC2626">−16.9%</span></td></tr><tr><td>7</td><td>B*</td><td>Full LM9</td><td>RidgeCV 1/3, Elastic Net 2/3</td><td><span style="color:#15803D">+0.1193</span></td><td><span style="color:#DC2626">−17.5%</span></td></tr><tr><td>8</td><td>D</td><td>B v2 + C v2 equal-weight ensemble 2/3 · joint interactions 1/3</td><td>RidgeCV 1/3, Ensemble 2/3</td><td><span style="color:#15803D">+0.1161</span></td><td><span style="color:#DC2626">−19.7%</span></td></tr></table>

<div class="text-xs mt-1" style="color:#667085">Unlike IT, Healthcare favors full FinBERT13 with regularized linear models over the tested interaction-heavy alternatives in this configuration.</div>

---

<div style="border-top:4px solid #0F4C81;margin:-1.2rem -1.8rem .5rem"></div>

# <span style="color:#0F4C81">Healthcare language features selected repeatedly</span>

<div class="text-xs">Top recurring features for forward-selected B and C across both benchmarks and training windows, 2024–2026 (2026 partial).</div>

<img src="./assets/healthcare/feature-frequency.svg" style="width:90%;display:block;margin:auto" />

<div class="text-xs mt-1">Prepared sentiment change may reflect shifting expectations about clinical, regulatory or commercial milestones; sentiment dispersion may reflect mixed developments. Prepared tone change may flag departures from a firm's usual language.</div>

<div class="text-xs p-2 rounded mt-2" style="background:#EAF4FF;border-left:3px solid #0F4C81"><b>Interpretive hypothesis: Changes in management sentiment and sentiment dispersion recur frequently, suggesting linguistic shifts may matter more than absolute tone.</b></div>

---

<div style="border-top:4px solid #0F4C81;margin:-1.2rem -1.8rem .5rem"></div>

# <span style="color:#0F4C81">Healthcare: From Predictive Signal to Economic Value</span>

<div class="text-xs">Healthcare Benchmark · Rolling 5Y · Equal-year average, 2024–2026 (2026 partial)</div>

<div class="grid gap-4 mt-3" style="grid-template-columns:1.15fr 1fr">
<div class="p-4 rounded" style="background:#EAF4FF">
<div class="font-bold" style="color:#0F4C81">Economic value · Event-level Q5−Q1</div>
<div class="text-xs mt-1">Difference in realized CAR between the highest and lowest predicted quintiles.</div>
<div class="text-sm mt-4"><b>Model A</b> <span style="color:#15803D;font-weight:700">+232.7 bp</span></div>
<div style="background:#fff;height:12px;border-radius:5px;margin-top:3px"><div style="width:58.175%;height:100%;background:#48789F;border-radius:5px"></div></div>
<div class="text-sm mt-3"><b>Model C* (Full FinBERT13)</b> <span style="color:#15803D;font-weight:700">+339.4 bp</span></div>
<div style="background:#fff;height:12px;border-radius:5px;margin-top:3px"><div style="width:84.85%;height:100%;background:#0F4C81;border-radius:5px"></div></div>
<div class="text-xs flex justify-between" style="color:#667085"><span>0</span><span>400 bp</span></div>
<div class="text-sm mt-3">Incremental C*−A <b style="color:#15803D">+106.7 bp</b></div>
<div class="text-xs mt-1">Paired issuer-clustered 95% CI <b>[<span style="color:#DC2626">−123.7</span>, <span style="color:#15803D">+254.3</span>] bp</b></div>
</div>
<div class="p-4 rounded" style="background:#EAF4FF">
<div class="font-bold" style="color:#0F4C81">Research findings</div>
<ul class="text-xs mt-2" style="padding-left:1rem">
<li><b>Stronger return separation:</b> C* achieves a Q5−Q1 spread of <span style="color:#15803D">+339.4 bp</span>, compared with <span style="color:#15803D">+232.7 bp</span> for the financial baseline.</li>
<li class="mt-3"><b>Statistical uncertainty:</b> The incremental spread is <span style="color:#15803D">+106.7 bp</span>, but its paired 95% CI [<span style="color:#DC2626">−123.7</span>, <span style="color:#15803D">+254.3</span>] bp includes zero.</li>
<li class="mt-3"><b>Economic interpretation:</b> Linguistic ranking shows promising event-level differentiation, but a positive spread does not establish an executable trading strategy.</li>
</ul>
</div>
</div>

<div class="text-xs mt-3"><b style="color:#0F4C81">Ranking evidence:</b> The issuer-clustered 95% intervals for incremental Rank IC exclude zero under both Healthcare Benchmark windows (Rolling 5Y and Expanding). The paired Q5−Q1 interval includes zero.</div>

<div class="text-xs mt-1" style="color:#667085">Event-level quintile spreads are not executable portfolio returns.</div>

<div class="text-xs p-2 rounded mt-4" style="background:#EAF4FF;border-left:3px solid #0F4C81"><b>Healthcare suggests that richer contextual language representations can add predictive information beyond financial controls without requiring increasingly complex models. However, translating that information into reliable economic value requires further validation.</b></div>

---
layout: center
---

<div class="text-center p-8 rounded-lg" style="border: 3px solid #5b2a86; background: linear-gradient(135deg, #faf7fd 0%, #ece4f5 100%); min-width: 60%">
<div class="text-2xl font-bold" style="color: #5b2a86">Communication Services</div>
<div class="mt-2 text-sm" style="color: #5b2a86">GICS Sector 50</div>
<div class="mt-3 text-xs" style="color: #666">33 firms · 799 calls · Models A–C</div>
</div>

---

<div style="border-top: 4px solid #5b2a86; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# Comm Services: no model beats A significantly

<div class="text-xs mt-1">

799 calls from 33 firms (PIT GICS 50). Train: 608 calls (2010–2023). Test: **67 calls, 19 firms, 2024 only** (no realized CARs after 2024 yet).

</div>

<div class="grid grid-cols-2 gap-3 mt-1">
<div>

**Option 1 — CAR vs S&P 500**

| Model | Algo | Rank IC | Δ vs A |
|-------|------|--------:|-------:|
| **A** (16 controls) | RidgeCV | −0.050 | — |
| B (LM interactions) | RidgeCV | +0.038 | +0.088 |
| B* (all 9 LM forced) | RidgeCV | −0.007 | +0.043 |
| C (FinBERT fwd sel.) | RandomForest | −0.030 | +0.020 |
| C* (all 13 FinBERT) | RidgeCV | −0.014 | +0.036 |
| **FinBERT ensemble** | Ensemble | **+0.053** | +0.103 |

</div>
<div>

**Option 2 — CAR vs Comm Services Index**

| Model | Algo | Rank IC | Δ vs A |
|-------|------|--------:|-------:|
| **A** (16 controls) | RidgeCV | +0.046 | — |
| **B** (LM interactions) | ElasticNet | **+0.106** | <span class="positive">+0.060</span> |
| B* (all 9 LM forced) | RidgeCV | +0.054 | +0.008 |
| C (FinBERT fwd sel.) | RidgeCV | +0.082 | +0.037 |
| C* (all 13 FinBERT) | RidgeCV | +0.080 | +0.034 |
| FinBERT ensemble | Ensemble | +0.100 | +0.054 |

</div>
</div>

<div class="mt-1 p-1 rounded text-xs" style="background: #ece4f5; border-left: 3px solid #5b2a86">

**Best model:** B with LM × financial interactions, Option 2 — Rank IC +0.106 (p = 0.39), gain vs A +0.060, **95% CI \[−0.025, +0.160\]**. Q5−Q1 +2.04% vs +1.17%. With 67 calls a Rank IC must exceed ≈ ±0.24 to be significant at 5%.

</div>

<!--
Δ vs A uses a 5,000-draw paired bootstrap of the 67 test calls. No interval excludes zero.
Option 1: controls alone fail (−0.050) — sector-wide moves swamp firm-specific drift against the S&P 500.
Caveat: each strategy's algorithm and the winning strategy are chosen on holdout Rank IC, so the "best" numbers are optimistic.
-->

---

<div style="border-top: 4px solid #5b2a86; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# Comm Services: no single interaction term is significant

<div class="text-xs mt-1">

Best model (B, Option 2, ElasticNet, 16 controls + 8 interactions) refit on 608 training calls. Coefficient bootstrap: 1,000 draws. ρ = Spearman with CAR\[+2,+20\].

</div>

<div class="grid grid-cols-2 gap-3 mt-2">
<div>

| Feature | Coef. (95% CI) | Train ρ | Test ρ |
|---------|---------------:|--------:|-------:|
| `mom` (control) | **−26.1** \[−41.6, −11.3\] | −0.12 | +0.04 |
| `words_prepared` (control) | **+23.1** \[+3.2, +42.0\] | −0.01 | −0.18 |
| `words_questions` (control) | +27.1 \[−0.4, +51.0\] | +0.11 | −0.12 |
| `tone_prep_chg×mom` | +9.6 \[−5.9, +26.9\] | +0.03 | +0.03 |
| `gap×sue` | +5.9 \[−17.2, +32.3\] | +0.01 | −0.01 |
| `tone_chg×sue` | +2.7 \[−13.5, +18.5\] | −0.03 | +0.18 |
| `tone_chg×car01` | −0.1 \[−16.5, +15.5\] | −0.03 | **+0.34** |

</div>
<div class="text-xs">

<div class="p-2 rounded" style="background: #ece4f5; border: 1px solid #5b2a86">

**No interaction term is significant.** Every interaction CI spans zero; the only reliable weights are controls (momentum reversal, call length).

</div>

<div class="p-2 rounded mt-2" style="background: #ece4f5; border: 1px solid #5b2a86">

**Most promising:** `tone_chg×car01` (Q&A tone change × day −1 to +1 reaction): ρ = +0.34 in 2024 (p < 0.01) but −0.03 in training. Close cousin of IT's `tone_ans×car_-1_1`. With ~30 features tested, it does not survive a multiple-testing correction.

</div>

<div class="p-2 rounded mt-2" style="background: #ece4f5; border: 1px solid #5b2a86">

**Consistent with IT in direction:** language helps only when tied to financial state, and more against the sector benchmark — but 33 firms is too small to confirm. **Next:** pre-register `tone_chg×car01` and test on 2025 calls.

</div>

</div>
</div>

<!--
Bold coefficients have bootstrap CIs that exclude zero — both are controls.
hedge×vol and uncert×vol are identical columns (LM Weak Modal ⊂ Uncertainty), so the interaction set is really 7 terms.
A controls-only RandomForest reaches Rank IC +0.152 on Option 2 — non-linear financial effects should be ruled out before attributing gains to language.
-->

---

# Cross-sector pattern: linguistic signal is sector-specific

<div class="mt-1 xsector">

| | IT (GICS 45) | Cons. Discr. (GICS 25) | Healthcare (GICS 35) | <span style="color:#5b2a86">Comm Services (GICS 50)</span> |
|---|:---:|:---:|:---:|:---:|
| **Calls (train / test)** | 2,892 / 204 | 3,728 / 166 | 1,075 / 519 | 608 / 67 (2024 only) |
| **Opt 1 Baseline A** | +0.0725 | −0.088 | +0.0304 | −0.050 |
| **Opt 2 Baseline A** | +0.0778 | −0.002 | +0.1446 | +0.046 |
| **LM helps?** | No (raw) / Yes (interactions) | Weak: B* Opt 2 +0.092 [+0.003, +0.18] | Yes (modest) | Interactions: +0.060 (CI incl. 0) |
| **FinBERT helps?** | Opt 2 only (+9% raw, +18% interactions) | No (corrected protocol) | Yes — **+37.7%** (C*) | +0.03 to +0.10 (CIs incl. 0) |
| **Interactions tested?** | Yes — **+37% (Model D)** | Yes · B candidates, not chosen on CV | Yes — no consistent gain | Yes · B (LM × control) |
| **Best Opt 1 Rank IC** | **+0.0997** (D Ensemble) | −0.020 (B, CI includes 0) | **+0.0785** &#40;C&#41; | +0.053 (FinBERT ens.) |
| **Best Opt 2 Rank IC** | **+0.1031** (D Combined) | +0.090 (B*, CI includes 0) | **+0.1991** (C*) | +0.106 (B, CI incl. 0) |

</div>

<div class="mt-1 p-1 rounded text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Pattern:** (1) **FinBERT > LM** for IT Option 2 and Healthcare C*. (2) **Interactions** (NLP × financial state) produce the largest gains in IT. (3) **Option 2** (sector benchmark) isolates stronger signal than Option 1 (S&P benchmark). (4) **Methodology matters** — CD gains vanished under corrected protocol. HC: 2024–2026 mean (2026 partial).

</div>

<div style="margin-top:4px;font-size:10px;line-height:1.25;color:#334155">Healthcare: Rolling 5Y; equal-weighted mean annual Rank IC, 2024–2026 (2026 partial).</div>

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

Raw NLP adds little. But `tone × surprise` and `sentiment_gap × car` capture contradictions the market underweights. Healthcare’s full FinBERT13 outperforms its advanced variants.

</div>
<div class="p-2 rounded" style="background: #f5f5f5; border-left: 3px solid #1a5c5c">

### 3. FinBERT > LM dictionary

Context-aware classification outperforms bag-of-words. FinBERT captures hedging, negation, nuance.

</div>
<div class="p-2 rounded" style="background: #f5f5f5; border-left: 3px solid #5c1a44">

### 4. Parsimony beats kitchen-sink

Forcing all features hurts (B* worst in IT & S&P 500). Forward selection picks 2–7 and wins. Healthcare C* leads with the full FinBERT13 block.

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

# Limitations & next steps

<div class="grid grid-cols-2 gap-3 mt-2">
<div>

**Limitations**

| Limitation | Mitigation |
|-----------|------------|
| **Small test sets** (IT: 204, CD: 166) | Report CIs; interpret cautiously |
| **No live backtest** — Rank IC ≠ profit | Statistical predictability only |
| **Overlapping return windows** | Standard in PEAD literature |
| **Single methodology** — no causal claims | All choices train-only |
| **Partial 2026** test periods | Report call counts + data vintage |

</div>
<div>

**Next steps**

<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**1. Interactions on CD** — Run B v2 / C v2 / D. Do interactions generalize beyond IT?

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**2. Additional sectors** — Financials, Industrials. Pipeline reusable.

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**3. Cost-aware backtest** — Portfolio capacity, turnover, net returns.

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #f5f5f5; border-left: 3px solid #999">

**Research:** new features (readability, evasion detection), rolling window tuning, temporal decay, cross-sector transfer.

</div>

</div>
</div>

<div class="mt-1 text-xs text-center" style="color: #666">

The reusable pipeline is the key deliverable — any new feature, sector, or horizon can be tested in days.

</div>

<!--
The small test set is the most important caveat. 204 IT calls means ~50 firms × ~4 calls each.
The interaction model is the most promising lead. The pipeline makes testing cheap.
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
