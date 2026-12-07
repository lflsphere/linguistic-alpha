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

<div style="display:flex;flex-direction:column;align-items:center;justify-content:center;height:100%;background:#e9ecef;margin:-1.2rem -1.8rem;padding:2rem">

<div style="background:rgba(255,255,255,0.75);border:1px solid rgba(0,0,0,0.1);border-radius:14px;padding:2.2rem 3.5rem;text-align:center;box-shadow:0 4px 20px rgba(0,0,0,0.06)">

<div style="font-size:2.5rem;font-weight:700;color:#222;line-height:1.1;letter-spacing:-0.02em">Linguistic Alpha<br/>from Earnings Calls</div>

<div style="margin-top:1rem;width:80px;height:3px;background:#555;border-radius:2px;margin-left:auto;margin-right:auto"></div>

<div style="margin-top:1rem;font-size:0.95rem;color:#555;line-height:1.6;font-style:italic">Can linguistic features from earnings calls<br/>predict post-earnings announcement drift?</div>

</div>

<div style="margin-top:2rem;display:flex;gap:1.2rem;font-size:0.75rem;color:#333">
<div style="text-align:center;padding:0.4rem 0.9rem;background:rgba(255,255,255,0.8);border:1px solid rgba(0,0,0,0.12);border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,0.04)"><div style="font-weight:600">Xinyan Wang</div></div>
<div style="text-align:center;padding:0.4rem 0.9rem;background:rgba(255,255,255,0.8);border:1px solid rgba(0,0,0,0.12);border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,0.04)"><div style="font-weight:600">Pierre Pujol</div></div>
<div style="text-align:center;padding:0.4rem 0.9rem;background:rgba(255,255,255,0.8);border:1px solid rgba(0,0,0,0.12);border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,0.04)"><div style="font-weight:600">Louis Lafond</div></div>
<div style="text-align:center;padding:0.4rem 0.9rem;background:rgba(255,255,255,0.8);border:1px solid rgba(0,0,0,0.12);border-radius:8px;box-shadow:0 1px 4px rgba(0,0,0,0.04)"><div style="font-weight:600">Bhuvi Ghosh</div></div>
</div>

<div style="margin-top:0.8rem;font-size:0.65rem;color:#888">Mentor: Andrea Fabbricatore · Orchid AI</div>

</div>

<!--
Welcome to our capstone presentation on linguistic alpha from earnings calls.
We tested whether the language used in earnings calls — tone, hedging, sentiment —
predicts post-call stock drift beyond what financial controls already capture.
We analyzed the full S&P 500, then four individual sectors: IT, Consumer Discretionary, Healthcare, and Communication Services.
-->

---

# Executive summary & sponsor objectives

<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:6px;height:90%">
<div style="display:flex;flex-direction:column">

**Sponsor objective:**

<div style="margin-top:6px">

Orchid AI asked whether **natural language processing on earnings calls** can generate tradeable alpha for systematic equity strategies — beyond what standard financial controls already predict.

</div>

<div class="p-2 rounded" style="background: #e8ecf1; border-left: 3px solid #1a2744;margin-top:12px">

**Deliverables:**

1. Reusable, end-to-end research pipeline (WRDS → model table → evaluation)
2. Sector-by-sector analysis across IT, Consumer Discretionary, Healthcare, and Communication Services
3. Novel interaction feature framework (NLP × financial state)

</div>

</div>
<div style="display:flex;flex-direction:column">

**What we built this semester:**

<div class="p-2 rounded mt-1 text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

- **End-to-end pipeline** — 14 WRDS tables across 4 databases → 29,698 S&P 500 earnings calls (2010–2026), 54 columns per call
- **Two NLP approaches** — Loughran-McDonald dictionary (9 features) and FinBERT transformer (13 features, 2.7M sentences on GPU)
- **Interaction features** — NLP × financial state variables (tone × earnings surprise, sentiment × return)
- **Modeling framework** — expanding & rolling window CV, forward feature selection, algorithm search (Ridge, ElasticNet, XGBoost, GBM, RF)

</div>

<div class="p-2 rounded mt-2 text-xs" style="background: #f5f5f5; border-left: 3px solid #999">

**Four sectors analyzed** — IT (3,561 calls), Consumer Discretionary (4,246), Healthcare (3,492), Communication Services (799)

</div>

</div>
</div>

<!--
Two-minute overview for the sponsor. This is an introductory framing slide.
The reusable pipeline is the main deliverable — any new feature, sector, or horizon can be tested in days.
Results come in the sector-specific slides that follow.
-->

---
background: '#f5f5f5'
---

# Data sources & dataset creation

<div style="display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:4px;height:85%">
<div style="display:flex;flex-direction:column;gap:6px">

<div style="font-size:0.65rem;font-weight:700;color:#333;border-bottom:2px solid #555;padding-bottom:2px">Source: Four WRDS Databases, 14 Tables</div>

<div style="display:grid;grid-template-columns:1fr 1fr;gap:6px">

<div style="background:#f8f9fb;border-radius:6px;padding:6px 8px;border-left:3px solid #666">
<div style="font-size:0.6rem;font-weight:700;color:#333">CIQ (S&P Capital IQ)</div>
<div style="font-size:0.5rem;color:#555;margin-top:2px">Transcripts — text, speakers, dates</div>
<div style="font-size:0.45rem;color:#888;margin-top:1px;font-family:monospace">wrds_transcript_detail, _person</div>
</div>

<div style="background:#f8f9fb;border-radius:6px;padding:6px 8px;border-left:3px solid #666">
<div style="font-size:0.6rem;font-weight:700;color:#333">CRSP</div>
<div style="font-size:0.5rem;color:#555;margin-top:2px">Returns, S&P 500 membership, permno→gvkey</div>
<div style="font-size:0.45rem;color:#888;margin-top:1px;font-family:monospace">dsf, dsi, stkdelists, msp500list</div>
</div>

<div style="background:#f8f9fb;border-radius:6px;padding:6px 8px;border-left:3px solid #666">
<div style="font-size:0.6rem;font-weight:700;color:#333">Compustat</div>
<div style="font-size:0.5rem;color:#555;margin-top:2px">Quarterly fundamentals, GICS codes</div>
<div style="font-size:0.45rem;color:#888;margin-top:1px;font-family:monospace">fundq, co_hgic</div>
</div>

<div style="background:#f8f9fb;border-radius:6px;padding:6px 8px;border-left:3px solid #666">
<div style="font-size:0.6rem;font-weight:700;color:#333">I/B/E/S</div>
<div style="font-size:0.5rem;color:#555;margin-top:2px">Analyst estimates, EPS, earnings surprise</div>
<div style="font-size:0.45rem;color:#888;margin-top:1px;font-family:monospace">actu_epsus, statsumu_epsus, surpsum</div>
</div>

</div>

<div style="font-size:0.45rem;color:#777;margin-top:2px">+ ICLINK (permno→IBES ticker) · wrdsapps.ibcrsphist · Fama-French daily factors</div>

<div style="background:#e9e9e9;border-radius:4px;padding:5px 8px;font-size:0.52rem;margin-top:auto">
<b>Safeguards:</b> unadjusted I/B/E/S · delisting returns · point-in-time GICS (13% reclassified) · date-validated identity joins
</div>

</div>
<div style="display:flex;flex-direction:column;gap:4px">

<div style="font-size:0.65rem;font-weight:700;color:#333;border-bottom:2px solid #555;padding-bottom:2px">Pipeline: WRDS → One Row per Earnings Call</div>

<div style="flex:1;display:flex;align-items:center;justify-content:center">

```mermaid
flowchart TD
    A["WRDS Pull"] --> B["Panel Build"]
    B --> C["Returns"]
    B --> T["Transcripts"]
    T --> LM["LM Dictionary"]
    T --> FB["FinBERT"]
    C --> E["Merge"]
    LM --> E
    FB --> E
    E --> F["Sector Filter"]
```

</div>

<div style="display:flex;gap:6px;margin-top:auto">
<div style="flex:1;background:#444;color:white;border-radius:4px;padding:5px 8px;text-align:center">
<div style="font-size:0.85rem;font-weight:700">29,698</div>
<div style="font-size:0.42rem;opacity:0.85">earnings calls · 2010–2026</div>
</div>
<div style="flex:1;background:#444;color:white;border-radius:4px;padding:5px 8px;text-align:center">
<div style="font-size:0.85rem;font-weight:700">54</div>
<div style="font-size:0.42rem;opacity:0.85">columns per call</div>
</div>
<div style="flex:1;background:#444;color:white;border-radius:4px;padding:5px 8px;text-align:center">
<div style="font-size:0.85rem;font-weight:700">2.7M</div>
<div style="font-size:0.42rem;opacity:0.85">sentences scored (GPU)</div>
</div>
</div>

</div>
</div>

<!--
The pipeline runs on a GCP VM. FinBERT scoring of ~2.7M sentences needs a T4 GPU.
Point-in-time GICS is critical — 13% of S&P 500 firms changed GICS sector after 2010.
Using today's classification would introduce look-ahead bias.
All queries listed in data/wrds_pull.py::QUERIES.
-->

---

# Baseline model: 16 control features (Model A)

<div class="grid grid-cols-2 gap-4 mt-1">
<div>

<div class="compact-table">

| Feature | What it captures | Why it matters for PEAD |
|---------|-----------------|----------------------|
| <b>SUE</b> | EPS beat/miss scaled by price | Primary PEAD driver — larger surprises → stronger drift |
| <b>Surprise %</b> | Raw % beat/miss of consensus | Complements SUE when price levels vary across firms |
| <b>Firm size</b> | Log market cap on call date | Small caps drift more — less coverage, slower price discovery |
| <b>Book-to-market</b> | Book equity ÷ market cap (lagged 1Q) | Value stocks show stronger post-earnings drift |
| <b>Momentum</b> | Prior 12-month return (skip last month) | Trending stocks continue drifting in the same direction |
| <b>Pre-call volatility</b> | Std dev of returns, 60 days pre-call | High-vol stocks have noisier signals — controls for uncertainty |
| <b>CAR[−1,+1]</b> | Announcement-window return | Initial reaction — drift often continues the first move |
| <b>Analyst dispersion</b> | Disagreement among EPS estimates | More disagreement → more drift as uncertainty resolves |
| <b>Analyst count</b> | Number of covering analysts | Fewer analysts → slower info incorporation → more drift |
| <b>Call structure</b> | Word counts, Q&A counts (6 features) | Controls for transcript length so NLP isn't a proxy for call size |
| <b>Prior calls</b> | Historical calls with valid target | Data quality — longer history gives more stable estimates |

</div>

</div>
<div>

<div class="rounded" style="background:#e8ecf1;padding:6px 8px;font-size:0.6rem;border-left:3px solid #1a2744">
<b>Purpose of Model A:</b> The <b>baseline</b> that Models B–D must beat — if NLP doesn't improve over these 16 controls, language adds no predictive value.
</div>

<div style="font-size:0.68rem;line-height:1.3;margin-top:6px">

| Category | Features | Source |
|----------|----------|--------|
| Earnings | `sue`, `surprise_pct` | I/B/E/S |
| Firm characteristics | `size`, `bm`, `mom`, `vol_pre` | CRSP, Compustat |
| Announcement | `car_-1_1` | CRSP |
| Analyst coverage | `dispersion`, `n_analysts` | I/B/E/S |
| Call structure | 6 transcript length features | CIQ transcripts |
| Data quality | `prior_calls_with_target` | Panel join |

</div>

<div class="rounded mt-2" style="background:#f0f0f0;padding:6px 8px;font-size:0.6rem">
<b>Why these 16?</b> Standard PEAD predictors from the finance literature (earnings surprise, size, value, momentum, volatility, analyst coverage) plus call-structure controls that absorb variation in transcript length and Q&A depth — ensuring language features capture <b>content</b>, not just <b>volume of words</b>. All features are point-in-time.
</div>

<div class="rounded mt-1" style="background:#f0f0f0;padding:6px 8px;font-size:0.6rem">
<b>Construction:</b> SUE and analyst data from I/B/E/S estimates vs actuals. Size, momentum, volatility from CRSP daily returns. Book-to-market from Compustat equity ÷ CRSP market cap, lagged one quarter. Call structure parsed from Capital IQ transcripts.
</div>

</div>
</div>

---

# Can earnings-call language predict post-call stock drift?

<div class="grid grid-cols-2 gap-4 mt-3">
<div>

**The question:**

Can earnings-call *language* predict post-call stock drift beyond financial controls?

**Post-Earnings Announcement Drift (PEAD)**

$$\text{CAR}[+2,+20] = \sum_{t=2}^{20} (r_{i,t} - r_{\text{bench},t})$$

Cumulative abnormal return from day +2 to +20, skipping announcement window.

</div>
<div>

**Model hierarchy: each adds a layer of language**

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

# Two NLP approaches: dictionary vs transformer

<div class="grid grid-cols-2 gap-2" style="margin-top:2px">
<div class="rounded" style="border: 1px solid #e0e0e0;padding:4px">

<div style="font-size:9px;font-weight:bold;color:#1a2744">Approach 1: Loughran-McDonald Dictionary — 9 features ⚠ No context</div>
<div style="font-size:8px;color:#666;margin-bottom:2px">Finance-specific word lists on prepared remarks (scripted) and Q&A (live).</div>

<div class="compact-table">

| # | Feature | Measures |
|:-:|---------|----------|
| 1 | `tone_prepared` | Net tone in prepared remarks |
| 2 | `tone_answers` | Net tone in Q&A answers |
| 3 | `hedging_prepared` | Weak-modal words in prepared |
| 4 | `hedging_answers` | Weak-modal words in Q&A |
| 5 | `uncertainty_answers` | Uncertainty words in Q&A |
| 6 | `tone_gap` | Tone shift: prepared − Q&A |
| 7 | `tone_prepared_chg` | Δ prepared tone vs prior 4 calls |
| 8 | `tone_answers_chg` | Δ Q&A tone vs prior 4 calls |
| 9 | `hedging_answers_chg` | Δ Q&A hedging vs prior 4 calls |

</div>
</div>
<div class="rounded" style="border: 1px solid #e0e0e0;padding:4px">

<div style="font-size:9px;font-weight:bold;color:#1a2744">Approach 2: FinBERT Transformer — 13 features ✓ Context-aware</div>
<div style="font-size:8px;color:#666;margin-bottom:2px">Sentence-level pos/neg/neutral. ~2.7M sentences on GPU.</div>

<div class="compact-table">

| # | Feature | Measures |
|:-:|---------|----------|
| 1 | `fb_sent_prepared` | Mean sentiment, prepared |
| 2 | `fb_sent_answers` | Mean sentiment, Q&A |
| 3 | `fb_pos_pct_prepared` | % positive sentences, prep |
| 4 | `fb_neg_pct_prepared` | % negative sentences, prep |
| 5 | `fb_pos_pct_answers` | % positive sentences, Q&A |
| 6 | `fb_neg_pct_answers` | % negative sentences, Q&A |
| 7 | `fb_sent_std_prepared` | Sentiment std dev, prep |
| 8 | `fb_sent_std_answers` | Sentiment std dev, Q&A |
| 9 | `fb_sent_gap` | Sentiment shift: Q&A − prep |
| 10 | `fb_sent_prepared_chg` | Δ prep sentiment vs prior |
| 11 | `fb_sent_answers_chg` | Δ Q&A sentiment vs prior |
| 12 | `fb_n_sent_prepared` | Sentence count, prepared |
| 13 | `fb_n_sent_answers` | Sentence count, Q&A |

</div>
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

<div class="text-xs font-bold mb-0" style="color: #1a2744">CV Strategy 1: Expanding Window — training grows each fold</div>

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

<div class="text-xs font-bold mb-0" style="color: #1a2744">CV Strategy 2: Rolling 5-Year Window — fixed-size, recent data only</div>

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

<div class="text-xs font-bold" style="color: #1a2744">Problem: Why pooling fails</div>

<div class="text-xs mt-1">

- **"Strong pipeline"** means biotech trial progress in Healthcare, cloud bookings in IT — same words, different economics
- Pooling forces one coefficient per word across unrelated contexts → signal cancels
- Call-structure features (length, Q&A count) absorb what little survives

</div>

</div>
<div>

<div class="text-xs font-bold" style="color: #1a2744">Solution: Why sectors should work</div>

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

# IT baseline: raw language features add little

<div class="text-xs mt-1">3,561 IT calls, ~106 firms (PIT GICS 45). Train: 2,892 (2010–2023). Test: 204 (2024–2026, evaluated once).</div>

<div class="grid grid-cols-2 gap-4 mt-2">
<div>

<div class="text-xs font-bold" style="color: #1a2744">Option 1: CAR vs S&P 500</div>

| Model | Selection | Algo | Rank IC | Δ vs A |
|-------|-----------|------|--------:|-------:|
| **A** (16 controls) | — | RidgeCV | +0.0725 | — |
| B (LM) | Fwd selection | Ensemble | +0.0704 | −0.002 |
| <b>B*</b> (all 9 LM) | All forced | RidgeCV | +0.0042 | −0.068 |
| C (FinBERT) | Fwd selection | RidgeCV | +0.0719 | −0.001 |
| C* (all 13 FB) | All forced | RidgeCV | +0.0565 | −0.016 |

</div>
<div>

<div class="text-xs font-bold" style="color: #1a2744">Option 2: CAR vs IT Sector Index</div>

| Model | Selection | Algo | Rank IC | Δ vs A |
|-------|-----------|------|--------:|-------:|
| **A** (16 controls) | — | RidgeCV | +0.0778 | — |
| B (LM) | Fwd selection | Ensemble | +0.0712 | −0.007 |
| <b>B*</b> (all 9 LM) | All forced | RidgeCV | +0.0305 | −0.047 |
| **C** (FinBERT) | Fwd selection | RidgeCV | **+0.0846** | <span class="positive">+0.007</span> |
| C* (all 13 FB) | All forced | Ridge | +0.0646 | −0.013 |

</div>
</div>

<div class="mt-2 p-2 rounded text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Takeaway:** LM word counts add nothing. FinBERT shows +9% only under Option 2 (sector benchmark strips sector-wide noise). Forcing all features (<b>B*</b>, C*) is worse than selection — overfitting on 3,500 observations. Can interactions do better?

</div>

<!--
Six LM strategies tested (forward selection, interactions, residualized tone, PCA, all forced, single-feature ensemble). None beat Model A.
FinBERT forward selection picks fb_neg_pct_answers and fb_n_sent_prepared for Option 2.
Linear models (Ridge/ElasticNet) dominate on this sample size — trees overfit ~3,500 observations.
B* results: Opt 1 +0.0042 (−0.068 vs A), Opt 2 +0.0305 (−0.047 vs A).
-->

---

<div style="border-top: 4px solid #1a2744; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# IT feature selection: interaction features unlock the signal

<div class="text-xs mt-0">Language features that add nothing alone become powerful when <b>multiplied by financial variables</b> — capturing <i>contradictions</i> like optimistic tone after a negative earnings surprise.</div>

<div class="text-xs font-bold mt-1" style="color: #1a2744">Why interactions matter:</div>
<div style="font-size:0.6rem;color:#444;margin-top:2px">Raw NLP features (tone, sentiment) are noisy alone. Multiplied by financial state variables (earnings surprise, volatility, announcement return), they capture <b>contradictions</b> the market underweights — e.g., optimistic tone after a negative surprise signals management spin.</div>

<div class="grid grid-cols-2 gap-3 mt-2">
<div>

<div class="text-xs font-bold" style="color: #1a2744">Option 1: D Ensemble (B v2 + C v2)</div>

<div class="compact-table">

| Model | Feature | Captures |
|-------|---------|----------|
| **B v2** | `tone_ans × car_-1_1` | Tone contradicting announcement return |
| **B v2** | `tone_prep × sue` | Scripted tone vs earnings surprise |
| **C v2** | `fb_std_prep × vol_pre` | Sentiment volatility in risky stocks |
| **C v2** | `fb_gap × sue` | Sentiment shift vs earnings surprise |

</div>

<div style="font-size:0.55rem;color:#666;margin-top:2px">2 LM + 2 FB → prediction ensemble. Rank IC <b>+0.0997</b> (+37% vs A)</div>

</div>
<div>

<div class="text-xs font-bold" style="color: #1a2744">Option 2: D Combined (joint fwd sel)</div>

<div class="compact-table">

| # | Feature | Captures |
|:-:|---------|----------|
| 1 | `tone_ans × vol_pre` | Tone in volatile stocks |
| 2 | `fb_gap × car_-1_1` | Sentiment shift vs announcement return |
| 3 | `fb_neg_ans × sue` | Negativity vs earnings surprise |
| 4 | `fb_std_ans × sue` | Sentiment volatility vs surprise |
| 5–7 | `fb_{pos,neg,std} × surp_pct` | Sentiment vs surprise magnitude |

</div>

<div style="font-size:0.55rem;color:#666;margin-top:2px">1 LM + 6 FB → single XGBoost. Rank IC <b>+0.1031</b> (+33% vs A)</div>

</div>
</div>

<div class="mt-1 p-1 rounded text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**Key insight:** FinBERT dominates (6 of 7 features) but LM selected first — complementary signal. Every interaction involves earnings surprise or announcement return, confirming language only matters in context of the financial event.

</div>

<!--
LASSO pre-screening removes noise, then forward selection picks the best 2-3 per model.
XGBoost captures nonlinear thresholds linear models miss on interaction features.
-->

---

<div style="border-top: 4px solid #1a2744; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# IT model comparison: from baseline to +37%

<div class="grid grid-cols-2 gap-3 mt-1">
<div>

<div style="font-size:0.65rem;font-weight:700;color:#1a2744">Scoreboard — Option 1: CAR vs S&P 500</div>

<div class="compact-table">

| Model | Algo | Rank IC | Δ vs A |
|-------|------|--------:|-------:|
| **D Ensemble** (B v2 + C v2) | Ensemble | **+0.0997** | **+37%** |
| B v2 LM×Ctrl (EW) | XGBoost | +0.0959 | +32% |
| C v2 FB×Ctrl (EW) | RidgeCV | +0.0808 | +11% |
| B v2 Resid LM (RW) | XGBoost | +0.0769 | +6% |
| A (baseline) | RidgeCV | +0.0725 | — |
| C (FinBERT fwd sel) | RidgeCV | +0.0719 | −1% |
| B (LM ensemble) | Ensemble | +0.0704 | −3% |

</div>

</div>
<div>

<div style="font-size:0.65rem;font-weight:700;color:#1a2744">Scoreboard — Option 2: CAR vs IT Sector Index</div>

<div class="compact-table">

| Model | Algo | Rank IC | Δ vs A |
|-------|------|--------:|-------:|
| **D Combined EW** (1 LM + 6 FB) | XGBoost | **+0.1031** | **+33%** |
| D Pred. Ensemble (B v2 + C v2) | Ensemble | +0.0986 | +27% |
| B v2 LM×Ctrl (RW) | XGBoost | +0.0962 | +24% |
| C v2 Meta-Ensemble (EW) | Ensemble | +0.0915 | +18% |
| C (FinBERT fwd sel) | RidgeCV | +0.0846 | +9% |
| A (baseline) | RidgeCV | +0.0778 | — |
| B (LM ensemble) | Ensemble | +0.0712 | −8% |

</div>

</div>
</div>

<div class="grid grid-cols-3 gap-2 mt-1">
<div class="p-1 rounded text-center" style="background: #f5f5f5">
<div class="text-sm font-bold" style="color: #1a2744">+0.0725 → +0.0997</div>
<div class="text-xs">Opt 1: D Ensemble (+37%)</div>
</div>
<div class="p-1 rounded text-center" style="background: #f5f5f5">
<div class="text-sm font-bold" style="color: #1a2744">+0.0778 → +0.1031</div>
<div class="text-xs">Opt 2: D Combined (+33%)</div>
</div>
<div class="p-1 rounded text-center" style="background: #e8ecf1; border: 2px solid #1a2744">
<div class="text-sm font-bold" style="color: #1a2744">Both options: D wins</div>
<div class="text-xs">Interactions > raw NLP</div>
</div>
</div>

<div style="font-size:0.55rem;color:#666;margin-top:2px">EW = expanding-window CV, RW = rolling 5-year. Below baseline: B* forced +0.004 (Opt 1), +0.031 (Opt 2).</div>

<!--
Clear pattern: interactions beat raw features, ensembles beat individual models, Model D beats all.
Option 1 best: D Pred. Ensemble +0.0997 (+37.5% vs A's +0.0725).
Option 2 best: D Combined +0.1031 (+33% vs A's +0.0778).
-->

---

<div style="border-top: 4px solid #1a2744; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# IT findings: the signal is in the interaction

<div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-top:4px">
<div>

<div class="text-xs font-bold" style="color: #1a2744">Key findings:</div>

<div class="text-xs" style="margin-top:4px">

- **Raw NLP adds little** — LM flat, FinBERT +9% only vs sector index
- **Interactions are the breakthrough** — NLP × financial state captures contradictions
- **FinBERT > LM** — 6/7 selected interactions are FinBERT, LM selected first
- **Parsimony wins** — fwd selection picks 2–7 features; <b>B*</b> forced is worst
- **XGBoost for interactions** — nonlinear thresholds matter
- **Option 2 isolates signal** — sector benchmark strips sector moves

</div>

</div>
<div>

<div class="text-xs font-bold" style="color: #1a2744">Model hierarchy:</div>

<div style="margin-top:6px;text-align:center">
<div style="display:inline-block;padding:6px 16px;background:#f5f5f5;border:2px solid #1a2744;border-radius:6px;font-size:0.75rem;font-weight:700">Model A — 16 controls</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:8px">
<div style="padding:5px 8px;background:#fff3cd;border:2px solid #ffc107;border-radius:6px;font-size:0.65rem;text-align:center"><b>B:</b> raw LM<br/><span style="color:#666">flat (−3%)</span></div>
<div style="padding:5px 8px;background:#e8ecf1;border:2px solid #1a2744;border-radius:6px;font-size:0.65rem;text-align:center"><b>C:</b> raw FinBERT<br/><span style="color:#666">+9% Opt 2</span></div>
</div>
<div style="font-size:1.2rem;color:#1a2744;margin:4px 0">↓ add interactions ↓</div>
<div style="display:grid;grid-template-columns:1fr 1fr;gap:8px">
<div style="padding:5px 8px;background:#d4edda;border:2px solid #28a745;border-radius:6px;font-size:0.65rem;text-align:center"><b>B v2 ★:</b> LM×Ctrl<br/><span style="color:#15803d">+24–32%</span></div>
<div style="padding:5px 8px;background:#e8ecf1;border:2px solid #1a2744;border-radius:6px;font-size:0.65rem;text-align:center"><b>C v2:</b> FB×Ctrl<br/><span style="color:#15803d">+11–18%</span></div>
</div>
<div style="font-size:1.2rem;color:#28a745;margin:4px 0">↓ combine ↓</div>
<div style="display:inline-block;padding:6px 16px;background:#d4edda;border:3px solid #28a745;border-radius:6px;font-size:0.75rem;font-weight:700;color:#15803d">Model D ★ — Combined</div>
</div>

</div>
</div>

<div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:6px">
<div class="p-1 rounded text-center" style="background: #e8ecf1; border: 2px solid #1a2744">
<div class="text-sm font-bold" style="color: #1a2744">+0.1031 (+33%)</div>
<div class="text-xs">D Combined · Opt 2</div>
<div style="font-size:0.6rem;color:#666">Q5−Q1 spread: +2.89%</div>
</div>
<div class="p-1 rounded text-center" style="background: #e8ecf1; border: 2px solid #1a2744">
<div class="text-sm font-bold" style="color: #1a2744">+0.0997 (+37.5%)</div>
<div class="text-xs">D Ensemble · Opt 1</div>
<div style="font-size:0.6rem;color:#666">Q5−Q1 spread: +3.76%</div>
</div>
<div class="p-1 rounded text-center" style="background: #d4edda; border: 2px solid #28a745">
<div class="text-sm font-bold" style="color: #28a745">+33% Rank IC</div>
<div class="text-xs">Best improvement vs A</div>
<div style="font-size:0.6rem;color:#666">Interactions unlock the signal</div>
</div>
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

<div class="text-xs mt-0">4,246 calls, 123 firms (sector by GICS <b>on the call date</b>). Train 3,728 (2010–Nov 2023), test <b>166 calls, 52 firms, 2024</b>. All choices made on 2021–23 validation folds with a 35-day purge; 2024 scored once.</div>

<div class="compact-table mt-1">

| Model | Opt 1 Rank IC [95% CI] | Δ vs A [95% CI] | Opt 2 Rank IC [95% CI] | Δ vs A [95% CI] |
|-------|:----------------------:|:---------------:|:----------------------:|:---------------:|
| **A** (16 controls) | −0.088 [−0.26, +0.09] | — | −0.002 [−0.16, +0.16] | — |
| B (LM, fwd sel. on CV) | −0.020 [−0.17, +0.13] | +0.068 [−0.06, +0.19] | +0.057 [−0.10, +0.22] | +0.059 [−0.02, +0.14] |
| <b>B*</b> (all 9 LM) | −0.074 [−0.25, +0.10] | +0.014 [−0.09, +0.11] | **+0.090** [−0.06, +0.25] | <span class="positive">+0.092 [+0.003, +0.18]</span> |
| C (FinBERT, fwd sel. on CV) | −0.051 [−0.21, +0.11] | +0.037 [−0.08, +0.15] | −0.040 [−0.19, +0.11] | −0.038 [−0.13, +0.06] |
| C* (all 13 FinBERT) | −0.022 [−0.18, +0.14] | +0.066 [−0.05, +0.19] | −0.008 [−0.16, +0.14] | −0.006 [−0.10, +0.09] |

</div>

<div class="mt-1 p-1 rounded text-xs" style="background: #e0efef; border-left: 3px solid #1a5c5c">

**No model's Rank IC is distinguishable from zero.** Only B* on Option 2 beats A, and its interval clears zero by 0.003: one of eight comparisons, close to chance. Earlier FinBERT "gains" (+0.065 Opt 2) came from picking the strategy on the 2024 holdout; a placebo with random FinBERT labels still showed +0.029 under that protocol.

</div>

<div class="text-xs" style="color: #666;margin-top:2px">Firm-clustered bootstrap (5,000 draws). With 166 calls a Rank IC must exceed ≈ ±0.15 to be significant at 5%.</div>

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
| <b>B*</b> (RidgeCV) | +0.090 | +0.098 | +0.66% | 0.25 |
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
<div class="mt-3 text-xs" style="color: #666">33 firms · 799 calls · Models A–D</div>
</div>

---

<div style="border-top: 4px solid #5b2a86; margin: -1.2rem -1.8rem 0.5rem; padding: 0"></div>

# Comm Services: no model beats A significantly

<div class="text-xs mt-1">

799 calls from 33 firms (PIT GICS 50). Train: 608 calls (2010–2023). Test: **67 calls, 19 firms, 2024**.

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
| **D (FinBERT ensemble)** | Ensemble | **+0.053** | +0.103 |

</div>
<div>

**Option 2 — CAR vs Comm Services Index**

| Model | Algo | Rank IC | Δ vs A |
|-------|------|--------:|-------:|
| **A** (16 controls) | RidgeCV | +0.046 | — |
| **B (LM interactions)** | ElasticNet | **+0.106** | <span class="positive">+0.060</span> |
| B* (all 9 LM forced) | RidgeCV | +0.054 | +0.008 |
| C (FinBERT fwd sel.) | RidgeCV | +0.082 | +0.037 |
| C* (all 13 FinBERT) | RidgeCV | +0.080 | +0.034 |
| D (FinBERT ensemble) | Ensemble | +0.100 | +0.054 |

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
| **Small test sets** (IT: 204, CD: 166, CS:67) | Report CIs; interpret cautiously |
| **No live backtest** — Rank IC ≠ profit | Statistical predictability only |
| **Overlapping return windows** | Standard in PEAD literature |
| **Single methodology** — no causal claims | All choices train-only |

</div>
<div>

**Next steps**

<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**1. Additional sectors** — Financials, Industrials. Pipeline reusable.

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #e8ecf1; border-left: 3px solid #1a2744">

**2. Research:** interactions, new features (readability, evasion detection), rolling window tuning, temporal decay, cross-sector transfer.

</div>
<div class="p-1 rounded mt-1 text-xs" style="background: #f5f5f5; border-left: 3px solid #999">

**3. Cost-aware backtest** — Portfolio capacity, turnover, net returns.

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

<div class="grid grid-cols-2 gap-3 mt-1" style="font-size:0.65rem;line-height:1.3">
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

---

# <span style="color:#0F4C81">Appendix D — Healthcare Evaluation Protocol</span>

<div class="text-sm">Earnings calls qualified through historical S&amp;P 500 eligibility and date-effective Healthcare GICS classification. Both benchmarks use the same CAR[+2,+20] event clock.</div>

<div class="grid gap-2 mt-3 text-xs" style="grid-template-columns:1fr auto 1fr auto 1fr;align-items:stretch">
<div class="p-3 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Annual selection</b><br>Three chronological historical CV folds. For a 2026 test, validate on 2023 → 2024 → 2025, fitting each fold on earlier data.</div>
<span style="align-self:center;color:#0F4C81">→</span>
<div class="p-3 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Quarterly refit</b><br>Keep the annual model recipe fixed. Refit preprocessing and coefficients using the eligible training window.</div>
<span style="align-self:center;color:#0F4C81">→</span>
<div class="p-3 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Out-of-sample prediction</b><br>Score each held-out quarter. Combine its predictions with other quarters in the same year to calculate annual Rank IC.</div>
</div>

<div class="grid grid-cols-2 gap-3 mt-3 text-xs">
<div class="p-3 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Cutoff rules</b><br>Training labels must mature strictly before each cutoff. Historical validation labels must mature before annual selection. Fit imputation, scaling and other transformations on training data only.</div>
<div class="p-3 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Training windows</b><br>Rolling 5Y uses the previous five calendar years of eligible events. Expanding uses all eligible history from 2010.</div>
</div>

<div class="mt-3 text-xs">
<table style="width:100%;font-size:11px;line-height:1.25;margin:0">
<tr><th style="padding:3px 5px;text-align:left">Archive calls</th><th style="padding:3px 5px;text-align:center">Prepared modeling calls</th><th style="padding:3px 5px;text-align:center">Matched OOS calls</th><th style="padding:3px 5px;text-align:center">2024</th><th style="padding:3px 5px;text-align:center">2025</th><th style="padding:3px 5px;text-align:center">2026 partial</th></tr>
<tr><td style="padding:3px 5px;text-align:left">3,492</td><td style="padding:3px 5px;text-align:center">3,402</td><td style="padding:3px 5px;text-align:center">519</td><td style="padding:3px 5px;text-align:center">204</td><td style="padding:3px 5px;text-align:center">211</td><td style="padding:3px 5px;text-align:center">104</td></tr>
</table>
</div>

<div class="text-xs mt-2"><b>Cross-sector training count.</b> 1,075 is the rounded mean across 10 quarterly Rolling 5Y refits (1,074.8 before rounding). The archive and CV fold counts measure different samples.</div>

---

# <span style="color:#0F4C81">Appendix E — Long-Horizon Robustness &amp; Training Window Sensitivity</span>

<div class="text-xs">Equal-weighted annual Rank IC. Four complete years in 2022–2025 versus the 2024–2026 presentation period (2026 partial). The periods share 2024 and 2025.</div>

<div class="grid gap-3 mt-2" style="grid-template-columns:1.18fr 1fr;align-items:start">
<div>
<div class="text-xs font-bold mb-1" style="color:#0F4C81">C* Rank IC and increment over A</div>
<table style="width:100%;font-size:11px;line-height:1.25;margin:0">
<tr><th style="padding:4px 5px;text-align:left">Benchmark / window</th><th style="padding:4px 5px;text-align:center">2022–25 IC</th><th style="padding:4px 5px;text-align:center">Δ vs A</th><th style="padding:4px 5px;text-align:center">2024–26 IC</th><th style="padding:4px 5px;text-align:center">Δ vs A</th></tr>
<tr><td style="padding:4px 5px;text-align:left">S&amp;P 500 · Rolling 5Y</td><td style="padding:4px 5px;text-align:center">−0.0122</td><td style="padding:4px 5px;text-align:center">+0.0308</td><td style="padding:4px 5px;text-align:center">+0.0707</td><td style="padding:4px 5px;text-align:center">+0.0403</td></tr>
<tr><td style="padding:4px 5px;text-align:left">S&amp;P 500 · Expanding</td><td style="padding:4px 5px;text-align:center">−0.0387</td><td style="padding:4px 5px;text-align:center">+0.0294</td><td style="padding:4px 5px;text-align:center">−0.0073</td><td style="padding:4px 5px;text-align:center">+0.0498</td></tr>
<tr><td style="padding:4px 5px;text-align:left">Healthcare · Rolling 5Y</td><td style="padding:4px 5px;text-align:center">+0.0572</td><td style="padding:4px 5px;text-align:center">+0.0393</td><td style="padding:4px 5px;text-align:center">+0.1991</td><td style="padding:4px 5px;text-align:center">+0.0545</td></tr>
<tr style="background:#BFE7FF;font-weight:700"><td style="padding:4px 5px;text-align:left">Healthcare · Expanding</td><td style="padding:4px 5px;text-align:center">+0.0499</td><td style="padding:4px 5px;text-align:center">+0.0786</td><td style="padding:4px 5px;text-align:center">+0.1985</td><td style="padding:4px 5px;text-align:center">+0.0876</td></tr>
</table>
<div class="text-xs font-bold mt-2 mb-1" style="color:#0F4C81">Healthcare Benchmark · annual C*−A</div>
<table style="width:100%;font-size:11px;line-height:1.25;margin:0">
<tr><th style="padding:4px 5px;text-align:left">Window</th><th style="padding:4px 5px;text-align:center">2024</th><th style="padding:4px 5px;text-align:center">2025</th><th style="padding:4px 5px;text-align:center">2026 partial</th></tr>
<tr><td style="padding:4px 5px;text-align:left">Rolling 5Y</td><td style="padding:4px 5px;text-align:center">+0.0761</td><td style="padding:4px 5px;text-align:center">+0.1002</td><td style="padding:4px 5px;text-align:center">−0.0128</td></tr>
<tr><td style="padding:4px 5px;text-align:left">Expanding</td><td style="padding:4px 5px;text-align:center">+0.0949</td><td style="padding:4px 5px;text-align:center">+0.1926</td><td style="padding:4px 5px;text-align:center">−0.0247</td></tr>
</table>
</div>
<div class="grid gap-2 text-xs">
<div class="p-2 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Healthcare Expanding · 2022–2025</b><br>C* Rank IC <b>+0.0499</b>. Increment <b>+0.0786</b>.<br>Issuer-clustered 95% CI <b>[+0.0398, +0.1162]</b><br>Time-block 95% CI <b>[+0.0210, +0.1270]</b></div>
<div class="p-2 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Window sensitivity · 2022–2025</b><br>Rolling 5Y led Expanding in <b>7 of 8</b> model categories under each benchmark.</div>
<div class="p-2 rounded" style="background:#EAF4FF"><b style="color:#0F4C81">Model D · 2022–2025</b><br>D beat A in <b>2 of 4</b> settings. C* beat D in <b>all 4</b>. Every paired D−A interval included zero under both bootstrap methods.</div>
</div>
</div>

<div class="text-xs p-2 rounded mt-2" style="background:#EAF4FF;border-left:3px solid #0F4C81"><b>C* adds predictive information in both reported periods. The level of Rank IC depends on the evaluation period and training window.</b></div>

---

# <span style="color:#0F4C81">Appendix F — Healthcare Feature-level Evidence</span>

<div class="text-xs"><b>Historical explanatory fits at 2022–2026 cutoffs.</b> Five overlapping Rolling 5Y training samples per benchmark. Separate OLS fits of realized CAR (bp) use the same 16 controls plus LM9 or FinBERT13. Predictors are standardized on training data. Standard errors are issuer-clustered by GVKEY with a small-sample correction.</div>

<div class="mt-2">
<table style="width:100%;font-size:11px;line-height:1.25;margin:0">
<tr><th style="padding:3px 5px;text-align:left">Benchmark</th><th style="padding:3px 5px;text-align:center">Block</th><th style="padding:3px 5px;text-align:center">Features</th><th style="padding:3px 5px;text-align:center">Same sign in 5/5</th><th style="padding:3px 5px;text-align:center">Nominal p &lt; .05 in 5/5</th><th style="padding:3px 5px;text-align:center">BH-adjusted p &lt; .05 in 5/5</th></tr>
<tr><td style="padding:3px 5px;text-align:left">S&amp;P 500</td><td style="padding:3px 5px;text-align:center">LM9</td><td style="padding:3px 5px;text-align:center">9</td><td style="padding:3px 5px;text-align:center">5</td><td style="padding:3px 5px;text-align:center">0</td><td style="padding:3px 5px;text-align:center">0</td></tr>
<tr><td style="padding:3px 5px;text-align:left">S&amp;P 500</td><td style="padding:3px 5px;text-align:center">FinBERT13</td><td style="padding:3px 5px;text-align:center">13</td><td style="padding:3px 5px;text-align:center">7</td><td style="padding:3px 5px;text-align:center">0</td><td style="padding:3px 5px;text-align:center">0</td></tr>
<tr><td style="padding:3px 5px;text-align:left">Healthcare</td><td style="padding:3px 5px;text-align:center">LM9</td><td style="padding:3px 5px;text-align:center">9</td><td style="padding:3px 5px;text-align:center">4</td><td style="padding:3px 5px;text-align:center">0</td><td style="padding:3px 5px;text-align:center">0</td></tr>
<tr><td style="padding:3px 5px;text-align:left">Healthcare</td><td style="padding:3px 5px;text-align:center">FinBERT13</td><td style="padding:3px 5px;text-align:center">13</td><td style="padding:3px 5px;text-align:center">8</td><td style="padding:3px 5px;text-align:center">0</td><td style="padding:3px 5px;text-align:center">0</td></tr>
</table>
</div>

<div class="mt-2">
<div class="text-xs font-bold mb-1" style="color:#0F4C81">Examples · coefficient per one standard deviation</div>
<table style="width:100%;font-size:11px;line-height:1.25;margin:0">
<tr><th style="padding:3px 5px;text-align:left">Benchmark</th><th style="padding:3px 5px;text-align:center">Feature</th><th style="padding:3px 5px;text-align:center">Direction in all 5</th><th style="padding:3px 5px;text-align:center">Median bp</th><th style="padding:3px 5px;text-align:center">Nominal hits</th><th style="padding:3px 5px;text-align:center">BH hits</th></tr>
<tr><td style="padding:3px 5px;text-align:left">S&amp;P 500</td><td style="padding:3px 5px;text-align:center">LM prepared tone change</td><td style="padding:3px 5px;text-align:center">Negative</td><td style="padding:3px 5px;text-align:center">-62.5</td><td style="padding:3px 5px;text-align:center">4/5</td><td style="padding:3px 5px;text-align:center">1/5</td></tr>
<tr><td style="padding:3px 5px;text-align:left">S&amp;P 500</td><td style="padding:3px 5px;text-align:center">FinBERT prepared sentiment</td><td style="padding:3px 5px;text-align:center">Positive</td><td style="padding:3px 5px;text-align:center">+529.8</td><td style="padding:3px 5px;text-align:center">4/5</td><td style="padding:3px 5px;text-align:center">0/5</td></tr>
<tr><td style="padding:3px 5px;text-align:left">Healthcare</td><td style="padding:3px 5px;text-align:center">LM prepared tone change</td><td style="padding:3px 5px;text-align:center">Negative</td><td style="padding:3px 5px;text-align:center">-46.1</td><td style="padding:3px 5px;text-align:center">2/5</td><td style="padding:3px 5px;text-align:center">1/5</td></tr>
<tr><td style="padding:3px 5px;text-align:left">Healthcare</td><td style="padding:3px 5px;text-align:center">FinBERT prepared sentiment</td><td style="padding:3px 5px;text-align:center">Positive</td><td style="padding:3px 5px;text-align:center">+417.3</td><td style="padding:3px 5px;text-align:center">3/5</td><td style="padding:3px 5px;text-align:center">0/5</td></tr>
</table>
</div>

<div class="text-xs mt-2"><b>No individual language feature was significant in all five fits.</b> Sign stability describes direction. Nominal and within-fit BH hits count statistical significance. Selection frequency counts recipe inclusion. Predictive performance is measured separately on matched 2024–2026 OOS calls (2026 partial).</div>

<div class="text-xs p-2 rounded mt-2" style="background:#EAF4FF;border-left:3px solid #0F4C81"><b>One plausible interpretation is that the full language block retains complementary predictive information even when no single feature shows persistent significance.</b></div>

---

# <span style="color:#0F4C81">Appendix G — Healthcare Economic Value Across Years</span>

<div class="text-xs">Healthcare Benchmark · Rolling 5Y · annual realized Q5−Q1, bp</div>

<svg viewBox="0 0 850 275" role="img" aria-label="Annual Q5 minus Q1 for Models A and C star" style="width:100%;height:280px;display:block;margin:auto" font-family="sans-serif" font-size="12">
<line x1="56" x2="830" y1="221.0" y2="221.0" stroke="#D4DFEA"/><text style="font-size:12px" x="49" y="225.0" fill="#344054" text-anchor="end">-200</text>
<line x1="56" x2="830" y1="170.0" y2="170.0" stroke="#667085"/><text style="font-size:12px" x="49" y="174.0" fill="#344054" text-anchor="end">0</text>
<line x1="56" x2="830" y1="119.0" y2="119.0" stroke="#D4DFEA"/><text style="font-size:12px" x="49" y="123.0" fill="#344054" text-anchor="end">200</text>
<line x1="56" x2="830" y1="68.0" y2="68.0" stroke="#D4DFEA"/><text style="font-size:12px" x="49" y="72.0" fill="#344054" text-anchor="end">400</text>
<rect x="93" y="170" width="36" height="50.12211148525387" fill="#7297B4"/><text style="font-size:12px" x="111" y="234.12211148525387" fill="#B42318" text-anchor="middle" font-weight="700">−196.6</text>
<rect x="137" y="170" width="36" height="44.92920083696504" fill="#0F4C81"/><text style="font-size:12px" x="155" y="228.92920083696504" fill="#B42318" text-anchor="middle" font-weight="700">−176.2</text>
<text style="font-size:12px" x="133" y="253" text-anchor="middle" fill="#253645">2022</text>
<rect x="247" y="170" width="36" height="38.3244169185503" fill="#7297B4"/><text style="font-size:12px" x="265" y="222.3244169185503" fill="#B42318" text-anchor="middle" font-weight="700">−150.3</text>
<rect x="291" y="170" width="36" height="14.500893481772096" fill="#0F4C81"/><text style="font-size:12px" x="309" y="198.5008934817721" fill="#B42318" text-anchor="middle" font-weight="700">−56.9</text>
<text style="font-size:12px" x="287" y="253" text-anchor="middle" fill="#253645">2023</text>
<rect x="401" y="131.18816334837825" width="36" height="38.811836651621746" fill="#7297B4"/><text style="font-size:12px" x="419" y="126.18816334837825" fill="#15803D" text-anchor="middle" font-weight="700">+152.2</text>
<rect x="445" y="89.35419538928339" width="36" height="80.64580461071661" fill="#0F4C81"/><text style="font-size:12px" x="463" y="84.35419538928339" fill="#15803D" text-anchor="middle" font-weight="700">+316.3</text>
<text style="font-size:12px" x="441" y="253" text-anchor="middle" fill="#253645">2024</text>
<rect x="555" y="159.76237111424757" width="36" height="10.237628885752429" fill="#7297B4"/><text style="font-size:12px" x="573" y="154.76237111424757" fill="#15803D" text-anchor="middle" font-weight="700">+40.1</text>
<rect x="599" y="93.87307483754321" width="36" height="76.12692516245679" fill="#0F4C81"/><text style="font-size:12px" x="617" y="88.87307483754321" fill="#15803D" text-anchor="middle" font-weight="700">+298.5</text>
<text style="font-size:12px" x="595" y="253" text-anchor="middle" fill="#253645">2025</text>
<rect x="709" y="41.01513744932066" width="36" height="128.98486255067934" fill="#7297B4"/><text style="font-size:12px" x="727" y="36.01513744932066" fill="#15803D" text-anchor="middle" font-weight="700">+505.8</text>
<rect x="753" y="67.11576287771658" width="36" height="102.88423712228342" fill="#0F4C81"/><text style="font-size:12px" x="771" y="62.11576287771658" fill="#15803D" text-anchor="middle" font-weight="700">+403.5</text>
<text style="font-size:12px" x="749" y="253" text-anchor="middle" fill="#253645">2026 partial</text>
<rect x="65" y="8" width="12" height="12" fill="#7297B4"/><text style="font-size:12px" x="83" y="18" fill="#253645">Model A</text>
<rect x="157" y="8" width="12" height="12" fill="#0F4C81"/><text style="font-size:12px" x="175" y="18" fill="#253645">Model C*</text>
</svg>

<div class="grid grid-cols-3 gap-2 text-xs">
<div class="p-2 rounded" style="background:#EAF4FF"><b>4 of 5 periods</b><br>C* improved return separation versus A.</div>
<div class="p-2 rounded" style="background:#EAF4FF"><b>2022 and 2023</b><br>Both models had negative spreads.</div>
<div class="p-2 rounded" style="background:#EAF4FF"><b>Partial 2026</b><br>C* trailed the financial baseline.</div>
</div>

<div class="text-xs mt-1">These event-level spreads do not establish executable portfolio performance.</div>

<div class="text-xs p-2 rounded mt-2" style="background:#EAF4FF;border-left:3px solid #0F4C81"><b>Economic value varied across years. Prospective validation should account for how trades can actually be executed.</b></div>
