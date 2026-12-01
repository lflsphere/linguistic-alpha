# Healthcare Linguistic Alpha

## Project Overview

Information Technology, Consumer Discretionary, and Healthcare are complementary workstreams within the shared Linguistic Alpha project. This workstream asks whether earnings-call language adds predictive information for post-earnings abnormal stock returns in Healthcare. It uses the project’s financial controls and linguistic feature framework with a Healthcare event universe, benchmark construction, and evaluation design.

## Healthcare Research Framework

The financial baseline uses 16 financial and call-structure controls, including earnings surprises, analyst forecasts, prior returns and volatility, firm characteristics, and transcript structure. The linguistic models add LM dictionary measures or contextual FinBERT sentence scores to these controls.

```mermaid
flowchart LR
    A["Historical Healthcare calls"] --> B["Align trading sessions and CAR labels"]
    B --> C["Build controls, LM9, and FinBERT13"]
    C --> D["Annual historical validation and selection"]
    D --> E["Quarterly refits and matched out-of-sample tests"]
```

## Data Construction and Point-in-Time Considerations

- **Historical eligibility.** The universe uses historical S&P 500 membership and date-effective Healthcare GICS classifications. Classification is evaluated on the New York calendar date of the call, separately from the trading-session assignment.
- **Event time and target.** Calls before 16:00 ET on a CRSP trading day use that session as Day 0. Calls at or after the cutoff, or on nontrading days, move to the next session. CAR[+2,+20] sums daily stock returns less benchmark returns over the applicable CRSP sessions. The modeled signal falls just after the Day +1 close bound and before Day +2 opens.
- **Benchmarks.** The **S&P 500 Benchmark** uses CRSP `SPRTRN`. The **Healthcare Benchmark** uses a historically classified subset of S&P 500 constituents, weighted by their prior-session market capitalizations. Its construction excludes 7,214 security-days with unresolved historical classifications and 28 confirmed constituent-days without a usable cap or return.
- **Financial observation timing.** Eligibility checks use dated source records where available, including analyst forecast snapshots and accounting release dates. These records establish timing at different levels of precision. Historical transcript delivery, scoring latency, and intraday availability of some financial fields remain unverified.
- **Language features.** LM9 measures tone, hedging, uncertainty, and changes relative to prior calls. The Healthcare specification uses weak-modal words for answer hedging and a separate uncertainty measure. FinBERT13 summarizes sentiment in prepared remarks and management answers through levels, dispersion, positive and negative shares, sentence counts, a prepared-minus-answers gap, and changes relative to prior calls.

[Historical classification and local replay](docs/healthcare_pit_gics.md) · [Financial feature lineage](outputs/sp500_financial_extension/feature_lineage.md) · [Benchmark construction](outputs/healthcare_pit_gics/phase2f_verified_benchmark_v1/index_methodology_and_validation.md) · [LM9 validation](outputs/healthcare_pit_gics/corrected_lm9/lm9_validation_report.md) · [FinBERT definitions](outputs/healthcare_unified_research/finbert_methodology.md)

## Model Design and Evaluation Protocol

- **A** uses the 16 controls alone.
- **B, B\*, and B v2** add selected LM9 features, the complete LM9 block, and advanced LM strategies, respectively.
- **C, C\*, and C v2** add selected FinBERT13 features, the complete FinBERT13 block, and advanced FinBERT strategies, respectively.
- **D** uses historical validation to choose between joint language–financial interactions and an equal-weight ensemble of B v2 and C v2.

**Rolling 5Y** uses the preceding five calendar years of eligible events. **Expanding** uses eligible history from 2010 onward. At each annual selection date, three chronological validation folds compare model recipes. Preprocessing is fitted within each training fold. Feature and estimator choices use historical validation and stay fixed for the test year. Quarterly refits use only labels that matured before the refit cutoff.

All four benchmark/window settings evaluate the same **933 matched calls**. The primary metric is the equal-weighted mean of the 2022–2025 annual Spearman Rank ICs. Incremental IC is the paired difference versus Model A. The **104 calls in partial 2026** are reported separately.

[Final specification](outputs/healthcare_pit_gics/final_alignment_v1/specification_checklist.md) · [Fold boundaries](outputs/healthcare_pit_gics/final_alignment_v1/inner_fold_boundaries.csv)

## Healthcare Empirical Findings

| Benchmark | Training window | A Rank IC | C\* Rank IC | C\* minus A |
| --- | --- | ---: | ---: | ---: |
| S&P 500 Benchmark | Rolling 5Y | −0.0430 | −0.0122 | +0.0308 |
| S&P 500 Benchmark | Expanding | −0.0682 | −0.0387 | +0.0294 |
| Healthcare Benchmark | Rolling 5Y | +0.0179 | +0.0572 | +0.0393 |
| Healthcare Benchmark | Expanding | −0.0287 | +0.0499 | +0.0786 |

C\* has positive incremental mean Rank IC in all four settings. Its mean IC remains negative under the S&P 500 Benchmark and is positive under the Healthcare Benchmark. In the Healthcare Benchmark Expanding setting, the paired 95% intervals for C\* minus A are **[+0.0398, +0.1162]** by issuer cluster and **[+0.0210, +0.1270]** by time block. These are pointwise intervals without adjustment across the reported comparisons.

- **Year and window sensitivity.** Rolling 5Y has higher mean IC for seven of eight models under each benchmark. C\* has negative IC in 2022 and 2023 across all four settings, then positive IC in 2024. In 2025 its IC is positive under the Healthcare Benchmark and negative under the S&P 500 Benchmark. The advanced and combined variants show no consistent additional predictive gain.
- **Feature stability.** Prepared FinBERT sentiment has a positive coefficient and the change in prepared LM tone has a negative coefficient in each of the five historical explanatory fits under both benchmarks. No linguistic feature meets nominal 5% significance in all five fits under either benchmark.
- **Economic diagnostics.** C\* has a higher mean Q5−Q1 event spread than A in all four settings. Its spreads are positive under the Healthcare Benchmark and negative under the S&P 500 Benchmark. Paired C\*−A spread intervals are unavailable. These event sorts measure realized return separation before portfolio construction or trading costs.

[Mean Rank IC](outputs/healthcare_pit_gics/final_alignment_v1/mean_annual_rank_ic.csv) · [Annual results](outputs/healthcare_pit_gics/final_alignment_v1/annual_rank_ic.csv) · [Paired Rank IC intervals](outputs/healthcare_pit_gics/final_alignment_v1/paired_rank_ic_intervals.csv) · [Feature stability](outputs/healthcare_pit_gics/final_alignment_v1/feature_sign_stability.csv) · [Quintile spreads](outputs/healthcare_pit_gics/final_alignment_v1/quintile_spreads.csv)

## Cross-Sector Research Perspectives

The Information Technology presentation reports positive Rank IC increments from two combined-language Model D specifications, a prediction ensemble under broad-market adjustment and joint forward selection under sector adjustment. In Healthcare, the full FinBERT13 specification has the most consistent positive mean increment over the financial baseline across the four settings. The workstreams use different samples, evaluation periods, and model-selection procedures. A direct sector comparison would require a common evaluation design. [Information Technology presentation](https://github.com/lflsphere/linguistic-alpha/blob/presentation-it/presentation/slides.md)

## Reports and Reproducibility

- [Healthcare Executive Research Summary (PDF)](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Executive_Summary.pdf)
- [Healthcare Full Research Report (PDF)](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Final_Report.pdf) · [Markdown](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Final_Report.md)
- [Final alignment code](scripts/healthcare_final_alignment.py) · [Diagnostics code](scripts/healthcare_final_diagnostics.py) · [Experiment manifest](outputs/healthcare_pit_gics/final_alignment_v1/experiment_manifest.json) · [Validation record](outputs/healthcare_pit_gics/final_alignment_v1/quantitative_validation.json)

The [shared pipeline documentation](docs/pipeline.md) describes the repository layout. The [Healthcare replay guide](docs/healthcare_pit_gics.md#final-study-and-reproducibility) identifies the environment, tests, and local inputs. Market data, transcript data, event-level forecasts, and the FinBERT cache require separately authorized access.

## Limitations and Future Research

The study covers four complete test years. Historical classification gaps, repeated issuers, overlapping return windows, and multiple model comparisons limit inference. The Day +2 close-to-close return starts at the Day +1 close, which can precede signal availability. Prospective strategy validation should verify actual transcript and score delivery, define executable entry and holding rules, and account for overlapping positions, risk, liquidity, turnover, and costs.
