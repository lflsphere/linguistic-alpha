# Healthcare Linguistic Alpha

Can earnings-call language improve the ranking of post-earnings returns in Healthcare? Healthcare, Information Technology, and Consumer Discretionary are complementary workstreams within the shared Linguistic Alpha project.

**933 matched calls** · **2022–2025 primary evaluation** · **104 calls in partial 2026** · **8 model categories** · **CAR[+2,+20]**

[Executive summary (PDF)](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Executive_Summary.pdf) · [Full research report (PDF)](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Final_Report.pdf) · [Full report (Markdown)](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Final_Report.md)

> **Main finding.** Full FinBERT13 (C\*) has positive mean incremental Rank IC over the financial baseline in all four settings. Its absolute IC remains negative under the S&P 500 Benchmark. The event-level evidence supports a prospective test with a verified signal clock.

[Data and timing](#healthcare-data-and-point-in-time-considerations) · [Validation timelines](#methodology-historical-validation-and-estimator-search) · [Scoreboard](#model-scoreboard-full-finbert13-adds-rank-ic-in-all-four-settings) · [Advanced models](#advanced-models-language--financial-state) · [Model D](#model-d-joint-interactions-or-a-prediction-ensemble) · [Stability and economic value](#cross-year-stability)

## Healthcare data and point-in-time considerations

![Healthcare workflow from New York call timestamps through CRSP session alignment, historical eligibility, features, label maturity and out-of-sample evaluation.](docs/healthcare/research-flow.svg)

- **Universe and clock.** Apply historical S&P 500 membership and date-effective Healthcare GICS. GICS follows the New York calendar date of the call. Calls before 16:00 ET on a CRSP session use that Day 0. Calls at or after 16:00 ET and nontrading-day calls move to the next session. The signal proxy is just after the Day +1 close bound and before the Day +2 open.
- **CAR and benchmarks.** CAR[+2,+20] sums daily stock returns less benchmark returns over the supported sessions. The **S&P 500 Benchmark** uses CRSP `SPRTRN`. The **Healthcare Benchmark** weights historically eligible constituents by prior-session capitalization. It excludes 7,214 unresolved classification security-days and 28 confirmed constituent-days without a usable cap or return.
- **Observation timing.** Financial eligibility uses dated records where available, including analyst forecast snapshots and accounting release dates. Historical transcript delivery, scoring latency, and intraday availability of some financial fields remain unverified.
- **Language inputs.** LM9 covers tone, weak-modal answer hedging, uncertainty, and changes from prior calls. FinBERT13 scores prepared remarks and management answers separately. It summarizes sentiment levels, dispersion, positive and negative shares, and sentence counts, with a prepared-minus-answers gap and prior-call changes.

[Historical classification](docs/healthcare_pit_gics.md) · [Benchmark construction](outputs/healthcare_pit_gics/phase2f_verified_benchmark_v1/index_methodology_and_validation.md) · [Financial lineage](outputs/sp500_financial_extension/feature_lineage.md) · [LM9 validation](outputs/healthcare_pit_gics/corrected_lm9/lm9_validation_report.md) · [FinBERT definitions](outputs/healthcare_unified_research/finbert_methodology.md)

## Methodology: historical validation and estimator search

![Expanding timeline for annual tests from 2022 through partial 2026. Eligible history starts in 2010. Each row shows the three preceding validation years, the annual selection date, quarterly refits and out-of-sample period.](docs/healthcare/timeline-expanding.svg)

![Rolling five-year timeline for annual tests from 2022 through partial 2026. The eligible history start moves forward each year. Each row shows the actual annual selection date, three historical validation years and quarterly refits.](docs/healthcare/timeline-rolling.svg)

Each row shows the **annual** training boundary and the three historical validation years within it. The Q1 selection and each quarterly refit use the first CRSP session of the quarter at 16:00 New York time. Fit labels mature strictly before the applicable cutoff. Validation labels mature before annual selection. Partial 2026 contains 104 matched calls across Q1 and Q2, with the last eligible call on May 27. [Historical fold boundaries](outputs/healthcare_pit_gics/final_alignment_v1/inner_fold_boundaries.csv) · [Exact quarterly refit cutoffs](outputs/healthcare_pit_gics/final_alignment_v1/quarterly_fitted_specifications.csv)

| Ranked target | Historical feature selection | Algorithm search |
| --- | --- | --- |
| Fit CAR ranks. Scale predictions on the training-rank scale and evaluate annual Spearman Rank IC. | Keep the financial baseline fixed. Fit preprocessing and screens within each training fold. Choose features, estimators, and strategies on three historical validation folds and hold the annual recipe fixed. | Use Ridge and Elastic Net for the linear search, with Ridge penalties evaluated chronologically. Depth-1 and depth-2 XGBoost and qualified ensembles enter the advanced searches where specified. |

## Model architecture and direct linguistic features

![Model architecture showing A with 16 controls, the LM9 models B, B* and B v2, the FinBERT13 models C, C* and C v2, and the combined Model D.](docs/healthcare/model-architecture.svg)

**A** uses 16 financial and call-structure controls. **B / B\*** and **C / C\*** test selected versus complete language blocks. Forward selection and historically qualified single-feature ensembles are available to the selected families. B also considers PCA. The feature chart below shows which inputs appear in the saved annual recipes.

## Model scoreboard: full FinBERT13 adds Rank IC in all four settings

![Four-panel scoreboard showing 2022–2025 mean annual Rank IC for all eight models under both benchmarks and both training windows.](docs/healthcare/mean-rank-ic.svg)

![Four-panel scoreboard showing incremental 2022–2025 mean annual Rank IC versus Model A for all eight models.](docs/healthcare/incremental-rank-ic.svg)

The primary score gives each of the four complete annual Spearman Rank ICs equal weight. Green, red, and gray indicate positive, negative, and zero values. The printed signs and zero lines carry the same information. Statistical uncertainty is shown separately.

- **Direct LM9.** B and B\* have positive mean increments under the Healthcare Benchmark and negative mean increments under the S&P 500 Benchmark.
- **FinBERT13.** C has positive mean increments in three settings. C\* has positive mean increments in all four.
- **Absolute versus incremental.** Under the S&P 500 Benchmark, C\* improves on a negative Model A value while its own mean IC remains below zero. Under the Healthcare Benchmark, C\* has a positive mean IC in both windows and its largest increment occurs in Expanding.

![Issuer-cluster and two-month time-block confidence intervals for C* minus A. Dashed intervals include zero.](docs/healthcare/c-star-intervals.svg)

Both paired 95% intervals exclude zero for Healthcare Benchmark Expanding. The intervals are pointwise, with no adjustment across the reported comparisons. At least one interval includes zero in each of the other three settings.

[Mean and incremental IC](outputs/healthcare_pit_gics/final_alignment_v1/mean_annual_rank_ic.csv) · [Paired IC intervals](outputs/healthcare_pit_gics/final_alignment_v1/paired_rank_ic_intervals.csv)

## Advanced models: language × financial state

![Healthcare interaction examples showing prepared hedging times volatility, change in answer sentiment times early reaction, and sentiment gap times pre-call volatility. The diagram also shows residualization, shallow trees, ensemble and annual selection.](docs/healthcare/advanced-recipes.svg)

The interaction branch screens language × financial products within training folds before forward selection. Residualized and marginally screened features, shallow nonlinear fits, and ensembles of qualifying advanced recipes are compared on historical Rank IC. B v2 and C v2 can each fall back to their standard model. The illustrated terms are saved recipe appearances, including terms inside ensembles. [Annual feature and strategy selections](outputs/healthcare_pit_gics/final_alignment_v1/selection_stability.csv)

![Four-panel differences for B v2 versus B, C v2 versus C and C v2 versus C*.](docs/healthcare/advanced-comparison.svg)

B v2 exceeds B only under Healthcare Benchmark Expanding. C v2 exceeds C only under S&P 500 Benchmark Expanding. C v2 remains below C\* in all four settings.

## Model D: joint interactions or a prediction ensemble

![Model D branches into joint interactions, selected 9 times, and equal-weight B v2 and C v2 predictions, selected 11 times. Historical validation chooses one annual Model D recipe.](docs/healthcare/model-d-architecture.svg)

![Four-panel comparison of D with A, B v2, C v2 and C* using 2022–2025 mean annual Rank IC.](docs/healthcare/model-d-comparison.svg)

C\* has higher mean Rank IC than D in every setting. All saved paired D−A issuer and time-block intervals for the four-year mean include zero. [Model D candidate records](outputs/healthcare_pit_gics/final_alignment_v1/combined_candidate_validation.csv) · [Paired intervals](outputs/healthcare_pit_gics/final_alignment_v1/paired_rank_ic_intervals.csv)

## Cross-year stability

![Annual out-of-sample Rank IC for A and C* across four complete years, with matched periods and consistent y-axes.](docs/healthcare/annual-rank-ic.svg)

- **2022–2025.** C\* has negative IC across all settings in 2022 and 2023, then positive IC across all settings in 2024. Its 2025 IC is positive under the Healthcare Benchmark and negative under the S&P 500 Benchmark. Rolling 5Y has higher mean IC for seven of eight models under each benchmark.
- **Partial 2026.** C\* trails A under the Healthcare Benchmark in both windows. These 104 calls are excluded from the four-year headline mean. [Annual and partial-year results](outputs/healthcare_pit_gics/final_alignment_v1/annual_rank_ic.csv)

## Feature evidence: selection, signs, and uncertainty

![Selection frequencies for LM9 and FinBERT13 and a sign-colored heatmap of clustered t-statistics for two representative features across five historical fit cutoffs.](docs/healthcare/feature-evidence.svg)

Changes in prepared tone or sentiment recur in both selected families. The five historical explanatory fits show a negative coefficient for LM prepared-tone change and a positive coefficient for FinBERT prepared sentiment under both benchmarks. No linguistic feature meets nominal 5% significance in all five fits under either benchmark. Frequency reflects inclusion in a recipe. Coefficient signs describe conditional associations. [Selection frequencies](outputs/healthcare_pit_gics/final_alignment_v1/selection_frequency.csv) · [Coefficient sign records](outputs/healthcare_pit_gics/final_alignment_v1/feature_sign_stability.csv)

## Economic value: quintile spreads depend on the tails

![A and C* mean annual Q5 minus Q1 realized abnormal return spreads in basis points. The chart also compares the C* incremental IC and absolute spread under the two Healthcare Benchmark windows.](docs/healthcare/quintile-spreads.svg)

![Realized abnormal returns by predicted quintile for A and C*, across both benchmarks and both training windows.](docs/healthcare/quintile-profile.svg)

Q5−Q1 measures realized mean CAR in the top prediction quintile minus the bottom. C\* improves the point estimate over A in all four settings. Its absolute spreads are positive under the Healthcare Benchmark and negative under the S&P 500 Benchmark. Rank IC uses the entire ordering, including the middle ranks. The Healthcare Benchmark Expanding setting illustrates the distinction: C\* has a larger IC lift and a smaller absolute spread than in Rolling 5Y. Paired C\*−A spread intervals are unavailable. Event sorts omit executable prices, overlapping positions, and trading costs. [Quintile means](outputs/healthcare_pit_gics/final_alignment_v1/quintile_car.csv) · [Spread records](outputs/healthcare_pit_gics/final_alignment_v1/quintile_spreads.csv)

## Cross-sector research perspectives

The Information Technology presentation illustrates joint language–financial selection and prediction ensembles. The Healthcare results give the full FinBERT13 specification a consistent positive incremental mean IC. Different samples, evaluation periods, and selection protocols make these complementary empirical views. [Information Technology presentation](https://github.com/lflsphere/linguistic-alpha/blob/presentation-it/presentation/slides.md)

## Reproducibility and investment limitations

- **Read and verify.** [Executive summary](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Executive_Summary.pdf) · [Full research report](outputs/healthcare_pit_gics/final_alignment_v1/Healthcare_Linguistic_Alpha_Final_Report.pdf) · [Experiment manifest](outputs/healthcare_pit_gics/final_alignment_v1/experiment_manifest.json) · [Validation record](outputs/healthcare_pit_gics/final_alignment_v1/quantitative_validation.json).
- **Replay with authorized inputs.** [Healthcare replay guide](docs/healthcare_pit_gics.md#final-study-and-reproducibility) · [Alignment runner](scripts/healthcare_final_alignment.py) · [Diagnostics](scripts/healthcare_final_diagnostics.py). The public tables support figure reproduction. A full experiment replay requires authorized licensed inputs and the saved local feature archive.
- **Rebuild README graphics.** Run `python docs/healthcare/generate_readme_figures.py` from the repository root. Add `--check` to verify the existing SVGs without rewriting them.
- **Prospective validation.** Four complete years, repeated issuers, overlapping CAR windows, and multiple comparisons constrain inference. The Day +2 close-to-close return begins at the Day +1 close, potentially before the signal. Test on new calls with an observable information clock, executable trade timing, position overlap and risk controls, and costs.
