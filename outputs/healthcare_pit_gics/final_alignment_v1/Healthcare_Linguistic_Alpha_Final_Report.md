# Healthcare Linguistic Alpha

**Final research report**  
*Earnings-call language and forward abnormal returns in historical S&P 500 Healthcare events*

## 1. Executive Summary

This study asks whether earnings-call language improves the ranking of Healthcare stocks by subsequent abnormal return beyond 16 financial and call-structure controls. The final design compares eight model categories and two training windows on the same 933 events under the S&P 500 Benchmark and Healthcare Benchmark. The primary score gives equal weight to the four complete test years, 2022–2025. The 2026 results are partial and reported separately.

| Setting | B − A | C − A | D − A |
| --- | --- | --- | --- |
| S&P 500 Benchmark · Rolling 5Y | -0.0130 | +0.0278 | -0.0331 |
| S&P 500 Benchmark · Expanding | -0.0227 | -0.0070 | +0.0197 |
| Healthcare Benchmark · Rolling 5Y | +0.0209 | +0.0094 | +0.0035 |
| Healthcare Benchmark · Expanding | +0.0138 | +0.0234 | -0.0194 |

The incremental ICs change with the target benchmark and training history. The clearest positive result was C* under Healthcare Benchmark Expanding, with a mean increment of **+0.0786** and pointwise intervals of [+0.0398, +0.1162] by issuer and [+0.0210, +0.1270] by time block. These intervals do not account for searching across the reported specifications. The following pointwise increments have same-direction intervals excluding zero under both methods: S&P 500 Benchmark · Expanding, B versus A, S&P 500 Benchmark · Rolling 5Y, B v2 versus A, Healthcare Benchmark · Expanding, C* versus A. The combined model's issuer intervals include zero in all four settings. The practical use of these results is to narrow a prospective test with a defined entry time and a financial baseline.

## 2. Data and Target Construction

The Healthcare universe applies historical S&P 500 eligibility and date-effective Healthcare sector classifications to earnings calls. The prepared input has 3,402 calls with the requisite frozen market inputs before the final long-horizon test gates. The common OOS sample runs from 2022-01-19 to 2026-05-27. Event timing uses the New York local date and a fixed 16:00 cutoff. A call before 16:00 on a CRSP session uses that session as Day 0. Calls at or after 16:00, or on nontrading days, advance to the next CRSP session. The conservative signal proxy is just after the Day +1 close bound and must precede Day +2 open. All target sessions and maturity checks follow the existing CRSP calendar convention.

CAR[+2,+20] sums the daily difference between the stock total return and the corresponding benchmark return over the frozen Day +2 through Day +20 stock-return support. Through 2024 the legacy vintage uses its minimum observed-return support and its documented delisting truncation. From 2025 the CIZ vintage requires complete coverage for the window. Benchmark returns align by stock trading session. Under the S&P 500 Benchmark the daily return is CRSP `SPRTRN`. The Healthcare Benchmark is aggregated using historical S&P 500 membership, date-effective Healthcare GICS, and exact prior-session market-cap weights. It uses observed CIZ total returns and compounds the legacy regular and delisting returns when both apply. The target benchmark change preserves the event clock, stock-return support and shared financial controls, including Early CAR.

The Healthcare Benchmark covers 4,147 market sessions through June 30, 2026. It excludes 7,214 security-days whose historical sector could not be established and 28 additional confirmed constituent-days without a usable return or lagged cap. If every unresolved security were included where the exposure can be valued, the median potential capitalization exposure is 2.25% and the largest observed value is 3.75%. A full upper bound could not be valued on 71 sessions. The new index has date-effective coverage with explicit gaps. [Benchmark validation](../phase2f_verified_benchmark_v1/validation.json) · [Historical coverage and unresolved weights](../healthcare_benchmark_audit_v1/unresolved_weight_exposure.csv)

| Test year | Events | Issuers | Coverage |
| --- | --- | --- | --- |
| 2022 | 206 | 63 | Complete |
| 2023 | 208 | 64 | Complete |
| 2024 | 204 | 62 | Complete |
| 2025 | 211 | 61 | Complete |
| 2026 | 104 | 59 | Partial |

## 3. Model Architecture

| Model | Final definition |
| --- | --- |
| A | All 16 financial and call-structure controls. |
| B | Controls plus a selected corrected LM9 representation. Forward selection, qualified single-feature ensemble, or PCA. |
| B* | Controls plus all nine corrected LM features, with estimator selection. |
| B v2 | Controls plus an advanced LM strategy selected in historical CV, with standard B as the fallback. |
| C | Controls plus selected FinBERT13 inputs. Forward selection or a qualified single-feature ensemble. |
| C* | Controls plus all 13 FinBERT features, with estimator selection. |
| C v2 | Controls plus an advanced FinBERT strategy selected in historical CV, with standard C as the fallback. |
| D | Combined LM and FinBERT. Historical validation chooses a joint interaction recipe or the equal-weight B v2 and C v2 ensemble. |

The corrected LM block preserves weak-modal answers and their prior-four-call change separately from uncertainty answers. Answer counts are normalized per 1,000 alphabetic tokens. FinBERT13 uses cached sentence-level classification aggregates for prepared remarks and answers. The signed sentiment gap is prepared minus answers. Its historical changes use prior calls. Transcript counts and weights in the structural controls are retained from the validated feature table.

Standard selection requires an incremental mean historical IC exceeding 0.001 at a forward step or to retain a language strategy over controls. Single-feature ensembles average up to four historically qualified recipes. LM PCA uses two, four or six components. Advanced candidates include fold-local LASSO interaction screening, residualization on controls, marginal screening, shallow XGBoost and a meta-ensemble of distinct advanced recipes clearing the standard recipe's gain threshold. The linear grid uses three named fixed ridge settings, the historical ridge alpha grid evaluated chronologically, and two Elastic Net settings. Depth-one and depth-two XGBoost are restricted to the advanced search. Settings, including duplicate numeric ridge aliases, are recorded in the run manifest.

Model D compares two candidates at each annual cutoff. D-Joint screens 88 prespecified language-by-financial products by fold-local LASSO. It forward-selects up to four interaction terms and includes their parent language features. A controls-only result is ineligible. D-Ensemble gives equal weight to the then-selected B v2 and C v2 forecasts. For a given fold or quarter, they fit the same ranked outcome and use the same training size, so averaging commutes with the fixed rank-score scaling. No holdout scores or outcomes calibrate the ensemble. The existing chronological folds already roll forward, so a second rolling strategy would duplicate the declared selection rule. Candidate comparisons reuse the same three inner years used to select component recipes. Their scores are selection statistics. [Final specification](specification_checklist.md) · [D candidates, folds, recipes and parameters](combined_candidate_validation.csv)

## 4. Experimental Design

Rolling 5Y uses the previous five calendar years of eligible events at each boundary. Expanding uses all eligible history from 2010. At the start of each test year, the previous three calendar years provide successive chronological validation folds. Each fits on earlier events whose labels matured strictly before that fold's cutoff. Annual selection requires that the historical validation labels have matured. Estimator, language features, strategy and hyperparameters then remain fixed until the next annual selection. Every quarter re-estimates preprocessing and coefficients from historical labels that mature before the refit cutoff.

Winsorization, transformations, median imputation, scaling, PCA, interaction screening and residualization use fit data only. Each held-out projection receives predictor columns only. The comparable score is the predicted training-target rank minus 0.5 and divided by the refit training count. Annual Rank IC is recomputed over the year's complete set of quarterly forecasts, regardless of quarter sizes. Comparison models share event identifiers, dates and targets within benchmark. The labels alone change between benchmarks.

Seven model categories were reused verbatim in three configurations. All eight categories were completed under Healthcare Benchmark Expanding, and the final D was selected anew in all four configurations. [Execution status](execution_status.csv) · [Historical fold boundaries](inner_fold_boundaries.csv) · [Quarterly fitted specifications](quarterly_fitted_specifications.csv)

## 5. Main Predictive Results

Mean IC and mean Δ weight 2022–2025 equally. Median Δ and positive/negative Δ years refer to the same four years. Intervals apply to the paired increment over A. Bootstrap draws reuse the same sampled events across model pairs, retain issuer clusters across years, and recalculate annual ICs before taking the four-year mean. The time sensitivity analysis samples adjacent two-month blocks within years. These 999-draw percentile intervals are pointwise. Time-block intervals require at least five occupied blocks in every included year. Partial 2026 is neither pooled into the headline nor extrapolated.

#### S&P 500 Benchmark · Rolling 5Y

| Model | 2022 | 2023 | 2024 | 2025 | Mean IC | Mean Δ vs A | Median Δ vs A | Δ years + / − | Issuer 95% CI | Time-block 95% CI | 2026 partial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | -0.0974 | -0.0684 | +0.1824 | -0.1886 | -0.0430 | 0.0000 | 0.0000 | 0 / 0 | — | — | +0.0973 |
| B | -0.0154 | -0.1479 | +0.1513 | -0.2120 | -0.0560 | -0.0130 | -0.0272 | 1 / 3 | [-0.0491, +0.0233] | [-0.0443, +0.0168] | +0.1347 |
| B* | -0.0573 | -0.1104 | +0.1028 | -0.1949 | -0.0649 | -0.0220 | -0.0242 | 1 / 3 | [-0.0653, +0.0249] | [-0.0590, +0.0123] | +0.0674 |
| B v2 | -0.0745 | -0.1375 | -0.0454 | -0.1938 | -0.1128 | -0.0698 | -0.0371 | 1 / 3 | [-0.1320, -0.0063] | [-0.0950, -0.0338] | +0.1460 |
| C | -0.0523 | -0.0894 | +0.2320 | -0.1510 | -0.0152 | +0.0278 | +0.0413 | 3 / 1 | [-0.0136, +0.0701] | [-0.0217, +0.0773] | +0.1546 |
| C* | -0.0936 | -0.0681 | +0.2463 | -0.1332 | -0.0122 | +0.0308 | +0.0296 | 4 / 0 | [-0.0173, +0.0805] | [-0.0363, +0.1010] | +0.0991 |
| C v2 | -0.0340 | -0.0167 | +0.0296 | -0.1510 | -0.0430 | 0.0000 | +0.0446 | 3 / 1 | [-0.0544, +0.0613] | [-0.0533, +0.0462] | +0.1546 |
| D | -0.0441 | -0.0678 | -0.0187 | -0.1736 | -0.0760 | -0.0331 | +0.0078 | 3 / 1 | [-0.0909, +0.0237] | [-0.0794, +0.0139] | +0.1700 |

#### S&P 500 Benchmark · Expanding

| Model | 2022 | 2023 | 2024 | 2025 | Mean IC | Mean Δ vs A | Median Δ vs A | Δ years + / − | Issuer 95% CI | Time-block 95% CI | 2026 partial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | -0.0676 | -0.0302 | -0.0631 | -0.1117 | -0.0682 | 0.0000 | 0.0000 | 0 / 0 | — | — | +0.0036 |
| B | -0.0761 | -0.1073 | -0.0682 | -0.1117 | -0.0908 | -0.0227 | -0.0068 | 0 / 3 | [-0.0463, -0.0006] | [-0.0451, -0.0017] | +0.0030 |
| B* | -0.0789 | -0.1166 | -0.0643 | -0.1095 | -0.0923 | -0.0242 | -0.0063 | 1 / 3 | [-0.0599, +0.0112] | [-0.0463, -0.0016] | -0.0052 |
| B v2 | -0.1876 | -0.0892 | -0.0682 | -0.1147 | -0.1149 | -0.0468 | -0.0320 | 0 / 4 | [-0.1013, +0.0114] | [-0.1073, +0.0414] | +0.1646 |
| C | -0.0397 | -0.0937 | -0.0556 | -0.1115 | -0.0751 | -0.0070 | +0.0038 | 3 / 1 | [-0.0448, +0.0300] | [-0.0560, +0.0310] | -0.0122 |
| C* | -0.0519 | -0.0666 | +0.0542 | -0.0906 | -0.0387 | +0.0294 | +0.0184 | 3 / 1 | [-0.0193, +0.0784] | [-0.0284, +0.0823] | +0.0145 |
| C v2 | +0.0373 | -0.0321 | -0.0965 | -0.1469 | -0.0595 | +0.0086 | -0.0176 | 1 / 3 | [-0.0476, +0.0604] | [-0.0524, +0.0792] | -0.0122 |
| D | +0.0373 | -0.0321 | -0.1068 | -0.0921 | -0.0484 | +0.0197 | +0.0089 | 2 / 2 | [-0.0365, +0.0769] | [-0.0384, +0.0885] | +0.0206 |

#### Healthcare Benchmark · Rolling 5Y

| Model | 2022 | 2023 | 2024 | 2025 | Mean IC | Mean Δ vs A | Median Δ vs A | Δ years + / − | Issuer 95% CI | Time-block 95% CI | 2026 partial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | -0.0250 | -0.1060 | +0.0915 | +0.1111 | +0.0179 | 0.0000 | 0.0000 | 0 / 0 | — | — | +0.2313 |
| B | -0.0098 | -0.0563 | +0.0905 | +0.1309 | +0.0388 | +0.0209 | +0.0175 | 3 / 1 | [-0.0072, +0.0521] | [-0.0123, +0.0529] | +0.2392 |
| B* | +0.0089 | -0.0615 | +0.0270 | +0.1143 | +0.0222 | +0.0043 | +0.0185 | 3 / 1 | [-0.0350, +0.0477] | [-0.0422, +0.0444] | +0.2165 |
| B v2 | -0.0232 | -0.0246 | +0.0836 | +0.0376 | +0.0184 | +0.0005 | -0.0030 | 2 / 2 | [-0.0398, +0.0413] | [-0.0391, +0.0419] | +0.2392 |
| C | -0.0745 | -0.0891 | +0.1391 | +0.1336 | +0.0273 | +0.0094 | +0.0197 | 3 / 1 | [-0.0237, +0.0466] | [-0.0338, +0.0454] | +0.2282 |
| C* | -0.0850 | -0.0648 | +0.1675 | +0.2112 | +0.0572 | +0.0393 | +0.0586 | 3 / 1 | [+0.0008, +0.0799] | [-0.0105, +0.0781] | +0.2186 |
| C v2 | -0.0745 | -0.1119 | +0.0577 | +0.1336 | +0.0012 | -0.0167 | -0.0198 | 1 / 3 | [-0.0653, +0.0323] | [-0.0811, +0.0459] | +0.2282 |
| D | -0.0296 | -0.0595 | +0.0656 | +0.1090 | +0.0214 | +0.0035 | -0.0034 | 1 / 3 | [-0.0400, +0.0477] | [-0.0485, +0.0512] | +0.1737 |

#### Healthcare Benchmark · Expanding

| Model | 2022 | 2023 | 2024 | 2025 | Mean IC | Mean Δ vs A | Median Δ vs A | Δ years + / − | Issuer 95% CI | Time-block 95% CI | 2026 partial |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | -0.0547 | -0.1202 | +0.0469 | +0.0129 | -0.0287 | 0.0000 | 0.0000 | 0 / 0 | — | — | +0.2728 |
| B | -0.0547 | -0.1129 | +0.0626 | +0.0451 | -0.0149 | +0.0138 | +0.0115 | 3 / 0 | [-0.0061, +0.0351] | [-0.0099, +0.0363] | +0.2953 |
| B* | -0.0565 | -0.1043 | +0.0326 | +0.0775 | -0.0127 | +0.0161 | +0.0070 | 2 / 2 | [-0.0175, +0.0490] | [-0.0233, +0.0524] | +0.2971 |
| B v2 | -0.0047 | -0.1683 | +0.0511 | +0.2274 | +0.0264 | +0.0551 | +0.0271 | 3 / 1 | [-0.0239, +0.1267] | [+0.0025, +0.1151] | +0.2602 |
| C | -0.0742 | -0.1228 | +0.0877 | +0.0880 | -0.0053 | +0.0234 | +0.0191 | 2 / 2 | [-0.0035, +0.0480] | [-0.0158, +0.0626] | +0.2507 |
| C* | -0.0870 | -0.0607 | +0.1419 | +0.2055 | +0.0499 | +0.0786 | +0.0772 | 3 / 1 | [+0.0398, +0.1162] | [+0.0210, +0.1270] | +0.2481 |
| C v2 | +0.0061 | -0.1867 | +0.1310 | -0.1165 | -0.0416 | -0.0128 | -0.0029 | 2 / 2 | [-0.0794, +0.0485] | [-0.0781, +0.0606] | +0.3084 |
| D | -0.0067 | -0.1974 | +0.0857 | -0.0743 | -0.0482 | -0.0194 | -0.0192 | 2 / 2 | [-0.0910, +0.0490] | [-0.0752, +0.0405] | +0.2864 |

![Figure 1. Eight-model comparison across both benchmarks and training windows.](figures/mean_rank_ic.svg)

*Figure 1. Eight-model comparison across both benchmarks and training windows.*

![Figure 2. Annual Rank IC for the baseline and three language categories. The dashed segment leads to partial 2026.](figures/annual_rank_ic.svg)

*Figure 2. Annual Rank IC for the baseline and three language categories. The dashed segment leads to partial 2026.*

![Figure 3. Incremental IC versus Model A with paired issuer-clustered 95% intervals.](figures/incremental_rank_ic.svg)

*Figure 3. Incremental IC versus Model A with paired issuer-clustered 95% intervals.*

[Annual metrics and partial-year increments](annual_rank_ic.csv) · [Four-year summaries and negative-year counts](mean_annual_rank_ic.csv) · [All paired annual intervals](paired_rank_ic_intervals.csv)

## 6. Cross-Year Robustness

The annual table shows when absolute IC is negative. The following counts summarize the number of negative quarterly ICs in the 16 quarters of the complete test years. The quarterly supplement also reports sample sizes, strategy and scores for both partial-2026 quarters.

| Setting | A | B | B* | B v2 | C | C* | C v2 | D |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S&P 500 Benchmark · Rolling 5Y | 7/16 | 8/16 | 8/16 | 9/16 | 5/16 | 7/16 | 6/16 | 7/16 |
| S&P 500 Benchmark · Expanding | 9/16 | 10/16 | 9/16 | 9/16 | 10/16 | 10/16 | 9/16 | 9/16 |
| Healthcare Benchmark · Rolling 5Y | 8/16 | 6/16 | 6/16 | 9/16 | 8/16 | 6/16 | 8/16 | 7/16 |
| Healthcare Benchmark · Expanding | 9/16 | 7/16 | 6/16 | 6/16 | 5/16 | 5/16 | 9/16 | 11/16 |

The training-window comparison holds the event set and benchmark constant. Each entry is the four-year mean IC under Expanding less the corresponding Rolling 5Y mean.

| Model | S&P 500 Benchmark Δ Expanding − Rolling 5Y | Healthcare Benchmark Δ Expanding − Rolling 5Y |
| --- | --- | --- |
| A | -0.0252 | -0.0466 |
| B | -0.0348 | -0.0538 |
| B* | -0.0274 | -0.0348 |
| B v2 | -0.0022 | +0.0080 |
| C | -0.0599 | -0.0326 |
| C* | -0.0266 | -0.0073 |
| C v2 | -0.0165 | -0.0428 |
| D | +0.0276 | -0.0695 |

![Figure 4. Training-window sensitivity of the primary Rank IC measure.](figures/training_window_sensitivity.svg)

*Figure 4. Training-window sensitivity of the primary Rank IC measure.*

Model D's annual recipe switches illustrate selection sensitivity. D-Ensemble can incorporate the standard fallback within B v2 or C v2, according to the already frozen rules. A positive validation margin can coexist with a negative out-of-sample increment.

| Setting | 2022 | 2023 | 2024 | 2025 | 2026 partial |
| --- | --- | --- | --- | --- | --- |
| S&P 500 Benchmark · Rolling 5Y | D-Joint | D-Ensemble | D-Ensemble | D-Ensemble | D-Ensemble |
| S&P 500 Benchmark · Expanding | D-Joint | D-Joint | D-Joint | D-Joint | D-Joint |
| Healthcare Benchmark · Rolling 5Y | D-Joint | D-Ensemble | D-Ensemble | D-Ensemble | D-Joint |
| Healthcare Benchmark · Expanding | D-Ensemble | D-Ensemble | D-Ensemble | D-Joint | D-Ensemble |

Fallback frequency across the five selection cutoffs provides an additional measure of recipe stability.

| Setting | B controls fallback | C controls fallback | B v2 standard fallback | C v2 standard fallback |
| --- | --- | --- | --- | --- |
| S&P 500 Benchmark · Rolling 5Y | 0 | 0 | 0 | 2 |
| S&P 500 Benchmark · Expanding | 1 | 0 | 1 | 1 |
| Healthcare Benchmark · Rolling 5Y | 0 | 0 | 1 | 3 |
| Healthcare Benchmark · Expanding | 1 | 0 | 0 | 0 |

The advanced models do not produce uniform gains relative to their standard counterparts across matched settings. The full all-feature specifications and the individual advanced strategies are useful comparators, but the data and selection records do not establish one stable collection of features, estimators and hyperparameters across periods.

![Figure 5. Estimator families by cutoff and feature counts for all eight categories.](figures/estimator_feature_stability.svg)

*Figure 5. Estimator families by cutoff and feature counts for all eight categories.*

[Quarterly metrics](quarterly_rank_ic.csv) · [Annual estimator and feature selections](selection_stability.csv) · [Selection frequencies](selection_frequency.csv)

## 7. Linguistic Feature Interpretation

The explanatory analysis reuses the five earlier Rolling 5Y cutoff fits for each benchmark. Separate regressions condition corrected LM9 or FinBERT13 on the same 16 controls. The dependent variable is realized CAR in basis points. A coefficient is the change in fitted CAR for a one-standard-deviation increase in one training-processed predictor. Issuer-clustered standard errors use GVKEY, with a small-sample correction. The sign counts reflect overlapping training samples. Within-fit Benjamini–Hochberg adjustments encompass the estimated slopes in that fit. They do not adjust across benchmarks, windows and repeated fits.

| Benchmark | Language block | Features | Same sign in 5 fits | Nominal p < 0.05 in all 5 | BH p < 0.05 in all 5 |
| --- | --- | --- | --- | --- | --- |
| S&P 500 Benchmark | LM9 | 9 | 5 | 0 | 0 |
| S&P 500 Benchmark | FinBERT13 | 13 | 7 | 0 | 0 |
| Healthcare Benchmark | LM9 | 9 | 4 | 0 | 0 |
| Healthcare Benchmark | FinBERT13 | 13 | 8 | 0 | 0 |

The table below supplies reference associations from the financial-only regression and two language examples. These associations describe in-sample explanatory fits. They do not establish incremental OOS ranking or causal effects.

| Benchmark | Specification | Feature | Median coefficient (bp) | Median t | Nominal hits / 5 | BH hits / 5 |
| --- | --- | --- | --- | --- | --- | --- |
| S&P 500 Benchmark | Controls | sue | -5.4 | -0.22 | 0 | 0 |
| S&P 500 Benchmark | Controls | car_-1_1 | +2.8 | +0.13 | 0 | 0 |
| S&P 500 Benchmark | Controls | size | -20.0 | -0.69 | 0 | 0 |
| S&P 500 Benchmark | Controls | n_analysts | -5.3 | -0.24 | 0 | 0 |
| S&P 500 Benchmark | LM9 | tone_prepared_chg | -62.5 | -2.55 | 4 | 1 |
| S&P 500 Benchmark | FinBERT13 | fb_sent_prepared | +529.8 | +2.47 | 4 | 0 |
| Healthcare Benchmark | Controls | sue | +3.7 | +0.15 | 1 | 1 |
| Healthcare Benchmark | Controls | car_-1_1 | +1.9 | +0.07 | 0 | 0 |
| Healthcare Benchmark | Controls | size | -4.8 | -0.19 | 0 | 0 |
| Healthcare Benchmark | Controls | n_analysts | -24.9 | -0.90 | 0 | 0 |
| Healthcare Benchmark | LM9 | tone_prepared_chg | -46.1 | -1.79 | 2 | 1 |
| Healthcare Benchmark | FinBERT13 | fb_sent_prepared | +417.3 | +2.22 | 3 | 0 |

![Figure 6. Median language coefficients in basis points and issuer-clustered t-statistics for each historical fit.](figures/linguistic_coefficients.svg)

*Figure 6. Median language coefficients in basis points and issuer-clustered t-statistics for each historical fit.*

[All coefficients, clustered standard errors and t-statistics](feature_significance.csv) · [Coefficient sign and significance counts](feature_sign_stability.csv)

## 8. Economic Significance

Each annual or quarterly group sorts normalized OOS predictions into five predefined equal-frequency bins. Ties stay intact and the group is marked unavailable if five distinct bins cannot be formed. Annual gates require 50 events and 20 issuers. Quarterly gates require 25 and 15. The Q5−Q1 spread is the difference between the realized mean CAR of the highest and lowest bins, in basis points. The figure and table weight the four complete years equally. The paired bootstrap re-forms quintiles in each resample and uses the same sampled events across models. Quarterly time-block intervals and inadequately supported draws are left unavailable.

| Setting | Model | Mean Q5−Q1 (bp) | Mean Δ vs A (bp) | Issuer 95% CI (bp) | Time-block 95% CI (bp) |
| --- | --- | --- | --- | --- | --- |
| S&P 500 Benchmark · Rolling 5Y | A | -130.4 | 0.0 | — | — |
| S&P 500 Benchmark · Rolling 5Y | B | -183.7 | -53.4 | [-124.1, +81.7] | [-143.5, +79.7] |
| S&P 500 Benchmark · Rolling 5Y | C | -134.2 | -3.9 | [-100.9, +131.0] | [-122.7, +129.0] |
| S&P 500 Benchmark · Rolling 5Y | D | -198.9 | -68.5 | [-203.6, +49.2] | [-184.5, +59.8] |
| S&P 500 Benchmark · Expanding | A | -96.6 | 0.0 | — | — |
| S&P 500 Benchmark · Expanding | B | -143.0 | -46.5 | [-147.7, +49.1] | [-124.9, +31.4] |
| S&P 500 Benchmark · Expanding | C | -144.6 | -48.0 | [-154.0, +99.7] | [-156.2, +113.0] |
| S&P 500 Benchmark · Expanding | D | -154.3 | -57.7 | [-192.2, +136.1] | [-149.7, +119.6] |
| Healthcare Benchmark · Rolling 5Y | A | -38.6 | 0.0 | — | — |
| Healthcare Benchmark · Rolling 5Y | B | +36.5 | +75.1 | [-61.1, +144.4] | [-42.7, +121.0] |
| Healthcare Benchmark · Rolling 5Y | C | -41.2 | -2.6 | [-129.3, +132.6] | [-98.4, +95.1] |
| Healthcare Benchmark · Rolling 5Y | D | -21.5 | +17.1 | [-112.7, +185.0] | [-87.8, +153.1] |
| Healthcare Benchmark · Expanding | A | -138.4 | 0.0 | — | — |
| Healthcare Benchmark · Expanding | B | -109.9 | +28.6 | [-47.4, +120.8] | [-35.3, +116.8] |
| Healthcare Benchmark · Expanding | C | -42.3 | +96.1 | [-22.5, +184.1] | [+4.7, +195.4] |
| Healthcare Benchmark · Expanding | D | -152.1 | -13.7 | [-204.1, +172.1] | [-124.2, +157.5] |

![Figure 7. Realized CAR by forecast quintile for A, B, C and D across complete years.](figures/realized_car_by_quintile.svg)

*Figure 7. Realized CAR by forecast quintile for A, B, C and D across complete years.*

![Figure 8. Annual Q5−Q1 spread relative to Model A. Partial 2026 is displayed separately.](figures/annual_quintile_spread_change.svg)

*Figure 8. Annual Q5−Q1 spread relative to Model A. Partial 2026 is displayed separately.*

A higher Rank IC can arise from improvement in the middle of the ranking, without increasing separation between its tails. All 12 issuer intervals for B, C and D over A in the table include zero. The largest positive increment is C under Healthcare Benchmark Expanding at +96.1 bp. Its issuer interval is [-22.5, +184.1] bp and its time-block interval is [+4.7, +195.4] bp. The observed event spreads and their uncertainty do not establish portfolio returns. The supplementary tables retain the other four model categories, all available quarters, and the partial annual sample. [Quintile means](quintile_car.csv) · [Annual and quarterly spreads](quintile_spreads.csv) · [Paired spread intervals](paired_quintile_intervals.csv)

## 9. Cross-Sector Research Interpretation

The Consumer Discretionary chronological reference reports 3,728 training and 166 holdout events under both its broad-market and sector adjustments. Its holdout follows a single end-2023 training cutoff and uses a 35-calendar-day purge in the corrected comparison. Its model pool includes tree ensembles and its combined-language candidate was evaluated inside its Model C alternatives. Its published counts and timing do not establish that historical membership and GICS exclusions were treated as in this study.

The Information Technology FinBERT reference reports 3,487 training and 204 holdout events for its broad-market option, with language coverage of 3,501 of 4,156 calls in the archive. Its sector and broad-market alternatives use that study's event universe and benchmark construction. The archived workflow uses chronological validation for forward selection and some feature filters, but also ranks final alternatives on the holdout. Historical sector coverage and publication timing have not been harmonized across the three sectors.

Healthcare retains the conceptual controls, selected-language, full-block and ensemble comparisons. Its corrected LM9, explicit date-effective eligibility, mature labels, fixed annual selection and repeated quarterly refits define a different protocol. Model D is a separate annual category. The reference methods establish conceptual alignment; their ICs are unsuitable as a direct sector ranking. The two read-only comparison revisions and implementation decisions are recorded in the [specification checklist](specification_checklist.md).

## 10. Systematic Linguistic Alpha Strategy Implications

The evidence favors evaluating a small, prespecified language block and the existing financial baseline on truly prospective events before extending the search over architectures. Average IC changes across windows and benchmarks and the tail-spread response can diverge from overall ranking. The advanced families add configuration degrees of freedom, and the earlier positive scores that recur in some settings do not translate into a reliably positive paired increment across protocols. The primary statistic quantifies predictive ranking. It does not price an executable trade.

A strategy test needs actual transcript and score availability, a tradeable entry price with an explicit lag, predefined exits and a holding period, aggregation of overlapping calls, issuer and sector exposure constraints, and implementation with liquidity, turnover, and transaction costs. Holding-period and entry assumptions must be fixed ahead of the prospective test.

## 11. Limitations and Future Research

- Historical GICS remains incomplete. The exclusion counts and potential capitalization weights limit the interpretation of the Healthcare Benchmark.
- Transcript inclusion and source availability can vary across years and issuers. The signal-time proxy does not demonstrate exact vendor publication or score-completion timestamps. A Day +2 close-to-close return begins at the Day +1 close, which can precede the signal bound. Some underlying financial fields also have weaker intraday point-in-time evidence than would be required for execution.
- Repeated issuers, overlapping CAR windows and market-wide dependence are addressed in separate issuer and time sensitivity checks. Neither approach eliminates uncertainty from limited sector samples. Partial 2026 has limited time blocks and cannot stand in for a complete year.
- Candidate comparisons share folds, training windows overlap, and multiple metrics are reported. Pointwise intervals and within-fit coefficient adjustments leave cross-model and cross-period multiplicity unresolved. Estimates after historical selection can vary materially with the window.
- Independent prospective evaluation is needed before policy, entry timing, costs, or portfolio constraints can be chosen for deployment.

## 12. Conclusion

Earnings-call language adds conditional predictive information in some Healthcare settings. The complete 2022–2025 comparison, paired uncertainty, changing feature selections and quintile results do not establish a robust, generalizable systematic investment factor. The results justify a focused prospective validation with an executable signal clock and prespecified economic thresholds.

## Technical Appendix

### Frozen feature sets

- **Financial and structural controls** — `sue`, `surprise_pct`, `vol_pre`, `car_-1_1`, `mom`, `bm`, `size`, `dispersion`, `avg_answer_words`, `words_prepared`, `words_questions`, `words_answers`, `n_questions`, `n_answers`, `n_analysts`, `prior_calls_observed`.
- **Corrected LM9** — `tone_prepared`, `tone_answers`, `hedging_prepared`, `hedging_answers`, `uncertainty_answers`, `tone_gap`, `tone_prepared_chg`, `tone_answers_chg`, `hedging_answers_chg`.
- **FinBERT13** — `fb_sent_prepared`, `fb_sent_answers`, `fb_pos_pct_prepared`, `fb_neg_pct_prepared`, `fb_pos_pct_answers`, `fb_neg_pct_answers`, `fb_sent_std_prepared`, `fb_sent_std_answers`, `fb_sent_gap`, `fb_sent_prepared_chg`, `fb_sent_answers_chg`, `fb_n_sent_prepared`, `fb_n_sent_answers`.

### Reconciliation and local provenance

The final matrix comprises 32 benchmark–window–model cells and 29,856 forecasts, including 19,593 unchanged saved scores. Validation reproduced 160 annual and 576 quarterly ICs, 727 available quintile spreads, and summary checks for 700 saved explanatory coefficients. The 20 annual D decisions were reconciled to historical validation, including the advanced component recipes and exact raw-score averaging. The SHA-256 values of 212 frozen files matched before and after execution.

[Run manifest](experiment_manifest.json) · [Reconciliation counts](quantitative_validation.json) · [Local event-level forecasts](oos_predictions.csv) · [Local ensemble forecasts](ensemble_components.csv) · [Local quintile assignments](quintile_membership_local.csv)

[Alignment runner](../../../scripts/healthcare_final_alignment.py) · [Diagnostics](../../../scripts/healthcare_final_diagnostics.py) · [Figures](../../../scripts/healthcare_final_figures.py) · [Report renderer](../../../scripts/healthcare_final_report.py)
