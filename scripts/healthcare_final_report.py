"""Write the final English research report from validated tables and figures."""

import json

import numpy as np
import pandas as pd

from healthcare_final_alignment import CONFIGS, MODELS, NAMES, OUT
from healthcare_final_diagnostics import ECONOMIC, read


FIGURES = ('mean_rank_ic','annual_rank_ic','incremental_rank_ic','training_window_sensitivity',
           'estimator_feature_stability','linguistic_coefficients','realized_car_by_quintile',
           'annual_quintile_spread_change')
ARCHITECTURE = [
    ('A','All 16 financial and call-structure controls.'),
    ('B','Controls plus a selected corrected LM9 representation. Forward selection, qualified single-feature ensemble, or PCA.'),
    ('B*','Controls plus all nine corrected LM features, with estimator selection.'),
    ('B v2','Controls plus an advanced LM strategy selected in historical CV, with standard B as the fallback.'),
    ('C','Controls plus selected FinBERT13 inputs. Forward selection or a qualified single-feature ensemble.'),
    ('C*','Controls plus all 13 FinBERT features, with estimator selection.'),
    ('C v2','Controls plus an advanced FinBERT strategy selected in historical CV, with standard C as the fallback.'),
    ('D','Combined LM and FinBERT. Historical validation chooses a joint interaction recipe or the equal-weight B v2 and C v2 ensemble.'),
]


def table(head, rows):
    return '\n'.join(['| '+' | '.join(head)+' |', '| '+' | '.join('---' for _ in head)+' |',
                      *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def f(value, digits=4, signed=True):
    if not np.isfinite(value):
        return '—'
    rounded = round(value,digits)
    return f'{rounded:+.{digits}f}' if signed and rounded else f'{abs(rounded) if rounded==0 else rounded:.{digits}f}'


def interval(row, digits=4, units=('lower','upper')):
    return f'[{f(row[units[0]],digits)}, {f(row[units[1]],digits)}]' if row.available else '—'


def chart(number, name, caption):
    return f'![Figure {number}. {caption}](figures/{name}.svg)\n\n*Figure {number}. {caption}*'


def config_name(config):
    domain, window, _, _ = CONFIGS[config]
    return f'{NAMES[domain]} · {window}'


def model_tables(means, annual, ci):
    rows = []
    for config in CONFIGS:
        summ = means.loc[means.configuration.eq(config)].set_index('model_label')
        results = annual.loc[annual.configuration.eq(config)].pivot(index='model_label',columns='test_year',values='rank_ic')
        choice = ci.loc[ci.configuration.eq(config) & ci.period.eq('2022–2025 mean')].set_index(['left','method'])
        result = []
        for model in MODELS:
            s = summ.loc[model]
            bounds = [interval(choice.loc[(model,m)]) for m in ('issuer_cluster','two_month_moving_block')] if model!='A' else ['—','—']
            result.append([model,*[f(results.at[model,y]) for y in range(2022,2026)],f(s.mean_annual_ic),
                           f(s.mean_incremental_ic),f(s.median_incremental_ic),
                           f'{s.positive_incremental_years} / {s.negative_incremental_years}',*bounds,f(results.at[model,2026])])
        rows.append(f'#### {config_name(config)}\n\n'+table([
            'Model','2022','2023','2024','2025','Mean IC','Mean Δ vs A','Median Δ vs A','Δ years + / −',
            'Issuer 95% CI','Time-block 95% CI','2026 partial'],result))
    return '\n\n'.join(rows)


def window_table(means):
    orders=['S&P 500 Benchmark','Healthcare Benchmark']
    data = means.pivot(index='model_label',columns=['benchmark','window'],values='mean_annual_ic')
    return table(['Model',*[f'{b} Δ Expanding − Rolling 5Y' for b in orders]],
                 [[m,*[f(data.at[m,(b,'Expanding')]-data.at[m,(b,'Rolling 5Y')]) for b in orders]] for m in MODELS])


def complete_year_quartiles(quarter):
    rows=[]
    for config in CONFIGS:
        g = quarter.loc[quarter.configuration.eq(config) & ~quarter.partial]
        rows.append([config_name(config),*[f'{g.loc[g.model_label.eq(m),"rank_ic"].lt(0).sum()}/16' for m in MODELS]])
    return table(['Setting','A','B','B*','B v2','C','C*','C v2','D'],rows)


def coefficient_summary(coeff,sign):
    order = list(NAMES.values())
    data = []
    for b in order:
        for family in ('LM9','FinBERT13'):
            s = sign.loc[sign.benchmark.eq(b)&sign.feature_family.eq(family)]
            data.append([b,family,len(s),int((s[['sign_positive','sign_negative']].max(axis=1)==5).sum()),
                         int(s.nominal_p_under_05.eq(5).sum()),int(s.fdr_under_05.eq(5).sum())])
    t1 = table(['Benchmark','Language block','Features','Same sign in 5 fits','Nominal p < 0.05 in all 5','BH p < 0.05 in all 5'],data)
    metrics=[]
    for b in order:
        for key,features in [('Controls',('sue','car_-1_1','size','n_analysts')),
                             ('LM9',('tone_prepared_chg',)),('FinBERT13',('fb_sent_prepared',))]:
            subset = coeff.loc[coeff.benchmark.eq(b)&coeff.specification.eq(key)]
            for name in features:
                row = subset.loc[subset.feature.eq(name)]
                metrics.append([b,key,name,f(row.coefficient_bp.median(),1),f(row.t_statistic.median(),2),
                                int(row.p_value.lt(.05).sum()),int(row.fdr_bh_within_fit.lt(.05).sum())])
    t2=table(['Benchmark','Specification','Feature','Median coefficient (bp)','Median t','Nominal hits / 5','BH hits / 5'],metrics)
    return t1,t2


def economic_table(spreads, paired):
    full = spreads.loc[spreads.scope.eq('Annual') & ~spreads.partial]
    base = full.groupby(['configuration','model_label']).q5_minus_q1_bp.mean()
    sliced=paired.loc[paired.scope.eq('Equal-year')].set_index(['configuration','model_label','method'])
    rows=[]
    for config in CONFIGS:
        for m in ECONOMIC:
            pair = [sliced.loc[(config,m,k)] for k in ('issuer_cluster','two_month_moving_block')] if m!='A' else []
            point = base.at[(config,m)]
            rows.append([config_name(config),m,f(point,1),f(point-base.at[(config,'A')],1),
                         *([interval(p,1,('lower_bp','upper_bp')) for p in pair] if pair else ['—','—'])])
    return table(['Setting','Model','Mean Q5−Q1 (bp)','Mean Δ vs A (bp)','Issuer 95% CI (bp)','Time-block 95% CI (bp)'],rows)


def main():
    pred=read('oos_predictions')
    annual=read('annual_rank_ic')
    quarter=read('quarterly_rank_ic')
    means=read('mean_annual_rank_ic')
    ci=read('paired_rank_ic_intervals')
    d=read('combined_candidate_validation')
    stability=read('selection_stability')
    coeff=read('feature_significance')
    sign=read('feature_sign_stability')
    spreads=read('quintile_spreads')
    paired=read('paired_quintile_intervals')
    status=read('execution_status')
    validation=json.loads((OUT/'quantitative_validation.json').read_text(encoding='utf-8'))
    manifest=json.loads((OUT/'experiment_manifest.json').read_text(encoding='utf-8'))
    assert len(status)==4 and status.status.eq('complete').all()
    assert all((OUT/'figures'/f'{name}.svg').is_file() for name in FIGURES)
    subset = means.set_index(['configuration','model_label'])
    full_ci=ci.loc[ci.period.eq('2022–2025 mean')]
    full_spread=paired.loc[paired.scope.eq('Equal-year')]
    arr = [(k,*[f(subset.at[(k,m),'mean_incremental_ic']) for m in ('B','C','D')]) for k in CONFIGS]
    key_results=table(['Setting','B − A','C − A','D − A'],[[config_name(k),b,c,dv] for k,b,c,dv in arr])
    complete = pred.loc[pred.configuration.eq('market_rolling')&pred.model_label.eq('A')]
    first_day,last_day=complete.call_date.min(),complete.call_date.max()
    counts=complete.groupby('test_year').agg(events=('transcriptid','size'),issuers=('gvkey','nunique')).reset_index()
    count_table=table(['Test year','Events','Issuers','Coverage'],[[r.test_year,r.events,r.issuers,'Partial' if r.test_year==2026 else 'Complete'] for r in counts.itertuples()])
    coef_sign,coef_examples=coefficient_summary(coeff,sign)
    choices=d.loc[d.selected]
    choice_table=table(['Setting','2022','2023','2024','2025','2026 partial'],[
        [config_name(k),*choices.loc[choices.configuration.eq(k)].sort_values('test_year').strategy] for k in CONFIGS])
    fallback=table(['Setting','B controls fallback','C controls fallback','B v2 standard fallback','C v2 standard fallback'],[
        [config_name(k),*[stability.loc[stability.configuration.eq(k)].strategy.eq(s).sum() for s in
                         ('B.controls_fallback','C.controls_fallback','B v2.standard_fallback','C v2.standard_fallback')]] for k in CONFIGS])
    mean_lookup=full_ci.pivot(index=['configuration','left'],columns='method',values=['lower','upper'])
    robust=mean_lookup.loc[((mean_lookup['lower']>0).all(axis=1))|((mean_lookup['upper']<0).all(axis=1))]
    robustness = ('No increment has a same-direction 95% interval excluding zero under both resampling methods.'
                  if robust.empty else 'The following pointwise increments have same-direction intervals excluding zero under both methods: '+
                  ', '.join(f'{config_name(k)}, {m} versus A' for k,m in robust.index)+'.')
    standout=full_ci.loc[full_ci.configuration.eq('sector_expanding') & full_ci.left.eq('C*')].set_index('method')
    leader=f(subset.at[('sector_expanding','C*'),'mean_incremental_ic'])
    lead_issuer=interval(standout.loc['issuer_cluster'])
    lead_time=interval(standout.loc['two_month_moving_block'])
    sector_c=full_spread.loc[full_spread.configuration.eq('sector_expanding') & full_spread.model_label.eq('C')].set_index('method')
    lift=f(sector_c.loc['issuer_cluster','point_bp'],1)
    spread_issuer=interval(sector_c.loc['issuer_cluster'],1,('lower_bp','upper_bp'))
    spread_time=interval(sector_c.loc['two_month_moving_block'],1,('lower_bp','upper_bp'))
    language = manifest['feature_sets']
    features='\n'.join(f'- **{title}** — '+', '.join(f'`{x}`' for x in language[key])+'.' for title,key in
                       [('Financial and structural controls','controls'),('Corrected LM9','corrected_lm9'),('FinBERT13','finbert13')])
    report=f'''# Healthcare Linguistic Alpha

**Final research report**  
*Earnings-call language and forward abnormal returns in historical S&P 500 Healthcare events*

## 1. Executive Summary

This study asks whether earnings-call language improves the ranking of Healthcare stocks by subsequent abnormal return beyond 16 financial and call-structure controls. The final design compares eight model categories and two training windows on the same 933 events under the S&P 500 Benchmark and Healthcare Benchmark. The primary score gives equal weight to the four complete test years, 2022–2025. The 2026 results are partial and reported separately.

{key_results}

The incremental ICs change with the target benchmark and training history. The clearest positive result was C* under Healthcare Benchmark Expanding, with a mean increment of **{leader}** and pointwise intervals of {lead_issuer} by issuer and {lead_time} by time block. These intervals do not account for searching across the reported specifications. {robustness} The combined model's issuer intervals include zero in all four settings. The practical use of these results is to narrow a prospective test with a defined entry time and a financial baseline.

## 2. Data and Target Construction

The Healthcare universe applies historical S&P 500 eligibility and date-effective Healthcare sector classifications to earnings calls. The prepared input has 3,402 calls with the requisite frozen market inputs before the final long-horizon test gates. The common OOS sample runs from {first_day} to {last_day}. Event timing uses the New York local date and a fixed 16:00 cutoff. A call before 16:00 on a CRSP session uses that session as Day 0. Calls at or after 16:00, or on nontrading days, advance to the next CRSP session. The conservative signal proxy is just after the Day +1 close bound and must precede Day +2 open. All target sessions and maturity checks follow the existing CRSP calendar convention.

CAR[+2,+20] sums the daily difference between the stock total return and the corresponding benchmark return over the frozen Day +2 through Day +20 stock-return support. Through 2024 the legacy vintage uses its minimum observed-return support and its documented delisting truncation. From 2025 the CIZ vintage requires complete coverage for the window. Benchmark returns align by stock trading session. Under the S&P 500 Benchmark the daily return is CRSP `SPRTRN`. The Healthcare Benchmark is aggregated using historical S&P 500 membership, date-effective Healthcare GICS, and exact prior-session market-cap weights. It uses observed CIZ total returns and compounds the legacy regular and delisting returns when both apply. The target benchmark change preserves the event clock, stock-return support and shared financial controls, including Early CAR.

The Healthcare Benchmark covers 4,147 market sessions through June 30, 2026. It excludes 7,214 security-days whose historical sector could not be established and 28 additional confirmed constituent-days without a usable return or lagged cap. If every unresolved security were included where the exposure can be valued, the median potential capitalization exposure is 2.25% and the largest observed value is 3.75%. A full upper bound could not be valued on 71 sessions. The new index has date-effective coverage with explicit gaps. [Benchmark validation](../phase2f_verified_benchmark_v1/validation.json) · [Historical coverage and unresolved weights](../healthcare_benchmark_audit_v1/unresolved_weight_exposure.csv)

{count_table}

## 3. Model Architecture

{table(['Model','Final definition'],ARCHITECTURE)}

The corrected LM block preserves weak-modal answers and their prior-four-call change separately from uncertainty answers. Answer counts are normalized per 1,000 alphabetic tokens. FinBERT13 uses cached sentence-level classification aggregates for prepared remarks and answers. The signed sentiment gap is prepared minus answers. Its historical changes use prior calls. Transcript counts and weights in the structural controls are retained from the validated feature table.

Standard selection requires an incremental mean historical IC exceeding 0.001 at a forward step or to retain a language strategy over controls. Single-feature ensembles average up to four historically qualified recipes. LM PCA uses two, four or six components. Advanced candidates include fold-local LASSO interaction screening, residualization on controls, marginal screening, shallow XGBoost and a meta-ensemble of distinct advanced recipes clearing the standard recipe's gain threshold. The linear grid uses three named fixed ridge settings, the historical ridge alpha grid evaluated chronologically, and two Elastic Net settings. Depth-one and depth-two XGBoost are restricted to the advanced search. Settings, including duplicate numeric ridge aliases, are recorded in the run manifest.

Model D compares two candidates at each annual cutoff. D-Joint screens 88 prespecified language-by-financial products by fold-local LASSO. It forward-selects up to four interaction terms and includes their parent language features. A controls-only result is ineligible. D-Ensemble gives equal weight to the then-selected B v2 and C v2 forecasts. For a given fold or quarter, they fit the same ranked outcome and use the same training size, so averaging commutes with the fixed rank-score scaling. No holdout scores or outcomes calibrate the ensemble. The existing chronological folds already roll forward, so a second rolling strategy would duplicate the declared selection rule. Candidate comparisons reuse the same three inner years used to select component recipes. Their scores are selection statistics. [Final specification](specification_checklist.md) · [D candidates, folds, recipes and parameters](combined_candidate_validation.csv)

## 4. Experimental Design

Rolling 5Y uses the previous five calendar years of eligible events at each boundary. Expanding uses all eligible history from 2010. At the start of each test year, the previous three calendar years provide successive chronological validation folds. Each fits on earlier events whose labels matured strictly before that fold's cutoff. Annual selection requires that the historical validation labels have matured. Estimator, language features, strategy and hyperparameters then remain fixed until the next annual selection. Every quarter re-estimates preprocessing and coefficients from historical labels that mature before the refit cutoff.

Winsorization, transformations, median imputation, scaling, PCA, interaction screening and residualization use fit data only. Each held-out projection receives predictor columns only. The comparable score is the predicted training-target rank minus 0.5 and divided by the refit training count. Annual Rank IC is recomputed over the year's complete set of quarterly forecasts, regardless of quarter sizes. Comparison models share event identifiers, dates and targets within benchmark. The labels alone change between benchmarks.

Seven model categories were reused verbatim in three configurations. All eight categories were completed under Healthcare Benchmark Expanding, and the final D was selected anew in all four configurations. [Execution status](execution_status.csv) · [Historical fold boundaries](inner_fold_boundaries.csv) · [Quarterly fitted specifications](quarterly_fitted_specifications.csv)

## 5. Main Predictive Results

Mean IC and mean Δ weight 2022–2025 equally. Median Δ and positive/negative Δ years refer to the same four years. Intervals apply to the paired increment over A. Bootstrap draws reuse the same sampled events across model pairs, retain issuer clusters across years, and recalculate annual ICs before taking the four-year mean. The time sensitivity analysis samples adjacent two-month blocks within years. These 999-draw percentile intervals are pointwise. Time-block intervals require at least five occupied blocks in every included year. Partial 2026 is neither pooled into the headline nor extrapolated.

{model_tables(means,annual,ci)}

{chart(1,FIGURES[0],'Eight-model comparison across both benchmarks and training windows.')}

{chart(2,FIGURES[1],'Annual Rank IC for the baseline and three language categories. The dashed segment leads to partial 2026.')}

{chart(3,FIGURES[2],'Incremental IC versus Model A with paired issuer-clustered 95% intervals.')}

[Annual metrics and partial-year increments](annual_rank_ic.csv) · [Four-year summaries and negative-year counts](mean_annual_rank_ic.csv) · [All paired annual intervals](paired_rank_ic_intervals.csv)

## 6. Cross-Year Robustness

The annual table shows when absolute IC is negative. The following counts summarize the number of negative quarterly ICs in the 16 quarters of the complete test years. The quarterly supplement also reports sample sizes, strategy and scores for both partial-2026 quarters.

{complete_year_quartiles(quarter)}

The training-window comparison holds the event set and benchmark constant. Each entry is the four-year mean IC under Expanding less the corresponding Rolling 5Y mean.

{window_table(means)}

{chart(4,FIGURES[3],'Training-window sensitivity of the primary Rank IC measure.')}

Model D's annual recipe switches illustrate selection sensitivity. D-Ensemble can incorporate the standard fallback within B v2 or C v2, according to the already frozen rules. A positive validation margin can coexist with a negative out-of-sample increment.

{choice_table}

Fallback frequency across the five selection cutoffs provides an additional measure of recipe stability.

{fallback}

The advanced models do not produce uniform gains relative to their standard counterparts across matched settings. The full all-feature specifications and the individual advanced strategies are useful comparators, but the data and selection records do not establish one stable collection of features, estimators and hyperparameters across periods.

{chart(5,FIGURES[4],'Estimator families by cutoff and feature counts for all eight categories.')}

[Quarterly metrics](quarterly_rank_ic.csv) · [Annual estimator and feature selections](selection_stability.csv) · [Selection frequencies](selection_frequency.csv)

## 7. Linguistic Feature Interpretation

The explanatory analysis reuses the five earlier Rolling 5Y cutoff fits for each benchmark. Separate regressions condition corrected LM9 or FinBERT13 on the same 16 controls. The dependent variable is realized CAR in basis points. A coefficient is the change in fitted CAR for a one-standard-deviation increase in one training-processed predictor. Issuer-clustered standard errors use GVKEY, with a small-sample correction. The sign counts reflect overlapping training samples. Within-fit Benjamini–Hochberg adjustments encompass the estimated slopes in that fit. They do not adjust across benchmarks, windows and repeated fits.

{coef_sign}

The table below supplies reference associations from the financial-only regression and two language examples. These associations describe in-sample explanatory fits. They do not establish incremental OOS ranking or causal effects.

{coef_examples}

{chart(6,FIGURES[5],'Median language coefficients in basis points and issuer-clustered t-statistics for each historical fit.')}

[All coefficients, clustered standard errors and t-statistics](feature_significance.csv) · [Coefficient sign and significance counts](feature_sign_stability.csv)

## 8. Economic Significance

Each annual or quarterly group sorts normalized OOS predictions into five predefined equal-frequency bins. Ties stay intact and the group is marked unavailable if five distinct bins cannot be formed. Annual gates require 50 events and 20 issuers. Quarterly gates require 25 and 15. The Q5−Q1 spread is the difference between the realized mean CAR of the highest and lowest bins, in basis points. The figure and table weight the four complete years equally. The paired bootstrap re-forms quintiles in each resample and uses the same sampled events across models. Quarterly time-block intervals and inadequately supported draws are left unavailable.

{economic_table(spreads,paired)}

{chart(7,FIGURES[6],'Realized CAR by forecast quintile for A, B, C and D across complete years.')}

{chart(8,FIGURES[7],'Annual Q5−Q1 spread relative to Model A. Partial 2026 is displayed separately.')}

A higher Rank IC can arise from improvement in the middle of the ranking, without increasing separation between its tails. All 12 issuer intervals for B, C and D over A in the table include zero. The largest positive increment is C under Healthcare Benchmark Expanding at {lift} bp. Its issuer interval is {spread_issuer} bp and its time-block interval is {spread_time} bp. The observed event spreads and their uncertainty do not establish portfolio returns. The supplementary tables retain the other four model categories, all available quarters, and the partial annual sample. [Quintile means](quintile_car.csv) · [Annual and quarterly spreads](quintile_spreads.csv) · [Paired spread intervals](paired_quintile_intervals.csv)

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

{features}

### Reconciliation and local provenance

The final matrix comprises {validation['matrix_cells']} benchmark–window–model cells and {validation['forecasts']:,} forecasts, including {validation['reused_forecasts']:,} unchanged saved scores. Validation reproduced {validation['annual_ic_checks']} annual and {validation['quarterly_ic_checks']} quarterly ICs, {validation['quintile_spreads_reconciled']} available quintile spreads, and summary checks for {validation['coefficient_rows_reconciled']} saved explanatory coefficients. The {validation['d_annual_decisions']} annual D decisions were reconciled to historical validation, including the advanced component recipes and exact raw-score averaging. The SHA-256 values of {validation['protected_files_rechecked']} frozen files matched before and after execution.

[Run manifest](experiment_manifest.json) · [Reconciliation counts](quantitative_validation.json) · [Local event-level forecasts](oos_predictions.csv) · [Local ensemble forecasts](ensemble_components.csv) · [Local quintile assignments](quintile_membership_local.csv)

[Alignment runner](../../../scripts/healthcare_final_alignment.py) · [Diagnostics](../../../scripts/healthcare_final_diagnostics.py) · [Figures](../../../scripts/healthcare_final_figures.py) · [Report renderer](../../../scripts/healthcare_final_report.py)
'''
    with (OUT/'Healthcare_Linguistic_Alpha_Final_Report.md').open('x',encoding='utf-8') as handle:
        handle.write(report)


if __name__ == '__main__':
    main()
