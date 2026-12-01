"""Lock, validate and run the retrospective Healthcare Phase 2C grid locally."""

import argparse
from hashlib import file_digest, sha256
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from healthcare_research import fresh_directory
from linguistic_alpha.features.healthcare_lm import EVENT_KEYS, apply_corrected_lm9, lm_features
from linguistic_alpha.models.healthcare_phase2c import (
    CONTROLS, CONTRASTS, FINANCIAL, GRID, MAIN, SEED, SETTINGS, XGB,
    Design, HistoricalSelection, deserialize, interaction_names, serial,
)


HERE = ROOT / 'outputs/healthcare_pit_gics'
OUT = HERE / 'phase2c_quarterly_models_v1'
INPUT = HERE / 'phase1_pit/selected_market_inputs_local.parquet'
LM9 = HERE / 'corrected_lm9/corrected_lm9_features.csv'
AUDIT = HERE / 'phase2b_feasibility'
FROZEN = ROOT / 'outputs/healthcare_unified_research/frozen_unified_spec.json'
CACHE = ROOT / 'data/derived/finbert/call_features.parquet'
CRSP = (ROOT / 'data/raw/crsp_dsi.parquet', ROOT / 'data/team_pit/sp500_pit/crsp_dsp500_v2.parquet')
GIT = ['git', '--no-optional-locks', '-c', f'safe.directory={ROOT.as_posix()}']
QUARTERS = pd.period_range('2022Q1', '2026Q2', freq='Q')
LM = lm_features('corrected_lm9')
FB = tuple(json.loads(FROZEN.read_text(encoding='utf-8'))['finbert_features'])
FIELDS = (*CONTROLS, *LM, *FB)
TZ = 'America/New_York'


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open('rb') as f:
        return file_digest(f, 'sha256').hexdigest()


def csv(path, data):
    pd.DataFrame(data).to_csv(path, index=False, mode='x')


def git(*args):
    return subprocess.check_output([*GIT, *args], cwd=ROOT, text=True).strip()


def timestamp(day, h=16, minutes=0):
    return (pd.Timestamp(day) + pd.Timedelta(hours=h, minutes=minutes)).tz_localize(TZ).tz_convert('UTC')


def load():
    frozen = json.loads(FROZEN.read_text(encoding='utf-8'))['existing_protocol']
    require(tuple(frozen['controls']) == CONTROLS and tuple(frozen['lm']) == lm_features('legacy_lm8'), 'Frozen feature schema drift')
    g = pd.read_parquet(INPUT)
    lm9 = pd.read_csv(LM9, dtype={c: 'string' for c in EVENT_KEYS}, float_precision='round_trip')
    require(len(lm9) == 3551 and lm9.pit_healthcare.sum() == 3492 and len(g) == 3402, 'Unexpected PIT universe')
    require(g.transcriptid.isin(lm9.loc[lm9.pit_healthcare, 'transcriptid'].str.replace(r'\.0+$','',regex=True)).all(), 'Non-PIT prepared events')
    g = apply_corrected_lm9(g, lm9)
    cache = pd.read_parquet(CACHE,columns=['transcriptid',*FB]).set_index('transcriptid')
    require(cache.index.is_unique, 'Duplicate FinBERT input identifiers')
    np.testing.assert_allclose(g[list(FB)], cache.loc[g.transcriptid.astype('int64'),list(FB)], atol=1e-12, rtol=0, equal_nan=True)
    np.testing.assert_allclose(g.fb_sent_gap,g.fb_sent_prepared-g.fb_sent_answers,atol=1e-12,rtol=0,equal_nan=True)
    g['quarter'] = g.call_date.dt.to_period('Q')
    calendars = [pd.DatetimeIndex(pd.read_parquet(p,columns=[k])[k]).astype('datetime64[ns]') for p,k in zip(CRSP,['date','caldt'])]
    require(all(c.is_unique and c.is_monotonic_increasing for c in calendars), 'Invalid CRSP calendar')
    cuts = {}
    for q in QUARTERS:
        cal = calendars[q.year >= 2025]
        cuts[q] = timestamp(cal[cal.searchsorted(q.start_time)])
    for modern, cal in enumerate(calendars):
        f = g.loc[g.year.ge(2025).eq(bool(modern))]
        positions = cal.get_indexer(f.day0)
        require((positions >= 0).all(), 'Day 0 absent from its CRSP vintage')
        for h in (1,2,5,20):
            name = {1:'day1_close_bound',2:'day2_open'}.get(h,f'mature_{h}')
            end = pd.Series([timestamp(cal[i+h],9,30) if h==2 else timestamp(cal[i+h]) for i in positions if i+h<len(cal)])
            actual = f.loc[positions+h<len(cal), name].reset_index(drop=True)
            require(end.eq(actual).all() and f.loc[positions+h>=len(cal),name].isna().all(), f'CRSP endpoints disagree for {name}')
    require((g.day1_close_bound + pd.Timedelta(microseconds=1)).eq(g.signal).all(), 'Frozen signal mismatch')
    for h in (5,20):
        require((g.timely & g[f'mature_{h}'].notna() & g[f'car_2_{h}'].notna()).eq(g[f'eligible_{h}']).all(), 'Inconsistent label eligibility')
    return g, cuts


def history(g, window, boundary, cutoff, horizon):
    depth = {'Rolling 5Y':5,'Rolling 10Y':10,'Expanding':None}[window]
    start = boundary - pd.DateOffset(years=depth) if depth else pd.Timestamp('2010-01-01')
    possible = g.loc[g.call_date.ge(start)&g.call_date.lt(boundary)&g[f'eligible_{horizon}']]
    actual = possible.loc[possible[f'mature_{horizon}'].lt(cutoff)]
    require(len(actual)>=100 and actual.gvkey.nunique()>=25, 'Insufficient mature history at refit')
    return actual, len(possible)-len(actual)


def annual_folds(train, year, h, selection):
    result=[]
    for y in range(year-3,year):
        val = train.loc[train.year.eq(y)]
        cutoff = val.day1_close_bound.min()
        possible = train.loc[train.year.lt(y)]
        fit = possible.loc[possible[f'mature_{h}'].lt(cutoff)]
        require(len(fit)>=100 and fit.gvkey.nunique()>=25 and len(val)>=50 and val.gvkey.nunique()>=20,
                f'Historical fold fails sample gate: {y}')
        require(fit.index.intersection(val.index).empty and val[f'mature_{h}'].lt(selection).all()
                and fit[f'mature_{h}'].lt(cutoff).all() and val[f'car_2_{h}'].nunique()>1, f'Invalid historical fold: {y}')
        result.append((fit,val,cutoff,len(possible)-len(fit)))
    return result


def model_family(label):
    prefix = label.split('.')[0]
    return 'D' if prefix in ('D1','D2','D3','D3 LM','D3 FinBERT') else prefix


def selection_id(window,h,year,label):
    return sha256(f'{window}|{h}|{year}|{label}'.encode()).hexdigest()[:20]


def select(g, cuts, window,h):
    values, records, scores, screens, choices, folds = {}, [], [], [], [], []
    for year in range(2022,2027):
        q = pd.Period(f'{year}Q1',freq='Q')
        cutoff = cuts[q]
        train,_ = history(g,window,q.start_time,cutoff,h)
        raw = annual_folds(train,year,h,cutoff)
        context = dict(window=window,horizon=h,test_year=year,selection_cutoff=cutoff)
        y = f'car_2_{h}'
        selector = HistoricalSelection([Design(a,b[list(FIELDS)],FIELDS,a[y]) for a,b,_,_ in raw],
                                       [b[y].to_numpy() for _,b,_,_ in raw], context)
        values[year] = selector.run(LM, FB)
        for i,(a,b,stamp,purged) in enumerate(raw,1):
            folds.append(dict(**context,fold=i,validation_year=int(b.year.iloc[0]),inner_fit_cutoff=stamp,
                              fit_events=len(a),fit_issuers=a.gvkey.nunique(),validation_events=len(b),
                              validation_issuers=b.gvkey.nunique(),purged=purged,max_fit_maturity=a[f'mature_{h}'].max(),
                              max_validation_maturity=b[f'mature_{h}'].max()))
        for label,r in values[year].items():
            records.append(dict(**context,model_label=label,model_family=model_family(label),strategy_id=r.strategy,
                                model_selection_record_id=selection_id(window,h,year,label),estimator=r.recipe.estimator,
                                hyperparameters=json.dumps((GRID|XGB).get(r.recipe.estimator,{})),
                                raw_features='|'.join(r.recipe.raw),interaction_features='|'.join(r.recipe.terms),
                                recipe=serial(r.recipe),historical_cv_rank_ic=r.score))
        scores.extend(selector.scores)
        screens.extend(selector.screens)
        choices.extend(selector.choices)
        print(f'{window} +{h} selection {year}: {len(values[year])} predictions scheduled',flush=True)
    return values, records, scores, screens, choices, folds


def evaluate_configuration(g,cuts,setting,selected):
    name,window,h,schedule = setting
    audit = pd.read_csv(AUDIT/'training_window_feasibility.csv')
    expected_window = window if window!='Expanding' else 'Expanding from 2010'
    observed = pd.read_csv(AUDIT/'outer_test_coverage.csv').set_index('period')
    y = f'car_2_{h}'
    predictions, manifest, fits, components = [], [], [], []
    annual_cache = {}
    for q in QUARTERS:
        year = q.year
        annual = pd.Period(f'{year}Q1',freq='Q')
        fit_period = annual if schedule=='Annual' else q
        stamp = cuts[fit_period]
        train,purged = history(g,window,fit_period.start_time,stamp,h)
        test = g.loc[g.quarter.eq(q)&g[f'eligible_{h}']&g.signal.gt(cuts[q])].sort_values(['call_date','transcriptid'])
        expected = audit.loc[audit.outer_quarter.eq(str(q)) & audit.window.eq(expected_window) & audit.horizon.eq(h)
                             & audit.refit_schedule.eq('A' if schedule=='Annual' else 'B/C')].iloc[0]
        require((len(train),train.gvkey.nunique(),len(test),test.gvkey.nunique(),purged)==
                (expected.train_events,expected.train_issuers,expected.test_events,expected.test_issuers,expected.purged_at_or_after_refit),f'Phase 2B fit cohort mismatch: {setting} {q}')
        require(len(test)==observed.at[str(q),f'h{h}_eligible_after_quarter_cutoff'] and train.index.intersection(test.index).empty
                and test.signal.gt(stamp).all() and test.signal.lt(test.day2_open).all(),f'Invalid outer timing: {q}')
        values = selected[year]
        if schedule == 'Annual':
            if year not in annual_cache:
                full = g.loc[g.year.eq(year)&g[f'eligible_{h}']&g.quarter.isin(QUARTERS)]
                full = full.loc[full.signal.gt(full.quarter.map(cuts))]
                annual_cache[year] = (Design(train,full[list(FIELDS)],FIELDS,train[y]),full.index)
            design, projected_index = annual_cache[year]
            positions = projected_index.get_indexer(test.index)
            require((positions>=0).all(),'Annual projection misses matched quarterly event')
        else:
            design = Design(train,test[list(FIELDS)],FIELDS,train[y])
            positions = slice(None)
        meta = dict(configuration=name,window=window,horizon=h,refit_schedule=schedule,selection_schedule='Annual',
                    sector='Strict historical PIT Healthcare',benchmark='S&P 500 SPRTRN',test_year=year,test_quarter=str(q),
                    refit_cutoff=stamp,selection_cutoff=cuts[annual],fit_events=len(train),fit_issuers=train.gvkey.nunique(),
                    max_fit_maturity=train[f'mature_{h}'].max())
        population = test[['keydevid','transcriptid','permno','gvkey','call_date','day0','signal',f'mature_{h}',y]].rename(
            columns={y:'actual_car',f'mature_{h}':'label_maturity'}).assign(**meta)
        manifest.append(population)
        for label,r in values.items():
            pred = design.predict(r.recipe)[positions]
            output = dict(model_selection_record_id=selection_id(window,h,year,label),model_label=label,
                          strategy_id=r.strategy,model_family=model_family(label))
            predictions.append(population.assign(**output,raw_prediction=pred,normalized_prediction=(pred-.5)/len(train),
                                                 predicted_positive=pred>design.zero_cutoff,
                                                 historical_majority_positive=design.majority_positive,
                                                 training_zero_rank_threshold=design.zero_cutoff))
            fits.append(dict(**meta,**output,recipe=serial(r.recipe),purged=purged,test_events=len(test)))
        left,right = [design.predict(r)[positions] for r in values['D3'].recipe.members]
        combined = design.predict(values['D3'].recipe)[positions]
        np.testing.assert_array_equal((left+right)/2, combined)
        components.append(population.assign(model_selection_record_id=selection_id(window,h,year,'D3'),
                                            lm_selection_record_id=selection_id(window,h,year,'B'),
                                            finbert_selection_record_id=selection_id(window,h,year,'C'),
                                            lm_raw=left,finbert_raw=right,lm_normalized=(left-.5)/len(train),
                                            finbert_normalized=(right-.5)/len(train),
                                            ensemble_normalized=(combined-.5)/len(train)))
        print(f'{name} {q}: {len(test)} held-out events, {len(values)} models/strategies',flush=True)
    return {k:pd.concat(v,ignore_index=True) for k,v in {'oos_predictions':predictions,'evaluation_cohort_manifest':manifest,
             'ensemble_component_predictions':components}.items()} | {'quarterly_fitted_specifications':pd.DataFrame(fits)}


def validate_population(pred,cohort,ensemble):
    keys = ['configuration','test_quarter','transcriptid']
    require(not pred.duplicated([*keys,'model_label']).any() and not cohort.duplicated(keys).any(), 'Duplicate OOS records')
    reference = cohort.set_index(keys).actual_car
    for label in MAIN:
        value = pred.loc[pred.model_label.eq(label)].set_index(keys).actual_car
        pd.testing.assert_series_equal(value.sort_index(),reference.sort_index(),check_exact=True)
    ens = ensemble.set_index(keys).sort_index()
    saved = pred.loc[pred.model_label.eq('D3')].set_index(keys).sort_index()
    np.testing.assert_allclose(ens.ensemble_normalized,(ens.lm_normalized+ens.finbert_normalized)/2,atol=1e-15,rtol=0)
    np.testing.assert_array_equal(ens.ensemble_normalized,saved.normalized_prediction)
    require(pd.to_datetime(pred.max_fit_maturity,utc=True,format='mixed').lt(pd.to_datetime(pred.refit_cutoff,utc=True,format='mixed')).all(),'Immature fit labels')
    q=pred.loc[pred.model_label.isin(MAIN)].groupby(['configuration','test_quarter']).agg(predictions=('actual_car','size'),events=('transcriptid','nunique'),matched_series=('model_label','nunique')).reset_index()
    return q.assign(ensemble_verified=True,strict_maturity=True,unique_per_model=True)


def prepare(out):
    require(git('branch','--show-current')=='research/healthcare-pit-gics','Unexpected working branch')
    g,cuts=load()
    check_paths=[INPUT,LM9,FROZEN,CACHE,*CRSP,*AUDIT.glob('*.csv'),AUDIT/'recommended_phase2c_spec.json',
                 HERE/'phase2a_expanding_sp500_v1/prediction_comparison.csv',
                 ROOT/'outputs/healthcare_window_horizon_comparison/matched_predictions_local.csv',
                 ROOT/'outputs/healthcare_unified_research/five_model_predictions_local.parquet',
                 ROOT/'data/derived/finbert/feature_manifest.json',ROOT/'experiments/legacy_pipeline/sector_model_b.py',
                 ROOT/'scripts/healthcare_phase2c.py', ROOT/'src/linguistic_alpha/models/healthcare_phase2c.py',
                 ROOT/'tests/test_healthcare_phase2c.py']
    phase2a=pd.read_csv(HERE/'phase2a_expanding_sp500_v1/prediction_comparison.csv',usecols=['window','year','horizon','transcriptid','actual_car'],dtype={'transcriptid':'string'},float_precision='round_trip')
    for (y,h),p in phase2a.loc[phase2a.window.eq('Expanding')].groupby(['year','horizon']):
        ref=g.loc[g.year.eq(y)&g[f'eligible_{h}']].set_index('transcriptid')[f'car_2_{h}']
        require(set(p.transcriptid)==set(ref.index),'Phase 2A identity mismatch')
        np.testing.assert_allclose(p.actual_car,ref.loc[p.transcriptid],atol=1e-13,rtol=0)
    import xgboost

    manifest=dict(protocol='phase2c-v1',git_head=git('rev-parse','HEAD'),branch=git('branch','--show-current'),
                  planned_configurations=SETTINGS,sector='Strict historical PIT Healthcare',benchmark='S&P 500 SPRTRN',
                  primary={'window':'Rolling 5Y','horizon':[2,20],'annual_selection':True,'quarterly_refit':True,
                           'outer_quarters':[str(q) for q in QUARTERS],'primary_contrast':'C-A','complementarity':['D1-C','D1-B'],
                           'interactions':['B v2-B','C v2-C'],'full_years':[2022,2023,2024,2025],'partial_year':2026},
                  models=MAIN,contrasts=CONTRASTS,outer_cutoffs={str(q):v.isoformat() for q,v in cuts.items()},
                  feature_version='corrected_lm9',controls=CONTROLS,lm=LM,finbert=FB,finbert_gap='prepared minus answers',
                  grid_provenance='Historical Healthcare get_algos six named candidates. Preserve the separate four-candidate frozen annual research.',
                  cv_grid=GRID,advanced_grid=XGB,interaction_candidates=interaction_names((*LM,*FB)),interaction_controls=FINANCIAL,
                  interaction_screen='Fold-train LASSO alpha .008 on normalized rank residual from Ridge 1 controls. Max 16 per block/26 joint per fold. A named term must pass all three. Forward at most four with both parent main effects.',
                  screening='Fold-train absolute partial correlation, top seven nonzero in each fold; intersection then named forward up to four.',
                  standard='Forward and top-four distinct single-feature predictions exceeding A by .001; PCA 2/4/6 exploratory candidate for B. All preserve 16 controls.',
                  advanced='Interactions, Ridge 1 residualization of raw language on controls and forward cap 4, named screen, XGB forward cap 2, meta ensemble of >=2 distinct advanced recipes clearing selected standard by .001.',
                  combination='D1 named raw forward cap 8; D2 joint LASSO screened interactions cap 4 with strong hierarchy; D3 equal mean of selected B/C rank scores normalized by shared training count.',
                  preprocessing='Five frozen log1p transforms; training 1/99 winsorization, training median and StandardScaler; all-missing training columns zero. PCA and residualization fitted by fold/refit. No model-specific row deletion.',
                  cv='Three prior annual validation folds equally weighted; fit mature strictly before earliest validation Day +1 close, validation labels mature before annual selection. Require fit 100/25 and validation 50/20; degenerate realized targets fail; constant prediction scores zero.',
                  selection='Improvement strictly >0.001; ties 1e-12 prefer declared feature/strategy and estimator order. Standard and D forward may fall back to exact A. v2 may fall back to its standard. RidgeCV alphas are fixed candidates in chronology, never GCV.',
                  held_out='Annual ranks on unique events using (raw-.5)/n_train. Direction proxy compares raw with historical empirical zero-CAR rank and compares against training majority. No return-scale calibration, R2 or MAE.',
                  inference=dict(draws=999,seed=SEED,confidence=.95,cluster='GVKEY',block_months=2,min_events=50,min_issuers=30,min_blocks=5),
                  environment={**{n:metadata.version(n) for n in ('numpy','pandas','scipy','scikit-learn','pyarrow')},'xgboost':xgboost.__version__,'python':platform.python_version()},
                  input_sha256={str(p.relative_to(ROOT)):digest(p) for p in check_paths})
    fresh_directory(out)
    (out/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False)+'\n',encoding='utf8')
    (out/'source_revision_and_environment.md').write_text(
        f'# Source and environment\n\nBase commit `{manifest["git_head"]}`. Local source hashes and package versions are locked in `experiment_manifest.json`. XGBoost {xgboost.__version__} loaded from `{xgboost.__file__}`. No FinBERT inference.\n\n'
        'The frozen annual Healthcare grid has four candidates (`run_comparison.py:34`); the historical Healthcare `get_algos()` at `experiments/legacy_pipeline/sector_model_b.py:125` has six named candidates. Phase 2C explicitly uses the six-family historical grid and replaces internal RidgeCV GCV with chronological alpha selection. No original training or selection code executes.\n\n'
        '## Working tree before fitting\n\n```text\n'+git('status','--short','--branch')+'\n```\n',encoding='utf8')
    print(f'Locked Phase 2C manifest with {len(g)} prepared PIT events at {out}',flush=True)


def run(out):
    manifest=json.loads((out/'experiment_manifest.json').read_text(encoding='utf8'))
    require(all(digest(ROOT/p)==h for p,h in manifest['input_sha256'].items()),'Locked source or data digest changed')
    require(not (out/'execution_status.csv').exists(),'Use a fresh versioned output directory for a new run')
    g,cuts=load()
    records, completed, all_output, all_selection = [], {}, {}, {}
    for setting in SETTINGS:
        config,window,h,schedule=setting
        try:
            if config!='A_primary' and 'A_primary' not in all_output:
                raise ValueError('Primary configuration did not validate')
            key=(window,h)
            if key not in completed:
                completed[key],*raw=select(g,cuts,window,h)
                all_selection[key]=raw
            files=evaluate_configuration(g,cuts,setting,completed[key])
            files['prediction_reconciliation']=validate_population(files['oos_predictions'],files['evaluation_cohort_manifest'],files['ensemble_component_predictions'])
            local=out/'checkpoints'/config
            local.mkdir(parents=True,exist_ok=False)
            for k,v in files.items():
                csv(local/f'{k}.csv',v)
            all_output[config]=files
            records.append(dict(configuration=config,window=window,horizon=h,refit_schedule=schedule,status='completed',quarters=18,
                                events=len(files['evaluation_cohort_manifest']),prediction_rows=len(files['oos_predictions']),error=''))
        except Exception as e:
            records.append(dict(configuration=config,window=window,horizon=h,refit_schedule=schedule,status='failed',quarters=0,error=str(e)))
            print(f'{config}: {type(e).__name__}: {e}',flush=True)
    csv(out/'execution_status.csv',records)
    for k in next(iter(all_output.values()),{}):
        csv(out/f'{k}.csv',pd.concat([v[k] for v in all_output.values()],ignore_index=True))
    for j,k in enumerate(('annual_selection_history','cv_fold_candidate_scores','interaction_selection_history','cv_winner_runnerup_gaps','inner_fold_boundaries')):
        if all_selection:
            csv(out/f'{k}.csv',[row for v in all_selection.values() for row in v[j]])
    require(all(digest(ROOT/p)==h for p,h in manifest['input_sha256'].items()),'Protected input changed during run')
    require(len(all_output)==len(SETTINGS),'Some configurations failed; see execution_status.csv')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['prepare','run'])
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    {'prepare':prepare,'run':run}[args.command](args.out.resolve())


if __name__=='__main__':
    main()
