"""Reuse Phase 2C's historical selection and refit engine for the verified sector target."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import healthcare_phase2c as phase2c
from healthcare_phase2f_benchmark import INDEX, OUT as BENCHMARK
from healthcare_phase2c_report import read
from healthcare_research import fresh_directory


OUT = phase2c.HERE/'phase2f_option2_models_v1'
FROZEN_RUN = phase2c.HERE/'phase2c_quarterly_models_v2'
SETTINGS = [('H_verified_long','Rolling 5Y',20,'Quarterly'),('H_verified_short','Rolling 5Y',5,'Quarterly')]
FROZEN_OPTION1 = {20:'A_primary',5:'D_short'}


def inputs():
    validation=json.loads((BENCHMARK/'validation.json').read_text(encoding='utf8'))
    phase2c.require(validation['status']=='passed_coverage_limited_proxy' and validation['excluded_unresolved']==7214,
                    'Verified benchmark failed Stage 1 numerical or identity checks')
    g,cuts=phase2c.load()
    hourly=read(BENCHMARK,'matched_car_labels')
    copy=g.copy()
    for h in (5,20):
        s=hourly.loc[hourly.horizon.eq(h)].set_index('transcriptid',verify_integrity=True).loc[g.transcriptid]
        s=s.set_axis(g.index)
        np.testing.assert_array_equal(g[f'car_2_{h}'],s.car_sp500)
        np.testing.assert_array_equal(g[f'eligible_{h}'],s.eligible)
        for field in ('keydevid','permno','gvkey'):
            phase2c.require(g[field].astype('string').eq(s[field]).all(),f'Label identity mismatch: {field}')
        for field in ('day0','call_date','signal'):
            observed=pd.to_datetime(s[field],utc=field=='signal',format='mixed')
            phase2c.require(g[field].eq(observed).all(),f'Timing mismatch: {field}')
        mature=pd.to_datetime(s.label_maturity,utc=True,format='mixed')
        phase2c.require((g[f'mature_{h}'].eq(mature)|(g[f'mature_{h}'].isna()&mature.isna())).all(),'Maturity mismatch')
        phase2c.require(g[f'car_2_{h}'].isna().eq(s.car_verified.isna()).all(),'Sector target missing on frozen support')
        copy[f'car_2_{h}']=s.car_verified
        phase2c.require(float(np.max(np.abs(s.market_replay_error.dropna())))<1e-10,'Unverified stock-support bridge')
    other=g.columns.difference(['car_2_5','car_2_20'])
    pd.testing.assert_frame_equal(g[other],copy[other],check_exact=True)
    return g,copy,cuts


def main():
    phase2c.require(phase2c.git('branch','--show-current')=='research/healthcare-pit-gics' and not OUT.exists(),
                    'Wrong branch or occupied Phase 2F model destination')
    _,g,cuts=inputs()
    old=read(FROZEN_RUN,'evaluation_cohort_manifest')
    frozen=json.loads((FROZEN_RUN/'experiment_manifest.json').read_text(encoding='utf8'))
    protect=[phase2c.INPUT,phase2c.LM9,phase2c.CACHE,phase2c.FROZEN,*phase2c.CRSP,
             *(x for x in phase2c.HERE.rglob('*') if x.is_file() and OUT not in x.parents and 'phase2f_factor_diagnostics_v1' not in x.parts),
             Path(__file__).resolve(),Path(phase2c.__file__).resolve(),phase2c.ROOT/'src/linguistic_alpha/models/healthcare_phase2c.py']
    sources={p.relative_to(phase2c.ROOT).as_posix():phase2c.digest(p) for p in dict.fromkeys(protect)}
    manifest=dict(status='locked_before_sector_fits',git_head=phase2c.git('rev-parse','HEAD'),benchmark=INDEX,
                  frozen_option1_reference='phase2c_quarterly_models_v2',settings=SETTINGS,model_families=['A','B','B*','B v2','C','C*','C v2','D'],
                  d_substrategies=['D1','D2','D3'],primary_horizon=20,secondary_horizon=5,
                  options='Both benchmarks use matched original Phase 2C Rolling 5Y quarterly cohorts. Only the target changes.',
                  controls_include_frozen_market_early_car=True,complete_years=[2022,2023,2024,2025],partial_year=2026,
                  stage2_diagnostics={'explanatory_target':'raw CAR in bp; OLS on training-standardized predictors; GVKEY clustered',
                      'prediction_groups':'fixed equal-frequency quintiles, ties kept intact, annual n>=50/20 issuers and quarterly n>=25/15, pooled within-year percentiles',
                      'primary_contrast':'C minus A', 'confidence':.95,'resamples':999,'seed':18431},
                  engine_manifest=f'{FROZEN_RUN.relative_to(phase2c.ROOT).as_posix()}/experiment_manifest.json',
                  candidate_state={key:frozen[key] for key in ['feature_version','controls','lm','finbert','cv_grid','advanced_grid',
                                                              'interaction_candidates','cv','selection','inference']},
                  source_sha256=sources)
    fresh_directory(OUT)
    (OUT/'experiment_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    files, diagnostics, status = {}, {}, []
    for setting in SETTINGS:
        name,window,h,schedule=setting
        try:
            chosen,*logs=phase2c.select(g,cuts,window,h)
            run=phase2c.evaluate_configuration(g,cuts,setting,chosen)
            checks=phase2c.validate_population(run['oos_predictions'],run['evaluation_cohort_manifest'],run['ensemble_component_predictions'])
            ids=['transcriptid','keydevid','permno','gvkey','call_date','day0','signal','label_maturity','test_year','test_quarter']
            a=old.loc[old.configuration.eq(FROZEN_OPTION1[h]),ids].sort_values('transcriptid').reset_index(drop=True)
            b=run['evaluation_cohort_manifest'][ids].sort_values('transcriptid').reset_index(drop=True)
            for field in ('call_date','day0','signal','label_maturity'):
                a[field]=pd.to_datetime(a[field],format='mixed',utc=field in ('signal','label_maturity'))
            pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=True)
            run['prediction_reconciliation']=checks
            # Namespace recipe identifiers because Option 1 used the same schedule and model labels.
            for table in run.values():
                table['benchmark']=INDEX
                for column in [c for c in table if c.endswith('selection_record_id')]:
                    table[column]='healthcare:'+table[column]
            for k,v in zip(('annual_selection_history','cv_fold_candidate_scores','interaction_selection_history',
                           'cv_winner_runnerup_gaps','inner_fold_boundaries'),logs):
                log=pd.DataFrame(v).assign(benchmark=INDEX,configuration=name)
                if 'model_selection_record_id' in log:
                    log['model_selection_record_id']='healthcare:'+log.model_selection_record_id
                diagnostics.setdefault(k,[]).append(log)
            interval=OUT/'checkpoints'/name
            interval.mkdir(parents=True,exist_ok=False)
            for k,v in run.items():
                phase2c.csv(interval/f'{k}.csv',v)
                files.setdefault(k,[]).append(v)
            status.append(dict(configuration=name,benchmark=INDEX,horizon=h,status='completed',quarters=len(checks),
                               test_events=len(b),prediction_rows=len(run['oos_predictions']),error=''))
        except Exception as ex:
            status.append(dict(configuration=name,benchmark=INDEX,horizon=h,status='failed',error=f'{type(ex).__name__}: {ex}'))
            print(str(ex),file=sys.stderr,flush=True)
    for k,items in (files|diagnostics).items():
        phase2c.csv(OUT/f'{k}.csv',pd.concat(items,ignore_index=True))
    phase2c.require(all(phase2c.digest(phase2c.ROOT/p)==value for p,value in sources.items()),'Protected artifacts changed')
    phase2c.csv(OUT/'execution_status.csv',status)
    phase2c.require(len(status)==2 and all(r['status']=='completed' for r in status),'Review incomplete Option 2 run')


if __name__=='__main__':
    main()
