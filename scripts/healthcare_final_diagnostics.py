"""Reconcile the final forecasts and compute matched event-level diagnostics."""

import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import healthcare_phase2c as protocol
import healthcare_phase2c_report as evaluation
from healthcare_final_alignment import CONFIGS, FACTOR, KEY, MODELS, NAMES, OUT, YEARS, cohort, write_json
from healthcare_phase2f_diagnostics import rank_groups, spread_value
from linguistic_alpha.models.healthcare_phase2c import TIE, deserialize


ECONOMIC = ('A', 'B', 'C', 'D')
FULL = YEARS[:-1]
READING = OUT / 'checkpoints'


def read(name):
    return evaluation.read(OUT, name)


def combine(name):
    return pd.concat([evaluation.read(READING / config, name) for config in CONFIGS], ignore_index=True)


def put(name, value):
    protocol.csv(OUT / f'{name}.csv', value)


def date(series):
    return pd.to_datetime(series, utc=True, format='mixed')


def verify_predictions(pred, specs, folds, refits, members, candidates):
    protocol.require(len(specs)==160 and len(folds)==60 and len(refits)==576 and len(candidates)==40,
                     'Incorrect annual or quarterly design size')
    protocol.require(date(folds.max_fit_maturity).lt(date(folds.inner_fit_cutoff)).all()
                     and date(folds.max_validation_maturity).lt(date(folds.selection_cutoff)).all()
                     and folds.validation_year.lt(folds.test_year).all(), 'Invalid inner maturity')
    protocol.require(date(pred.max_fit_maturity).lt(date(pred.refit_cutoff)).all()
                     and date(pred.signal).gt(date(pred.refit_cutoff)).all(), 'Invalid outer maturity')
    np.testing.assert_array_equal(pred.normalized_prediction, (pred.raw_prediction-.5)/pred.fit_events)
    reference = None
    validation = []
    for config, g in pred.groupby('configuration'):
        own = g.loc[g.model_label.eq('A')]
        sample = cohort(own, include_target=False)
        if reference is None:
            reference = sample
        pd.testing.assert_frame_equal(sample, reference, check_exact=True)
        for model in MODELS:
            pd.testing.assert_frame_equal(cohort(own), cohort(g.loc[g.model_label.eq(model)]), check_exact=True)
        protocol.require(g.test_quarter.nunique()==18 and g.transcriptid.nunique()==933 and len(g)==933*8,
                         'Evaluation matrix incomplete')
        _, _, source, frozen = CONFIGS[config]
        if frozen:
            old = evaluation.read(source,'oos_predictions')
            cols = [*KEY,'model_label','actual_car','raw_prediction','normalized_prediction','training_zero_rank_threshold']
            old = old.loc[old.configuration.eq(frozen) & old.model_label.isin(MODELS[:-1]),cols]
            new = g.loc[g.model_label.isin(MODELS[:-1]),cols]
            key = [*KEY,'model_label']
            pd.testing.assert_frame_equal(old.set_index(key).sort_index(),new.set_index(key).sort_index(),check_exact=True)
        d_candidates = candidates.loc[candidates.configuration.eq(config)]
        spec = specs.loc[specs.configuration.eq(config)].set_index(['test_year','model_label'])
        ens = members.loc[members.configuration.eq(config)].set_index(KEY).sort_index()
        assert ens.index.is_unique
        for model, col in [('B v2','b_v2_raw'), ('C v2','c_v2_raw')]:
            np.testing.assert_array_equal(g.loc[g.model_label.eq(model)].set_index(KEY).sort_index().raw_prediction,ens[col])
        np.testing.assert_array_equal(ens.ensemble_raw,(ens.b_v2_raw+ens.c_v2_raw)/2)
        np.testing.assert_allclose(ens.ensemble_normalized,(ens.b_v2_normalized+ens.c_v2_normalized)/2,atol=2e-16,rtol=0)
        selected = g.loc[g.model_label.eq('D') & g.strategy_id.eq('D-Ensemble')].set_index(KEY).sort_index()
        np.testing.assert_array_equal(selected.normalized_prediction,ens.loc[selected.index,'ensemble_normalized'])
        for year, comp in d_candidates.groupby('test_year'):
            e = comp.loc[comp.strategy.eq('D-Ensemble')].iloc[0]
            j = comp.loc[comp.strategy.eq('D-Joint')].iloc[0]
            picked = j if j.eligible and j.validation_rank_ic >= e.validation_rank_ic-TIE else e
            protocol.require(comp.selected.sum()==1 and picked.selected and spec.at[(year,'D'),'recipe']==picked.recipe,
                             'Combined candidate decision disagrees with historical CV')
            advanced = [deserialize(spec.at[(year, model),'recipe']) for model in ('B v2','C v2')]
            protocol.require(tuple(advanced)==deserialize(e.recipe).members,'Combined candidate has wrong components')
        fit = refits.loc[refits.configuration.eq(config)]
        merged = fit.merge(spec.reset_index()[['test_year','model_label','recipe','strategy_id','model_selection_record_id']],
                           on=['test_year','model_label'],suffixes=('','_annual'),validate='many_to_one')
        for field in ('recipe','strategy_id','model_selection_record_id'):
            protocol.require(merged[field].eq(merged[f'{field}_annual']).all(),'Recipe was not held fixed within year')
        validation.append(dict(configuration=config, benchmark=g.benchmark.iloc[0], window=g.window.iloc[0],
                               status='complete', quarters=18, matched_events=933, forecasts=len(g),
                               retained_forecasts=int(g.source.str.startswith('reused').sum()),
                               new_forecasts=int(g.source.eq('new fit').sum())))
    return pd.DataFrame(validation)


def wide(frame):
    keys = ['transcriptid','gvkey','call_date']
    table = frame.pivot(index=keys,columns='model_label',values='normalized_prediction')
    table['target'] = frame.loc[frame.model_label.eq('A')].set_index(keys).actual_car
    protocol.require(table.notna().all(axis=None) and set(table.columns)=={*MODELS,'target'},'Unmatched analysis panel')
    return table.reset_index()


def performance(pred):
    label = pred[['configuration','benchmark','window']].drop_duplicates()
    annual, quarterly = (evaluation.metrics(pred,field).merge(label,on=['configuration','window'])
                         for field in ('test_year','test_quarter'))
    for table,key in [(annual,'test_year'),(quarterly,'test_quarter')]:
        expected = [spearmanr(g.normalized_prediction,g.actual_car).statistic if g.normalized_prediction.nunique()>1
                    else np.nan for _,g in pred.groupby(['configuration',key,'model_label'],sort=False)]
        np.testing.assert_allclose(table.rank_ic,expected,rtol=0,atol=2e-15,equal_nan=True)
    full = annual.loc[annual.test_year.isin(FULL)]
    summary = full.groupby(['configuration','benchmark','window','model_label'],as_index=False).agg(
        mean_annual_ic=('rank_ic','mean'),mean_incremental_ic=('incremental_ic','mean'),
        median_incremental_ic=('incremental_ic','median'),negative_ic_years=('rank_ic',lambda x:x.lt(0).sum()),
        positive_incremental_years=('incremental_ic',lambda x:x.gt(0).sum()),
        negative_incremental_years=('incremental_ic',lambda x:x.lt(0).sum()),years=('rank_ic','count'))
    protocol.require(len(summary)==32 and summary.years.eq(4).all(),'Primary metric missing a complete year')
    intervals = []
    for config,g in pred.groupby('configuration'):
        panel = [(year,evaluation.materialize(wide(a),MODELS)) for year,a in g.groupby('test_year')]
        compare = [(m,'A') for m in MODELS[1:]]
        for year,data in panel:
            intervals.extend(evaluation.inference([(year,data)],MODELS,compare,config,str(year)))
        intervals.extend(evaluation.inference(panel[:4],MODELS,compare,config,'2022–2025 mean'))
    ci = pd.DataFrame(intervals).merge(label,on='configuration',validate='many_to_one')
    mean = ci.loc[ci.period.eq('2022–2025 mean')]
    points = summary.set_index(['configuration','model_label']).mean_incremental_ic
    np.testing.assert_allclose(mean.point,[points.at[(c,m)] for c,m in zip(mean.configuration,mean.left)],atol=2e-15,rtol=0)
    return annual,quarterly,summary,ci


def quintile_tables(pred):
    bins, spreads, local = [], [], []
    for (config,model), g in pred.groupby(['configuration','model_label']):
        for scope, key, limits in [('Annual','test_year',(50,20)),('Quarterly','test_quarter',(25,15))]:
            for period, sample in g.groupby(key):
                n, firms = len(sample), sample.gvkey.nunique()
                a = sample.normalized_prediction.to_numpy()
                group = rank_groups(a) if n>=limits[0] and firms>=limits[1] else None
                if group is not None:
                    np.testing.assert_array_equal(group,pd.qcut(a,5,labels=False))
                meta = dict(configuration=config,benchmark=g.benchmark.iloc[0],window=g.window.iloc[0],
                            model_label=model,scope=scope,period=str(period),partial=sample.test_year.iloc[0]==2026)
                row = dict(**meta,events=n,issuers=firms,status='available' if group is not None else 'insufficient data or distinct scores')
                if group is not None:
                    q = sample[['transcriptid','gvkey','actual_car']].assign(**meta,quintile=group+1,sort_score=a)
                    agg = q.groupby('quintile').agg(events=('actual_car','size'),issuers=('gvkey','nunique'),
                                                     mean_car=('actual_car','mean'),median_car=('actual_car','median'))
                    means = agg.mean_car.to_numpy()*1e4
                    row['q5_minus_q1_bp'] = (agg.mean_car.iloc[-1]-agg.mean_car.iloc[0])*1e4
                    row['monotonicity'] = 'increasing' if (np.diff(means)>0).all() else 'mixed or decreasing'
                    bins.append(agg.assign(**meta,mean_car_bp=means).reset_index())
                    local.append(q)
                spreads.append(row)
    return pd.concat(bins,ignore_index=True),pd.DataFrame(spreads),pd.concat(local,ignore_index=True)


def paired_spreads(pred, spreads):
    result = []
    for config,g in pred.groupby('configuration'):
        panel = wide(g)
        panel['quarter'] = pd.to_datetime(panel.call_date).dt.to_period('Q')
        years = {int(y):a for y,a in panel.groupby(panel.quarter.dt.year)}
        periods = [('Annual',str(y),[(y,frame)]) for y,frame in years.items()]
        periods += [('Quarterly',str(q),[(q.year,frame)]) for q,frame in panel.groupby('quarter')]
        periods.append(('Equal-year','2022–2025 mean',[(y,years[y]) for y in FULL]))
        check = spreads.loc[spreads.configuration.eq(config)].set_index(['scope','period','model_label']).q5_minus_q1_bp
        for scope,period,frames in periods:
            arrays = [a[[*ECONOMIC,'target']].to_numpy() for _,a in frames]
            prep = [evaluation.samples(row) for row in frames]
            firms = sorted(set().union(*(set(x[0]) for x in prep)))
            periods_to_check = [('Annual',str(y)) for y in FULL] if scope=='Equal-year' else [(scope,period)]
            original = np.mean([[check.at[(s,p,m)] for m in ECONOMIC] for s,p in periods_to_check],axis=0)
            points = original[1:]-original[0]
            for method in ('issuer_cluster','two_month_moving_block'):
                rng = np.random.default_rng(protocol.SEED)
                min_events,min_issuers = (25,15) if scope=='Quarterly' else (50,30)
                eligible = all(len(a)>=min_events and len(meta[0])>=min_issuers and
                               (method=='issuer_cluster' or (scope!='Quarterly' and meta[2]>=5))
                               for (_,a),meta in zip(frames,prep))
                distribution = []
                if eligible and np.isfinite(points).any():
                    for _ in range(999):
                        draw = rng.choice(firms,len(firms),replace=True) if method=='issuer_cluster' else ()
                        values = []
                        for a,(clusters,months,_) in zip(arrays,prep):
                            if method=='issuer_cluster':
                                pool = [clusters[firm] for firm in draw if firm in clusters]
                            else:
                                starts = rng.integers(0,len(months)-1,size=(len(months)+1)//2)
                                pool = [months[j] for j in np.column_stack((starts,starts+1)).ravel()]
                            rows = np.concatenate(pool) if pool else np.array([],dtype=int)
                            v = [spread_value(a[rows,i],a[rows,-1]) for i in range(len(ECONOMIC))] if len(rows)>=25 else [np.nan]*4
                            values.append(np.asarray(v[1:])-v[0])
                        distribution.append(np.mean(values,axis=0))
                for i,m in enumerate(ECONOMIC[1:]):
                    v = np.asarray(distribution)[:,i] if distribution else np.array([])
                    v = v[np.isfinite(v)]
                    valid = len(v)>=950 and np.isfinite(points[i])
                    lo,hi = np.quantile(v,[.025,.975]) if valid else [np.nan]*2
                    result.append(dict(configuration=config,benchmark=g.benchmark.iloc[0],window=g.window.iloc[0],
                                       scope=scope,period=period,model_label=m,baseline='A',method=method,point_bp=points[i],
                                       lower_bp=lo,upper_bp=hi,available=valid,issuers=len(firms),seed=protocol.SEED,
                                       requested_draws=999,valid_draws=len(v),minimum_occupied_blocks=min(p[2] for p in prep)))
    return pd.DataFrame(result)


def coefficients():
    names = {'sp500_sprtrn':NAMES['market'],'healthcare_pit_verified_constituents':NAMES['sector']}
    result = []
    for name in ('feature_significance','feature_sign_stability'):
        table = evaluation.read(FACTOR,name)
        table = table.loc[table.horizon.eq(20)].copy()
        table['benchmark'] = table.benchmark.map(names)
        protocol.require(table.benchmark.notna().all(),'Unknown coefficient benchmark')
        result.append(table)
    coeff,stable = result
    np.testing.assert_allclose(coeff.coefficient_bp/coeff.cluster_se_bp,coeff.t_statistic,atol=1e-13,rtol=0)
    for row in stable.itertuples():
        s = coeff.loc[coeff.benchmark.eq(row.benchmark) & coeff.specification.eq(row.specification) & coeff.feature.eq(row.feature)]
        assert (len(s),s.coefficient_bp.gt(0).sum(),s.coefficient_bp.lt(0).sum(),s.p_value.lt(.05).sum(),
                s.fdr_bh_within_fit.lt(.05).sum()) == (row.fits,row.sign_positive,row.sign_negative,row.nominal_p_under_05,row.fdr_under_05)
    return coeff,stable


def stability(spec):
    rows = []
    for row in spec.itertuples():
        recipe = json.loads(row.specification)
        pending = [recipe]
        fields, terms, leaves = set(), set(), []
        while pending:
            component = pending.pop()
            fields.update(component['raw'])
            terms.update(component['interactions'])
            if component['members']:
                pending.extend(component['members'])
            else:
                leaves.append(component['estimator'])
        rows.append(dict(configuration=row.configuration,benchmark=NAMES[CONFIGS[row.configuration][0]],window=row.window,
                         test_year=row.test_year,model_label=row.model_label,strategy=row.strategy_id,estimator=row.estimator,
                         leaf_estimators='|'.join(sorted(set(leaves))),linguistic_features='|'.join(sorted(fields)),
                         interactions='|'.join(sorted(terms)),feature_count=len(fields),interaction_count=len(terms)))
    frame = pd.DataFrame(rows)
    groups = []
    for (_,m),g in frame.groupby(['configuration','model_label']):
        tags = g[['configuration','model_label','benchmark','window']].iloc[0].to_dict()
        for column in ('estimator','leaf_estimators','linguistic_features','interactions','strategy'):
            counts = g[column].str.split('|').explode().value_counts()
            groups.extend(dict(**tags,kind=column,selection=name,annual_cutoffs=n) for name,n in counts.items() if name)
    return frame,pd.DataFrame(groups)


def verify_quintiles(bins,qsummary,local):
    keys = ['configuration','model_label','scope','period','quintile']
    aggregates = local.groupby(keys).actual_car.mean().sort_index()
    pd.testing.assert_series_equal(aggregates,bins.set_index(keys).mean_car.sort_index(),check_exact=True,check_names=False)
    spread = (aggregates.unstack()[5]-aggregates.unstack()[1])*1e4
    np.testing.assert_array_equal(spread,qsummary.set_index(keys[:-1]).q5_minus_q1_bp.reindex(spread.index))
    old = evaluation.read(FACTOR,'quintile_q5_q1_summary')
    old = old.loc[old.horizon.eq(20) & old.model_label.isin(MODELS[:-1]) & old.scope.isin(['annual','quarterly'])].copy()
    old['configuration'] = old.configuration.map({'A_primary':'market_rolling','H_verified_long':'sector_rolling'})
    old = old.loc[old.configuration.notna()].assign(scope=lambda x:x.scope.str.title())
    new = qsummary.set_index(keys[:-1]).q5_minus_q1_bp
    np.testing.assert_array_equal(old.q5_minus_q1_bp,new.reindex(old.set_index(keys[:-1]).index))
    return len(spread),len(old)


def main():
    pred, specs, folds, refits, members, candidates = (combine(name) for name in (
        'oos_predictions','annual_selection_history','inner_fold_boundaries','quarterly_fitted_specifications',
        'ensemble_components','combined_candidate_validation'))
    pred['call_date'] = date(pred.call_date).dt.tz_localize(None)
    status = verify_predictions(pred,specs,folds,refits,members,candidates)
    annual,quarterly,summary,ci = performance(pred)
    bins,spreads,local = quintile_tables(pred)
    quintile_count,reuse_checks = verify_quintiles(bins,spreads,local)
    spread_ci = paired_spreads(pred,spreads)
    coeff,sign = coefficients()
    selection,frequency = stability(specs)
    manifest = json.loads((OUT/'experiment_manifest.json').read_text(encoding='utf-8'))
    protected = manifest['protected_sha256']
    protocol.require(all(protocol.digest(protocol.ROOT/p)==digest for p,digest in protected.items()), 'Frozen research changed')
    for name,value in dict(oos_predictions=pred,annual_selection_history=specs,inner_fold_boundaries=folds,
                           quarterly_fitted_specifications=refits,ensemble_components=members,
                           combined_candidate_validation=candidates,execution_status=status,annual_rank_ic=annual,
                           quarterly_rank_ic=quarterly,mean_annual_rank_ic=summary,paired_rank_ic_intervals=ci,
                           quintile_car=bins,quintile_spreads=spreads,quintile_membership_local=local,
                           paired_quintile_intervals=spread_ci,feature_significance=coeff,feature_sign_stability=sign,
                           selection_stability=selection,selection_frequency=frequency).items():
        put(name,value)
    write_json(OUT/'quantitative_validation.json',dict(matrix_cells=len(summary),annual_ic_checks=len(annual),
               quarterly_ic_checks=len(quarterly),matched_events_per_configuration=933,forecasts=len(pred),
               reused_forecasts=int(status.retained_forecasts.sum()),new_forecasts=int(status.new_forecasts.sum()),
               d_annual_decisions=int(candidates.selected.sum()),eligible_d_joint=int(candidates.eligible.sum())-20,
               quintile_spreads_reconciled=quintile_count,frozen_quintile_checks=reuse_checks,
               coefficient_rows_reconciled=len(coeff),protected_files_rechecked=len(protected),
               available_spread_intervals=int(spread_ci.available.sum()),available_ic_intervals=int(ci.available.sum())))
    print(f'Final results reconciled and saved: {len(pred)} forecasts, {quintile_count} spreads.',flush=True)


if __name__ == '__main__':
    main()
