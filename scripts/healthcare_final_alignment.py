"""Complete the versioned long-horizon matrix using frozen Healthcare inputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd

import healthcare_phase2c as protocol
from healthcare_phase2c_report import read
from healthcare_phase2f_models import BENCHMARK, FROZEN_RUN, OUT as SECTOR_RUN, inputs
from linguistic_alpha.models.healthcare_phase2c import (
    GRID, TIE, XGB, Design, Evaluated, HistoricalSelection, deserialize, interaction_names, serial,
)


OUT = protocol.HERE / 'final_alignment_v1'
FACTOR = protocol.HERE / 'phase2f_factor_diagnostics_v1'
NAMES = {'market': 'S&P 500 Benchmark', 'sector': 'Healthcare Benchmark'}
CONFIGS = {
    'market_rolling': ('market', 'Rolling 5Y', FROZEN_RUN, 'A_primary'),
    'market_expanding': ('market', 'Expanding', FROZEN_RUN, 'B_expanding'),
    'sector_rolling': ('sector', 'Rolling 5Y', SECTOR_RUN, 'H_verified_long'),
    'sector_expanding': ('sector', 'Expanding', SECTOR_RUN, None),
}
MODELS = ('A', 'B', 'B*', 'B v2', 'C', 'C*', 'C v2', 'D')
YEARS = (2022, 2023, 2024, 2025, 2026)
KEY = ['test_quarter', 'transcriptid']
IDENTITY = ['keydevid', 'permno', 'gvkey', 'call_date', 'day0', 'signal', 'label_maturity', 'actual_car']


def write_json(path, payload):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(payload, handle, indent=2, default=str)


def protect_files():
    roots = [FROZEN_RUN, SECTOR_RUN, FACTOR, BENCHMARK, protocol.AUDIT,
             protocol.HERE / 'healthcare_benchmark_audit_v1']
    previous = json.loads((SECTOR_RUN / 'experiment_manifest.json').read_text(encoding='utf-8'))
    paths = {p for root in roots for p in root.rglob('*') if p.is_file()}
    paths.update(protocol.ROOT / p for p in previous['source_sha256'])
    paths.update(Path(__file__).resolve().with_name(name) for name in (
        'healthcare_phase2c.py', 'healthcare_phase2c_report.py',
        'healthcare_phase2f_diagnostics.py', 'healthcare_phase2f_models.py',
    ))
    return {p.relative_to(protocol.ROOT).as_posix(): protocol.digest(p) for p in sorted(paths)}


def id_for(config, year, model):
    return sha256(f'final_alignment_v1|{config}|{year}|{model}'.encode()).hexdigest()[:20]


def fit_spec(recipe):
    return dict(estimator=recipe.estimator, parameters=(GRID | XGB).get(recipe.estimator, {}),
                raw=list(recipe.raw), interactions=list(recipe.terms), transform=recipe.transform,
                dimension=recipe.dimension, members=[fit_spec(member) for member in recipe.members])


def choose_d(selector, annual, lm, fb):
    names = selector.screened('D-Joint', interaction_names((*lm, *fb)), 'interaction', 26)
    joint = selector.forward('D-Joint', names, annual['A'], 4, interaction=True)
    ensemble = selector.ensemble('D-Ensemble', [annual['B v2'], annual['C v2']])
    # The joint challenger must actually have selected an interaction.
    eligible = ([joint] if joint.recipe.terms else []) + [ensemble]
    selected = selector.choose(eligible, 'D')
    return selected, joint, ensemble


def annual_recipes(g, cuts, config, window, frozen):
    annual, records, candidates, scores, screens, choices, boundaries = {}, [], [], [], [], [], []
    for year in YEARS:
        q = pd.Period(f'{year}Q1', freq='Q')
        cutoff = cuts[q]
        train, _ = protocol.history(g, window, q.start_time, cutoff, 20)
        raw = protocol.annual_folds(train, year, 20, cutoff)
        context = dict(configuration=config, window=window, horizon=20, test_year=year, selection_cutoff=cutoff)
        selector = HistoricalSelection(
            [Design(a, b[list(protocol.FIELDS)], protocol.FIELDS, a.car_2_20) for a, b, _, _ in raw],
            [b.car_2_20.to_numpy() for _, b, _, _ in raw], context,
        )
        if frozen is None:
            base = selector.grid('A.controls')
            lm = selector.family('B', protocol.LM, base, pca=True)
            fb = selector.family('C', protocol.FB, base)
            current = {m: ({'A': base} | lm | fb)[m] for m in MODELS[:-1]}
        else:
            current = {}
            for row in frozen.loc[frozen.test_year.eq(year)].itertuples():
                recipe = deserialize(row.recipe)
                observed = np.asarray(selector.fold_scores(recipe))
                np.testing.assert_allclose(np.nan_to_num(observed, nan=0).mean(),
                                           row.historical_cv_rank_ic, atol=1e-12, rtol=0)
                current[row.model_label] = Evaluated(recipe, row.historical_cv_rank_ic, row.strategy_id)
            protocol.require(set(current) == set(MODELS[:-1]), 'Incomplete frozen recipes')
        selected, joint, ensemble = choose_d(selector, current, protocol.LM, protocol.FB)
        for candidate in (joint, ensemble):
            is_eligible = candidate.strategy == 'D-Ensemble' or bool(candidate.recipe.terms)
            fold = np.nan_to_num(selector.fold_scores(candidate.recipe), nan=0) if is_eligible else [np.nan]*3
            candidates.append(dict(**context, strategy=candidate.strategy, eligible=is_eligible,
                                   selected=candidate is selected, validation_rank_ic=np.mean(fold),
                                   fold_1=fold[0], fold_2=fold[1], fold_3=fold[2],
                                   recipe=serial(candidate.recipe), specification=json.dumps(fit_spec(candidate.recipe)),
                                   eligibility_note='' if is_eligible else 'No interaction cleared historical gain threshold'))
        for i, (fit, val, limit, purged) in enumerate(raw, 1):
            boundaries.append(dict(**context, fold=i, validation_year=int(val.year.iloc[0]),
                                   fit_events=len(fit), validation_events=len(val), purged=purged,
                                   inner_fit_cutoff=limit, max_fit_maturity=fit.mature_20.max(),
                                   max_validation_maturity=val.mature_20.max()))
        current['D'] = selected
        for model, picked in current.items():
            records.append(dict(**context, model_label=model, strategy_id=picked.strategy,
                                model_selection_record_id=id_for(config, year, model),
                                historical_cv_rank_ic=picked.score, estimator=picked.recipe.estimator,
                                reused=frozen is not None and model != 'D', recipe=serial(picked.recipe),
                                specification=json.dumps(fit_spec(picked.recipe))))
        annual[year] = (current, ensemble.recipe)
        scores.extend(selector.scores)
        screens.extend(selector.screens)
        choices.extend(selector.choices)
        selector.fold_scores.cache_clear()
        print(f'{config} {year}: annual selection complete ({selected.strategy})', flush=True)
    return annual, dict(annual_selection_history=records, combined_candidate_validation=candidates,
                        cv_fold_candidate_scores=scores, interaction_screening=screens,
                        historical_selection_decisions=choices, inner_fold_boundaries=boundaries)


def predict(g, cuts, config, window, reference, annual, frozen):
    audit = pd.read_csv(protocol.AUDIT / 'training_window_feasibility.csv')
    audit_window = 'Expanding from 2010' if window == 'Expanding' else window
    rows, components, manifests = [], [], []
    for q in protocol.QUARTERS:
        cutoff = cuts[q]
        train, purged = protocol.history(g, window, q.start_time, cutoff, 20)
        test = g.loc[g.quarter.eq(q) & g.eligible_20 & g.signal.gt(cutoff)].sort_values(['call_date', 'transcriptid'])
        expected = audit.loc[audit.outer_quarter.eq(str(q)) & audit.window.eq(audit_window)
                             & audit.horizon.eq(20) & audit.refit_schedule.eq('B/C')].iloc[0]
        protocol.require((len(train), train.gvkey.nunique(), len(test), test.gvkey.nunique(), purged) ==
                         (expected.train_events, expected.train_issuers, expected.test_events,
                          expected.test_issuers, expected.purged_at_or_after_refit), 'Historical cohort drift')
        protocol.require(train.index.intersection(test.index).empty and test.signal.lt(test.day2_open).all(),
                         'Outer-test isolation or event-time failure')
        values, ensemble = annual[q.year]
        design = Design(train, test[list(protocol.FIELDS)], protocol.FIELDS, train.car_2_20)
        meta = dict(configuration=config, benchmark=NAMES[CONFIGS[config][0]], window=window, horizon=20,
                    refit_schedule='Quarterly', selection_schedule='Annual', test_year=q.year, test_quarter=str(q),
                    refit_cutoff=cutoff, selection_cutoff=cuts[pd.Period(f'{q.year}Q1', freq='Q')],
                    fit_events=len(train), fit_issuers=train.gvkey.nunique(), max_fit_maturity=train.mature_20.max())
        population = test[['transcriptid', 'keydevid', 'permno', 'gvkey', 'call_date', 'day0', 'signal',
                           'mature_20', 'car_2_20']].rename(columns={'car_2_20':'actual_car', 'mature_20':'label_maturity'})
        population = population.assign(**meta)
        expected_rows = reference.loc[reference.test_quarter.eq(str(q))]
        pd.testing.assert_frame_equal(cohort(population), cohort(expected_rows), check_exact=True)
        protocol.require(ensemble.members == tuple(values[m].recipe for m in ('B v2', 'C v2')),
                         'Combined ensemble does not use advanced models')
        if frozen is None:
            left, right = (design.predict(m) for m in ensemble.members)
            combined = design.predict(ensemble)
            np.testing.assert_array_equal(combined, (left+right)/2)
        else:
            assembly = frozen.loc[frozen.test_quarter.eq(str(q))]
            raw_parts = []
            for model in ('B v2', 'C v2'):
                saved = assembly.loc[assembly.model_label.eq(model)].set_index('transcriptid').loc[test.transcriptid]
                np.testing.assert_array_equal(saved.fit_events, np.full(len(test), design.n))
                np.testing.assert_array_equal(saved.normalized_prediction, (saved.raw_prediction-.5)/design.n)
                raw_parts.append(saved.raw_prediction.to_numpy())
            left, right = raw_parts
            combined = (left+right)/2
        for model, outcome in values.items():
            row_meta = dict(model_label=model, model_family=model, strategy_id=outcome.strategy,
                            model_selection_record_id=id_for(config, q.year, model))
            manifests.append(dict(**meta, **row_meta, recipe=serial(outcome.recipe), purged=purged,
                                  test_events=len(test), reused=frozen is not None and model != 'D'))
            if frozen is not None and model != 'D':
                continue
            raw = combined if outcome.strategy == 'D-Ensemble' else design.predict(outcome.recipe)
            rows.append(population.assign(**row_meta, raw_prediction=raw,
                                         normalized_prediction=(raw-.5)/design.n,
                                         predicted_positive=raw > design.zero_cutoff,
                                         historical_majority_positive=design.majority_positive,
                                         training_zero_rank_threshold=design.zero_cutoff, source='new fit'))
        components.append(population.assign(b_v2_raw=left, c_v2_raw=right, ensemble_raw=combined,
                                            b_v2_normalized=(left-.5)/design.n, c_v2_normalized=(right-.5)/design.n,
                                            ensemble_normalized=(combined-.5)/design.n,
                                            b_v2_record=id_for(config,q.year,'B v2'), c_v2_record=id_for(config,q.year,'C v2'),
                                            selected_strategy=values['D'].strategy))
    predicted = pd.concat(rows, ignore_index=True)
    if frozen is not None:
        saved = frozen.copy()
        saved['model_selection_record_id'] = [id_for(config,y,m) for y,m in zip(saved.test_year,saved.model_label)]
        saved = saved.assign(configuration=config, benchmark=NAMES[CONFIGS[config][0]],
                             model_family=saved.model_label, source='reused held-out prediction')
        predicted = pd.concat([saved[predicted.columns], predicted], ignore_index=True)
    return predicted, pd.concat(components, ignore_index=True), pd.DataFrame(manifests)


def cohort(frame, include_target=True):
    result = frame.set_index(KEY, verify_integrity=True)[IDENTITY if include_target else IDENTITY[:-1]].sort_index()
    for c in ('keydevid', 'permno', 'gvkey'):
        result[c] = result[c].astype('string')
    for c in ('call_date','day0','signal','label_maturity'):
        result[c] = pd.to_datetime(result[c], utc=True, format='mixed')
    return result.rename_axis(index=KEY)


def run_config(config):
    domain, window, source, previous = CONFIGS[config]
    market, sector, cuts = inputs()
    g = market if domain == 'market' else sector
    run = previous or 'H_verified_long'
    reference = read(source, 'evaluation_cohort_manifest').query('configuration == @run')
    recipes = frozen = None
    if previous:
        recipes = read(source, 'annual_selection_history')
        if 'configuration' in recipes:
            recipes = recipes.loc[recipes.configuration.eq(previous)]
        recipes = recipes.loc[recipes.window.eq(window) & recipes.horizon.eq(20) & recipes.model_label.isin(MODELS[:-1])]
        frozen = read(source, 'oos_predictions')
        frozen = frozen.loc[frozen.configuration.eq(previous) & frozen.model_label.isin(MODELS[:-1])]
    annual, diagnostics = annual_recipes(g, cuts, config, window, recipes)
    preds, components, specifications = predict(g, cuts, config, window, reference, annual, frozen)
    destination = OUT / 'checkpoints' / config
    destination.mkdir(exist_ok=False)
    for name, value in dict(ensemble_components=components, quarterly_fitted_specifications=specifications,
                            **diagnostics, oos_predictions=preds).items():
        protocol.csv(destination / f'{name}.csv', value)
    print(f'{config}: {len(preds)} matched forecasts saved', flush=True)


def run(workers):
    protocol.require(protocol.git('branch','--show-current') == 'research/healthcare-pit-gics', 'Unexpected branch')
    protocol.require((OUT / 'specification_checklist.md').is_file(), 'Complete the specification before execution')
    (OUT / 'checkpoints').mkdir(exist_ok=True)
    manifest = OUT / 'experiment_manifest.json'
    if not manifest.exists():
        write_json(manifest, dict(version='final_alignment_v1', branch=protocol.git('branch','--show-current'),
                                 revision=protocol.git('rev-parse','HEAD'), target='CAR[+2,+20]', models=MODELS,
                                 windows=['Rolling 5Y','Expanding'], benchmark_names=NAMES, full_years=YEARS[:-1],
                                 partial_year=2026, refit='Quarterly', selection='Annual chronological CV',
                                 d_candidates=['D-Joint','D-Ensemble'], ensemble_components=['B v2','C v2'],
                                 d_rolling='Omitted because the existing chronological folds already roll forward',
                                 d_interaction_pool=list(interaction_names((*protocol.LM,*protocol.FB))),
                                 feature_sets=dict(controls=protocol.CONTROLS, corrected_lm9=protocol.LM, finbert13=protocol.FB),
                                 estimator_grid=GRID, advanced_xgb_grid=XGB,
                                 environment={'python':platform.python_version(), **{p:version(p) for p in
                                              ('numpy','pandas','scipy','scikit-learn','pyarrow','xgboost')}},
                                 configuration_sources={k:[d,w,p.relative_to(protocol.ROOT).as_posix(),v]
                                                        for k,(d,w,p,v) in CONFIGS.items()},
                                 protected_sha256=protect_files(),
                                 runner_sha256=protocol.digest(Path(__file__).resolve()),
                                 checklist_sha256=protocol.digest(OUT / 'specification_checklist.md')))
    else:
        started = json.loads(manifest.read_text(encoding='utf-8'))
        protocol.require(started['runner_sha256'] == protocol.digest(Path(__file__).resolve())
                         and started['checklist_sha256'] == protocol.digest(OUT / 'specification_checklist.md'),
                         'Specification or runner changed after launch')
    pending = [key for key in reversed(CONFIGS) if not (OUT / 'checkpoints' / key / 'oos_predictions.csv').exists()]
    if workers == 1:
        for key in pending:
            run_config(key)
    elif pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(run_config, pending))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', default=1, type=int)
    run(parser.parse_args().workers)
