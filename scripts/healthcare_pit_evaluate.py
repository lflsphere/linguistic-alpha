"""Run the six annual S&P 500 expanding Healthcare comparisons with frozen model logic."""

import argparse
import os
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from scipy import stats

import healthcare_pit_gics as gics
import healthcare_research as frozen


MARKET = gics.MARKET
EXPANDING, ROLLING = "Expanding", "Rolling 5Y"
YEARS = (2024, 2025, 2026)
MODELS = ("A", "B", "B*", "C", "C*")
PAIRS = (("B", "A"), ("B*", "A"), ("C", "A"), ("C*", "A"), ("C", "B"))
KEY = ["year", "horizon", "benchmark", "window"]
FULL = "Five-model common (train-imputed)"


def csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def case(table, context):
    mask = pd.Series(True, index=table.index)
    for name, value in context.items():
        mask &= table[name].eq(value)
    return table.loc[mask]


def need(condition, message):
    if not condition:
        raise ValueError(message)


def load_inputs(out, baseline, fb, spec):
    expected = frozen.check_frozen_baseline()
    need(fb.snapshot() == spec["existing_outputs_sha256"], "Frozen A/B/B* snapshot differs")
    need(frozen.sha256(gics.CACHE / "feature_manifest.json") == spec["finbert_feature_manifest_sha256"],
         "Frozen FinBERT store differs")
    need(tuple(spec["finbert_features"]) == fb.FEATURES, "FinBERT feature definitions differ")
    protocol = spec["existing_protocol"]
    need(protocol == frozen.read_json(frozen.PROTOCOL), "Frozen research specifications differ")
    need(tuple(protocol["controls"]) == baseline.CONTROLS and tuple(protocol["lm"]) == baseline.LM,
         "Control or LM feature definitions differ")
    local = gics.OUT / "phase1_pit"
    summary = frozen.read_json(local / "integration_summary.json")
    for name, digest in summary["classification_input_sha256"].items():
        need(frozen.sha256(frozen.ROOT / name) == digest, "Phase 1 GICS snapshot differs")
    events = csv(gics.EXTENDED, usecols=gics.SOURCE_FIELDS,
                 dtype=dict.fromkeys([*gics.KEYS, "gind"], "string"), parse_dates=["call_date", "day0"])
    audit = gics.event_audit(events, pd.read_parquet(gics.RAW / gics.GICS), pd.read_parquet(gics.TEAM / gics.GICS))
    old_audit = pd.read_parquet(local / "event_audit_local.parquet")
    pd.testing.assert_frame_equal(audit, old_audit[audit.columns], check_exact=True)
    removed = audit.loc[audit.static_healthcare & ~audit.pit_healthcare]
    need((len(audit), int(audit.static_healthcare.sum()), int(audit.pit_healthcare.sum())) == (29698, 3551, 3492)
         and len(removed) == 59 and removed.year.between(2010, 2018).all(), "Phase 1 cohort changed")

    native, frames, provenance = baseline.inputs(out)
    frozen.check_frozen_inputs(expected, provenance.get)
    market = frames[MARKET].copy()
    for field in ("transcriptid", "keydevid", "companyid", "permno"):
        market[field] = gics.identifier_strings(market[field])
    features = pd.read_parquet(gics.CACHE / "call_features.parquet", columns=["transcriptid", *fb.FEATURES])
    features["transcriptid"] = gics.identifier_strings(features.transcriptid)
    market = market.merge(features, on="transcriptid", how="left", validate="one_to_one")
    frames = {mode: gics.subset_frame(market, audit, mode) for mode in ("static", "pit")}
    for mode, frame in frames.items():
        prepared = gics.OUT / f"phase1_{mode}" / "selected_market_inputs_local.parquet"
        pd.testing.assert_frame_equal(frame.reset_index(drop=True), pd.read_parquet(prepared), check_exact=True)
    pd.testing.assert_frame_equal(frames["static"].loc[frames["pit"].index], frames["pit"], check_exact=True)
    need(set(frames["static"].transcriptid) - set(frames["pit"].transcriptid) == set(removed.transcriptid),
         "The runner did not apply exactly the Phase 1 exclusions")
    return native, frames, set(removed.transcriptid)


def fold_members(train, year, maturity, refit):
    validation = train.loc[train.year.eq(year)]
    cutoff = validation.day1_close_bound.min()
    history = train.loc[train.year.lt(year)]
    fit = history.loc[history[maturity].lt(cutoff)]
    need(len(fit) >= 100 and fit.gvkey.nunique() >= 25 and len(validation) >= 50
         and validation.gvkey.nunique() >= 20, "Insufficient chronological fold")
    need(fit[maturity].lt(cutoff).all() and validation[maturity].lt(refit).all()
         and set(fit.transcriptid).isdisjoint(validation.transcriptid), "Fold maturity or overlap failure")
    return fit, validation, cutoff, len(history) - len(fit)


def verify_saved_fold(members, row, maturity):
    fit, validation, cutoff, purged = members
    need((len(fit), fit.gvkey.nunique(), len(validation), validation.gvkey.nunique(), purged,
          cutoff, fit[maturity].max(), validation[maturity].max()) ==
         (row.train_events, row.train_issuers, row.validation_events, row.validation_issuers, row.purged,
          pd.Timestamp(row.inner_cutoff), pd.Timestamp(row.max_fit_maturity), pd.Timestamp(row.max_validation_maturity)),
         "Historical fold does not reconcile with its ledger")


def run_cohorts(baseline, frames, removed, training, folds, saved):
    """Validate all rolling controls and expanding cohorts before any estimator fits."""
    jobs, ledger = [], []
    for entry in training.itertuples(index=False):
        context = {k: getattr(entry, k) for k in KEY}
        years = range(entry.year - 3, entry.year)
        refit = pd.Timestamp(entry.refit_cutoff)
        h = entry.horizon
        maturity, target = f"mature_{h}", f"car_2_{h}"
        trains, tests = {}, {}
        archived = case(saved, context).sort_values("transcriptid")
        for name, frame in frames.items():
            train, purged = baseline.outer_train(frame, entry.year, h, entry.train_start, refit)
            test = frame.loc[frame.year.eq(entry.year) & frame[f"eligible_{h}"]].sort_values("transcriptid")
            need(train[maturity].lt(refit).all() and train.year.lt(entry.year).all()
                 and test.signal.gt(refit).all() and test.signal.lt(test.day2_open).all()
                 and set(train.transcriptid).isdisjoint(test.transcriptid), "Outer maturity or overlap failure")
            fields = ["transcriptid", "gvkey", "call_date", "signal", "actual_car"]
            observed = test.rename(columns={target: "actual_car"})[fields].reset_index(drop=True)
            expected = archived[fields].reset_index(drop=True)
            need(observed.shape == expected.shape and observed.eq(expected).all(axis=None),
                 "Archived test identities, exact timestamps or CAR labels differ")
            if name == "static":
                need((len(train), train.gvkey.nunique(), purged, train[maturity].max()) ==
                     (entry.train_events, entry.train_issuers, entry.purged_at_refit,
                      pd.Timestamp(entry.max_training_maturity)), "Static outer training ledger differs")
            trains[name], tests[name] = train, test
        pd.testing.assert_frame_equal(tests["static"], tests["pit"], check_exact=True)
        want = removed if entry.window == EXPANDING else set()

        def account(static, pit, stage, val_year, cutoff, val):
            diff = set(static.transcriptid) - set(pit.transcriptid)
            need(diff == want and set(pit.transcriptid).isdisjoint(removed), "Unexpected training membership")
            pd.testing.assert_frame_equal(static.loc[pit.index], pit, check_exact=True)
            ledger.append(dict(**context, stage=stage, validation_year=val_year, cutoff=cutoff,
                               static_training_events=len(static), pit_training_events=len(pit), removed_events=len(diff),
                               static_training_issuers=static.gvkey.nunique(), pit_training_issuers=pit.gvkey.nunique(),
                               removed_transcriptids="|".join(sorted(diff, key=int)), validation_events=len(val),
                               static_max_training_maturity=static[maturity].max(),
                               pit_max_training_maturity=pit[maturity].max()))

        account(trains["static"], trains["pit"], "outer_refit", None, refit, tests["pit"])
        rows = list(case(folds, context).sort_values("validation_year").itertuples(index=False))
        need([r.validation_year for r in rows] == list(years), "Unexpected inner validation years")
        for row in rows:
            old = fold_members(trains["static"], row.validation_year, maturity, refit)
            new = fold_members(trains["pit"], row.validation_year, maturity, refit)
            verify_saved_fold(old, row, maturity)
            pd.testing.assert_frame_equal(old[1], new[1], check_exact=True)
            need(old[2] == new[2] and set(new[1].transcriptid).isdisjoint(removed), "Inner validation cohort differs")
            account(old[0], new[0], "inner_fit", row.validation_year, new[2], new[1])
        jobs.append((context, entry, trains, tests["pit"], archived))
    return jobs, ledger


def fit_case(baseline, fb, native, train, test, context, refit):
    """Invoke the existing LM and FinBERT selection paths on the supplied cohort."""
    h, y = context["horizon"], context["year"]
    target = f"car_2_{h}"
    lm_folds, audit = baseline.fold_history(train, y, h, native, context)
    for row in pd.DataFrame(audit).itertuples(index=False):
        verify_saved_fold(fold_members(train, row.validation_year, f"mature_{h}", refit), row, f"mature_{h}")
    lm = baseline.InnerSearch(lm_folds, context).select()
    lm_fields = baseline.CONTROLS + baseline.LM
    x, z = baseline.arrays(native, train, test[list(lm_fields)])
    ranks = stats.rankdata(train[target])
    predictions, selection = {}, []
    for name, (route, subset, estimator, score) in lm.items():
        ids = [lm_fields.index(f) for f in baseline.CONTROLS + tuple(m for m in baseline.LM if m in subset)]
        predictions[name] = baseline.estimator(estimator).fit(x[:, ids], ranks).predict(z[:, ids])
        selection.append(dict(model=name, route=route, features="|".join(subset), estimator=estimator, inner_rank_ic=score))
    need(bool(lm["B"][1]) or np.array_equal(predictions["A"], predictions["B"]), "LM controls fallback differs")
    search = fb.ForwardSearch(fb.chronological_folds(native, train, h, pd.DataFrame(audit), refit), context)
    a = SimpleNamespace(estimator=lm["A"][2], inner_rank_ic=lm["A"][3])
    recipes = search.select(a)
    x, z, *_ = fb.matrices(native, train, test[list(fb.FIELDS)])
    for name, recipe in recipes.items():
        subset, result, _ = recipe
        ids = [fb.FIELDS.index(f) for f in fb.CONTROLS + tuple(f for f in fb.FEATURES if f in subset)]
        predictions[name] = (predictions["A"] if name == "C" and not subset else
                             baseline.estimator(result["estimator"]).fit(x[:, ids], ranks).predict(z[:, ids]))
        row = fb.model_log(name, context, recipe, refit, len(train), len(test))
        selection.append({k: row[k] for k in ("model", "route", "features", "estimator", "inner_rank_ic")})
    need(all(np.isfinite(v).all() for v in predictions.values()), "Nonfinite outer predictions")
    return predictions, pd.DataFrame(selection).set_index("model")


def replay_static(predictions, selected, archived, recipes, context):
    for name in MODELS:
        np.testing.assert_allclose(predictions[name], archived[name], rtol=0, atol=1e-10, err_msg=str(context))
        old, new = recipes.loc[name], selected.loc[name]
        need(all(old[k] == new[k] for k in ("route", "features", "estimator"))
             and abs(old.inner_rank_ic - new.inner_rank_ic) < 1e-12, f"Static selection replay differs: {context}, {name}")


def frozen_metrics(metrics, archived, test, perf, increments, context):
    actual = archived.actual_car.to_numpy()
    rank_ic = {m: metrics.correlation(archived[m], actual)[0] for m in MODELS}
    frozen_ic = case(perf, context).set_index("model")
    for m in MODELS:
        need(abs(rank_ic[m] - frozen_ic.at[m, "rank_ic"]) < 1e-12
             and len(test) == frozen_ic.at[m, "events"], "Frozen outer metrics differ")
    old_increments = case(increments, context).set_index("contrast")
    for m, a in PAIRS:
        need(abs(rank_ic[m] - rank_ic[a] - old_increments.at[f"{m}\u2212{a}", "delta_rank_ic"]) < 1e-12,
             "Frozen incremental IC differs")
    return rank_ic


def run(out, mode):
    sys.path[:0] = [str(frozen.COMPARISON), str(frozen.UNIFIED)]
    baseline = frozen.local_module("run_comparison")
    fb = frozen.local_module("fit_finbert")
    metrics = frozen.local_module("research_metrics")
    spec = frozen.read_json(frozen.UNIFIED / "frozen_unified_spec.json")
    forecast_file = frozen.UNIFIED / "five_model_predictions_local.parquet"
    need(frozen.sha256(forecast_file) == frozen.read_json(frozen.UNIFIED / "integrity.json")["predictions_sha256"],
         "Frozen predictions failed their integrity check")
    saved = pd.read_parquet(forecast_file)
    saved["transcriptid"] = gics.identifier_strings(saved.transcriptid)
    training = case(csv(frozen.COMPARISON / "training_cohorts.csv"), {"benchmark": MARKET})
    folds = csv(frozen.COMPARISON / "cv_folds.csv")
    perf = case(csv(frozen.UNIFIED / "annual_model_performance.csv"), {"sample": FULL})
    static_increments = case(csv(frozen.UNIFIED / "annual_increments.csv"), {"sample": FULL})
    recipes = pd.concat([csv(frozen.COMPARISON / "selected_features.csv"),
                         csv(frozen.UNIFIED / "finbert_selected_features.csv")], ignore_index=True)
    recipes["features"] = recipes.features.fillna("")
    native, frames, removed = load_inputs(out, baseline, fb, spec)
    jobs, ledger = run_cohorts(baseline, frames, removed, training, folds, saved)
    need(len(jobs) == 12 and {(c["year"], c["horizon"], c["window"]) for c, *_ in jobs}
         == {(y, h, w) for y in YEARS for h in gics.HORIZONS for w in (EXPANDING, ROLLING)}, "Unexpected run grid")
    references = [frozen_metrics(metrics, archived, test, perf, static_increments, context)
                  for context, _, _, test, archived in jobs]
    summary, increments, selections, scores, rolling = [], [], [], [], []
    for (context, entry, trains, test, archived), static_ic in zip(jobs, references):
        refit = pd.Timestamp(entry.refit_cutoff)
        old = case(recipes, context).set_index("model")
        realized = archived.actual_car.to_numpy()
        if context["window"] == ROLLING:
            rolling.extend(dict(**context, model=m, refit=False, predictions="frozen_reused",
                                rank_ic=static_ic[m], training_events=len(trains["static"]), test_events=len(test)) for m in MODELS)
            continue
        replay, replay_recipes = fit_case(baseline, fb, native, trains["static"], test, context, refit)
        replay_static(replay, replay_recipes, archived, old, context)
        need(all(abs(metrics.correlation(replay[m], realized)[0] - static_ic[m]) < 1e-12 for m in MODELS),
             "Replayed static Rank IC differs")
        if mode == "static":
            summary.extend(dict(**context, model=m, rank_ic=static_ic[m],
                                max_abs_error=float(np.max(np.abs(replay[m] - archived[m]))), validation="passed") for m in MODELS)
            continue
        predictions, fitted = fit_case(baseline, fb, native, trains["pit"], test, context, refit)
        pit_ic = {m: metrics.correlation(predictions[m], realized)[0] for m in MODELS}
        pairs = test[["transcriptid", "keydevid", "gvkey", "permno", "call_date", "day0", "signal"]].reset_index(drop=True)
        pairs = pairs.assign(**context, actual_car=realized,
                             **{f"static_{m}": archived[m].to_numpy() for m in MODELS},
                             **{f"pit_{m}": predictions[m] for m in MODELS})
        scores.append(pairs)
        cols = [f"{side}_{m}" for side in ("static", "pit") for m in MODELS] + ["actual_car"]
        eye = np.eye(10)
        contrasts = eye[5:] - eye[:5]
        confidence = {MODELS[i]: row for i, row in metrics.uncertainty(pairs, cols, [(i, 10) for i in range(10)],
                      contrasts, entry.year, baseline.SEED + 100 * entry.year + 10 * entry.horizon)
                      if row["method"] == "Issuer cluster"}
        for m in MODELS:
            ci = confidence[m]
            change = pit_ic[m] - static_ic[m]
            need(abs(change - ci["point"]) < 1e-12, "Bootstrap point estimate differs")
            left, right = old.loc[m], fitted.loc[m]
            spec_fields = ("route", "features", "estimator", "inner_rank_ic")
            explanation = {f"{side}_{field}": row[field] for side, row in (("static", left), ("pit", right)) for field in spec_fields}
            feature_sets = [set(r.features.split("|")) - {""} for r in (left, right)]
            selection = dict(**context, model=m, **explanation, delta_inner_rank_ic=right.inner_rank_ic-left.inner_rank_ic,
                             features_added="|".join(sorted(feature_sets[1]-feature_sets[0])),
                             features_removed="|".join(sorted(feature_sets[0]-feature_sets[1])))
            selections.append(selection)
            errors = np.abs(predictions[m] - archived[m].to_numpy())
            rho, pearson = metrics.correlation(predictions[m], archived[m].to_numpy())
            summary.append(dict(**selection, static_rank_ic=static_ic[m], pit_rank_ic=pit_ic[m], pit_minus_static_rank_ic=change,
                                static_training_events=len(trains["static"]), pit_training_events=len(trains["pit"]),
                                matched_test_events=len(test), matched_test_issuers=test.gvkey.nunique(), prediction_spearman=rho,
                                prediction_pearson=pearson, prediction_max_abs_diff=errors.max(), prediction_mean_abs_diff=errors.mean(),
                                static_replay_max_abs_diff=float(np.abs(replay[m]-archived[m].to_numpy()).max()),
                                issuer_ci_lower=ci["lower"], issuer_ci_upper=ci["upper"], issuer_bootstrap_draws=ci["draws"]))
        for m, a in PAIRS:
            old_gap, new_gap = static_ic[m] - static_ic[a], pit_ic[m] - pit_ic[a]
            increments.append(dict(**context, contrast=f"{m}-{a}", matched_test_events=len(test),
                                   static_incremental_rank_ic=old_gap, pit_incremental_rank_ic=new_gap,
                                   pit_minus_static_incremental_rank_ic=new_gap-old_gap))
        print(f"{entry.year} +{entry.horizon}: {len(test)} identical test events, {len(trains['pit'])} PIT training events", flush=True)
    need(len(summary) == len(rolling) == 30 and len(ledger) == 48, "Incomplete experiment results")
    baseline.table(out, "rolling_5y_control", rolling)
    if mode == "static":
        baseline.table(out, "static_replay", summary)
        return
    need(len(increments) == len(selections) == 30 and len(scores) == 6, "Incomplete PIT experiment")
    for name, data in [("comparison_summary", summary), ("incremental_ic_comparison", increments),
                       ("training_cohort_changes", ledger), ("feature_selection_changes", selections)]:
        baseline.table(out, name, data)
    pd.concat(scores, ignore_index=True).to_csv(out / "prediction_comparison.csv", index=False, float_format="%.17g")
    write_report(out, summary, increments)


def write_report(out, summary, increments):
    largest = max(summary, key=lambda r: abs(r["pit_minus_static_rank_ic"]))
    both = [r for r in summary if r["issuer_ci_lower"] > 0 or r["issuer_ci_upper"] < 0]
    result = pd.DataFrame(summary)
    scores = pd.DataFrame(increments)
    lines = ["# Phase 2A Healthcare PIT GICS sensitivity", "",
             "Six expanding S&P 500 configurations cover 2024, 2025 and partial 2026 at CAR[+2,+5] and CAR[+2,+20]. "
             "PIT excludes the same 59 calls from 2010–2018 in each outer fit and each inner fit. Outer outcomes, feature "
             "values, validation events and label maturity remain identical on all shared rows.", "",
             "The runner uses the frozen transforms, estimator grid, LM selection and FinBERT selection. It reruns selection "
             "on filtered training folds and uses only cached FinBERT13. Static predictions and Rank IC were replayed within "
             "the same six settings. All six Rolling 5Y training, validation and test inputs agreed exactly, so Rolling 5Y "
             "scores were reused. The ledger includes the affected keys locally.", "",
             f"The largest absolute IC change is {largest['pit_minus_static_rank_ic']:+.4f} "
             f"({largest['model']}, {largest['year']}, +{largest['horizon']}). "
             f"{len(both)} of 30 exploratory paired issuer-cluster intervals exclude zero. These are pointwise and conditional "
             "on the fitted predictions. Settings share calls. The experiment measures sensitivity to training classification.", "",
             "## PIT minus static absolute Rank IC", "", "| Year | Horizon | " + " | ".join(MODELS) + " |",
             "| --- | --- | " + " | ".join(["---:"] * 5) + " |"]
    for (y, h), group in result.groupby(["year", "horizon"]):
        values = group.set_index("model").pit_minus_static_rank_ic
        lines.append(f"| {y} | +{h} | " + " | ".join(f"{values[m]:+.4f}" for m in MODELS) + " |")
    lines.extend(["", "## PIT incremental Rank IC", "", "| Year | Horizon | B-A | B*-A | C-A | C*-A | C-B |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for (y, h), group in scores.groupby(["year", "horizon"]):
        values = group.set_index("contrast").pit_incremental_rank_ic
        lines.append(f"| {y} | +{h} | " + " | ".join(f"{values[f'{m}-{a}']:+.4f}" for m, a in PAIRS) + " |")
    lines.extend(["", "## Scope limits", "",
                  "Historical GICS effective dates do not establish the vendor release time. The existing financial-information "
                  "timing and close-to-close CAR signal mismatch are outside this test. Partial 2026 is incomplete. The "
                  "historical Healthcare sector benchmark remains unavailable. A longer quarterly study would need a new "
                  "chronological feasibility audit of coverage, label maturity, folds and the evaluation plan.", ""])
    (out / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sector-classification-mode", choices=("static", "pit"), default="static")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory under outputs/healthcare_pit_gics")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(gics.OUT.resolve()):
        parser.error("Use a fresh directory under outputs/healthcare_pit_gics")
    branch = subprocess.check_output([*frozen.GIT, "branch", "--show-current"], cwd=frozen.ROOT, text=True)
    need(branch.strip() == "research/healthcare-pit-gics", "Run this adapter on research/healthcare-pit-gics")
    frozen.fresh_directory(out)
    run(out, args.sector_classification_mode)


if __name__ == "__main__":
    main()
