"""Prepare the static and effective-dated Healthcare cohorts without fitting models."""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

import healthcare_research as frozen


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from linguistic_alpha.data.historical_gics import classify_gics, effective_matches, gvkey_strings
from linguistic_alpha.events.timing import call_timestamp_utc, NY


RAW = ROOT / "data/raw"
TEAM = ROOT / "data/team_pit/sp500_pit"
OUT = ROOT / "outputs/healthcare_pit_gics"
EXTENDED = ROOT / "outputs/sp500_financial_extension/sp500_model_extended.csv"
CACHE = ROOT / "data/derived/finbert"
GICS = "comp_co_hgic.parquet"
CCM = "crsp_ccmxpf_lnkhist.parquet"
MARKET = "S&P 500"
LEGACY = "legacy_static_sector_benchmark"
HORIZONS = (5, 20)
KEYS = ["transcriptid", "keydevid", "companyid", "gvkey", "permno"]
SOURCE_FIELDS = [*KEYS, "call_date", "call_time_utc", "day0", "sector", "gind"]


def identifier_strings(values):
    """Strip the archive's integer-valued '.0' suffix without parsing a float."""
    return values.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)


def event_audit(events, history, alternative):
    result = events.rename(columns={"sector": "static_sector", "gind": "static_gind"}).copy()
    for key in (k for k in KEYS if k in result and k != "gvkey"):
        result[key] = identifier_strings(result[key])
    for key in ("transcriptid", "keydevid"):
        integral_id = result[key].str.fullmatch(r"[0-9]+", na=False)
        if not integral_id.all() or not result[key].is_unique:
            raise ValueError(f"Missing or duplicate event key: {key}")
    result["clock"] = call_timestamp_utc(result.call_date, result.call_time_utc)
    result["classification_date"] = result.clock.dt.tz_convert(NY).dt.tz_localize(None).dt.normalize()
    result["year"] = result.call_date.dt.year
    result = result.join(classify_gics(result, history, source="data/raw/" + GICS), validate="one_to_one")
    secondary = classify_gics(result, alternative)
    both = result.pit_gsector.notna() & secondary.pit_gsector.notna()
    compared = ["pit_gsector", "pit_ggroup", "pit_gind", "pit_gsubind"]
    same = (result[compared].eq(secondary[compared]).fillna(False)
            | (result[compared].isna() & secondary[compared].isna())).all(axis=1)
    conflict = both & ~same
    result["alternate_pit_gsector"] = secondary.pit_gsector
    result["alternate_gics_status"] = secondary.gics_status
    result.loc[conflict, "gics_status"] = "conflicting_snapshots"
    result.loc[conflict, [*compared, "pit_indfrom", "pit_indthru", "gics_source"]] = None
    result["static_healthcare"] = result.static_sector.eq("Health Care").fillna(False)
    result["pit_healthcare"] = result.pit_gsector.eq("35").fillna(False)
    return result


def select_sector(events, mode="static"):
    if mode not in ("static", "pit"):
        raise ValueError(f"Unknown sector classification mode: {mode}")
    return events.loc[events[f"{mode}_healthcare"]].copy()


def subset_frame(frame, audit, mode="static"):
    eligible = select_sector(audit, mode).transcriptid
    return frame.loc[identifier_strings(frame.transcriptid).isin(eligible)].copy()


def cohort_summary(audit):
    rows = []
    for year, events in [("all", audit), *audit.groupby("year", sort=True)]:
        static, pit = events.static_healthcare, events.pit_healthcare
        unknown = events.pit_gsector.isna()
        groups = {"archive": events, "static": events.loc[static], "pit": events.loc[pit],
                  "common": events.loc[static & pit], "added": events.loc[~static & pit],
                  "removed": events.loc[static & ~pit], "unknown": events.loc[unknown],
                  "static_unknown": events.loc[static & unknown]}
        row = {name + "_events": len(subset) for name, subset in groups.items()}
        row.update({name + "_issuers": subset.gvkey.nunique() for name, subset in groups.items()})
        row["unknown_pct_archive"] = 100 * unknown.mean()
        row["unknown_pct_static"] = 100 * unknown.loc[static].mean()
        rows.append({"year": year, **row})
    return pd.DataFrame(rows)


def calendar_and_members(modern):
    if modern:
        index = pd.read_parquet(TEAM / "crsp_dsp500_v2.parquet", columns=["caldt"]).caldt
        members = pd.read_parquet(TEAM / "crsp_msp500list_v2.parquet")
        if not members.indno.eq(1000500).all():
            raise ValueError("Unexpected index in CRSP S&P 500 membership")
        members = members.rename(columns={"mbrstartdt": "start", "mbrenddt": "ending"})
    else:
        index = pd.read_parquet(RAW / "crsp_dsi.parquet", columns=["date"]).date
        members = pd.read_parquet(RAW / "crsp_msp500list.parquet")
    calendar = pd.DatetimeIndex(pd.to_datetime(index)).sort_values()
    if calendar.hasnans or calendar.has_duplicates:
        raise ValueError("Invalid CRSP calendar")
    members = members[["permno", "start", "ending"]].copy()
    for bound in ("start", "ending"):
        members[bound] = pd.to_datetime(members[bound], errors="raise")
    if members.isna().any(axis=None) or members.ending.lt(members.start).any():
        raise ValueError("Invalid CRSP membership spell")
    return calendar, members


def benchmark_coverage(history):
    """Audit constituent classification before any weights or returns are calculated."""
    links = pd.concat([pd.read_parquet(folder / CCM) for folder in (RAW, TEAM)], ignore_index=True)
    links = links.loc[links.linktype.isin(["LC", "LU"]) & links.linkprim.isin(["P", "C"]),
                      ["permno", "gvkey", "linkdt", "linkenddt"]].copy()
    links["gvkey"] = gvkey_strings(links.gvkey)
    links = links.dropna(subset=["gvkey"])
    reports = []
    for modern in (False, True):
        calendar, members = calendar_and_members(modern)
        calendar = calendar[calendar.year >= (2025 if modern else 2010)]
        for year in calendar.year.unique():
            days = calendar[calendar.year == year]
            first = days.searchsorted(members.start)
            last = days.searchsorted(members.ending, side="right")
            base = pd.DataFrame(((permno, day) for permno, i, j in zip(members.permno, first, last)
                                 for day in days[i:j]), columns=["permno", "date"])
            base = base.drop_duplicates().reset_index(drop=True)
            dated = effective_matches(base, links, "permno", "date", "linkdt", "linkenddt")
            distinct = dated[["_row", "gvkey"]].drop_duplicates()
            n_links = distinct.groupby("_row").size().reindex(base.index, fill_value=0)
            single = distinct.loc[~distinct["_row"].duplicated(keep=False)].set_index("_row")
            base["gvkey"] = single.gvkey.reindex(base.index)
            codes = classify_gics(base, history, date="date")
            summary = base.assign(members=1, unlinked=n_links.eq(0), ambiguous_ccm=n_links.gt(1),
                                  unavailable_gics=n_links.eq(1) & codes.pit_gsector.isna(),
                                  healthcare_identified=codes.pit_gsector.eq("35").fillna(False))
            measures = ["members", "unlinked", "ambiguous_ccm", "unavailable_gics", "healthcare_identified"]
            counts = summary.groupby("date")[measures].sum().reindex(days)
            if counts.members.isna().any():
                raise ValueError("No S&P 500 membership on a CRSP session")
            counts["unknown_members"] = counts.unlinked + counts.ambiguous_ccm + counts.unavailable_gics
            reports.append(counts.rename_axis("date").reset_index())
    return pd.concat(reports, ignore_index=True)


def reconciled_static(frames):
    """Verify every frozen outer test identity, signal and target without fitting."""
    saved = pd.read_csv(frozen.COMPARISON / "matched_predictions_local.csv", dtype={"gvkey": "string"},
                        parse_dates=["call_date", "signal"], float_precision="round_trip")
    for (benchmark, year, horizon, _), stored in saved.groupby(["benchmark", "year", "horizon", "window"]):
        source = frames[benchmark]
        fields = ["transcriptid", "gvkey", "call_date", "signal"]
        target = f"car_2_{horizon}"
        rebuilt = source.loc[source.year.eq(year) & source[f"eligible_{horizon}"], [*fields, target]]
        rebuilt = rebuilt.rename(columns={target: "actual_car"})
        order = lambda frame: frame.sort_values("transcriptid").reset_index(drop=True)
        pd.testing.assert_frame_equal(order(rebuilt), order(stored[[*fields, "actual_car"]]),
                                      check_dtype=False, check_exact=True)
    return len(saved), saved.groupby(["benchmark", "year", "horizon", "window"]).ngroups


def training_audit(comparison, saved, name, static, pit):
    rows = []
    for entry in saved.loc[saved.benchmark.eq(name)].itertuples(index=False):
        cutoff = pd.Timestamp(entry.refit_cutoff)
        ref, purged = comparison.outer_train(static, entry.year, entry.horizon, entry.train_start, cutoff)
        trial, trial_purged = comparison.outer_train(pit, entry.year, entry.horizon, entry.train_start, cutoff)
        if (len(ref), ref.gvkey.nunique(), purged) != (entry.train_events, entry.train_issuers, entry.purged_at_refit):
            raise ValueError("Static training cohort does not match the frozen count")
        rows.append({"benchmark": MARKET if name == MARKET else LEGACY, "year": entry.year,
                     "horizon": entry.horizon, "window": entry.window, "frozen_refit_cutoff": cutoff,
                     "static_events": len(ref), "pit_events": len(trial), "static_issuers": ref.gvkey.nunique(),
                     "pit_issuers": trial.gvkey.nunique(), "static_purged": purged, "pit_purged": trial_purged})
    return rows


def prepared_inputs(out, mode="static"):
    frozen_inputs = frozen.check_frozen_baseline()
    sys.path.insert(0, str(frozen.COMPARISON))
    comparison = frozen.local_module("run_comparison")
    _, frames, provenance = comparison.inputs(out)
    frozen.check_frozen_inputs(frozen_inputs, provenance.get)
    matched_rows, settings = reconciled_static(frames)
    protocol = frozen.read_json(frozen.PROTOCOL)
    unified = frozen.read_json(frozen.UNIFIED / "frozen_unified_spec.json")
    if frozen.sha256(CACHE / "feature_manifest.json") != unified["finbert_feature_manifest_sha256"]:
        raise ValueError("Frozen FinBERT manifest differs")
    fb = unified["finbert_features"]
    features = pd.read_parquet(CACHE / "call_features.parquet", columns=["transcriptid", *fb])
    features["transcriptid"] = identifier_strings(features.transcriptid)
    if features.transcriptid.isna().any() or not features.transcriptid.is_unique:
        raise ValueError("Missing or duplicate FinBERT keys")
    events = pd.read_csv(EXTENDED, usecols=SOURCE_FIELDS, dtype=dict.fromkeys([*KEYS, "gind"], "string"),
                         parse_dates=["call_date", "day0"], float_precision="round_trip")
    primary = pd.read_parquet(RAW / GICS)
    secondary = pd.read_parquet(TEAM / GICS)
    audit = event_audit(events, primary, secondary)
    by_id = audit.set_index("transcriptid")
    counts, train_counts, matched_checks, market = [], [], [], None
    saved_training = pd.read_csv(frozen.COMPARISON / "training_cohorts.csv")
    models = [*protocol["controls"], *protocol["lm"], *fb]
    common_columns = ["day0", "signal", "mature_5", "mature_20", "car_2_5", "car_2_20", *models]
    for name, original in frames.items():
        source = original.copy()
        for field in ("transcriptid", "keydevid", "companyid", "permno"):
            source[field] = identifier_strings(source[field])
        idx = source.transcriptid
        identities = by_id.reindex(idx)
        if not identities.static_healthcare.eq(True).all():
            raise ValueError("Frozen inputs include a non-Healthcare or unmatched identifier")
        for field in ("gvkey", "keydevid", "companyid", "permno", "call_date", "call_time_utc"):
            observed = source[field] if field == "call_date" else source[field].astype("string")
            pd.testing.assert_series_equal(observed.reset_index(drop=True), identities[field].reset_index(drop=True),
                                           check_dtype=False, check_names=False)
        source = source.merge(features, on="transcriptid", how="left", validate="one_to_one")
        static = subset_frame(source, audit)
        pd.testing.assert_frame_equal(static, source, check_exact=True)
        pit = subset_frame(source, audit, "pit")
        common = static.loc[static.transcriptid.isin(pit.transcriptid)]
        pd.testing.assert_frame_equal(common[common_columns], pit[common_columns], check_exact=True)
        benchmark = MARKET if name == MARKET else LEGACY
        matched_checks.append({"benchmark": benchmark, "matched_input_events": len(common),
                               "matched_issuers": common.gvkey.nunique(), "day0_differences": 0,
                               "car_2_5_differences": 0, "car_2_20_differences": 0,
                               "signal_or_label_maturity_differences": 0, "control_differences": 0,
                               "lm_differences": 0, "finbert_differences": 0,
                               "finbert_cached_events": int(common.transcriptid.isin(features.transcriptid).sum()),
                               "pit_sector_comparison": "unavailable"})
        train_counts.extend(training_audit(comparison, saved_training, name, static, pit))
        for year in (2024, 2025, 2026):
            for horizon in HORIZONS:
                valid = f"eligible_{horizon}"
                row = {"benchmark": benchmark, "year": year, "horizon": horizon}
                for label, frame in [("static", static), ("common", common), ("pit", pit)]:
                    cohort = frame.loc[frame.year.eq(year) & frame[valid]]
                    row[label + "_events"] = len(cohort)
                    row[label + "_issuers"] = cohort.gvkey.nunique()
                counts.append(row)
        if name == MARKET:
            market = subset_frame(source, audit, mode)
            audit["frozen_market_input"] = audit.transcriptid.isin(idx)
            audit["study_day0"] = audit.transcriptid.map(source.day0.set_axis(idx))
    if market is None:
        raise ValueError("No frozen S&P 500 input frame")
    coverage = benchmark_coverage(pd.concat([primary, secondary], ignore_index=True))
    return (audit, market, pd.DataFrame(counts), pd.DataFrame(train_counts), pd.DataFrame(matched_checks),
            coverage, matched_rows, settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sector-classification-mode", choices=("static", "pit"), default="static")
    parser.add_argument("--out", type=Path, required=True, help="Fresh directory under outputs/healthcare_pit_gics")
    args = parser.parse_args()
    out = args.out.resolve()
    if not out.is_relative_to(OUT.resolve()):
        parser.error("Use a new output directory under outputs/healthcare_pit_gics")
    frozen.fresh_directory(out)
    (audit, inputs, counts, training, checks, market_coverage, matches,
     settings) = prepared_inputs(out, args.sector_classification_mode)
    audit["historical_sector_car_status"] = "benchmark_unavailable"
    for horizon in HORIZONS:
        audit[f"pit_sector_car_2_{horizon}"] = float("nan")
    audit.to_parquet(out / "event_audit_local.parquet", index=False)
    inputs.to_parquet(out / "selected_market_inputs_local.parquet", index=False)
    cohort_summary(audit).to_csv(out / "classification_summary.csv", index=False)
    counts.to_csv(out / "annual_label_cohorts.csv", index=False)
    training.to_csv(out / "annual_training_cohorts.csv", index=False)
    checks.to_csv(out / "matched_event_validation.csv", index=False)
    market_coverage.to_csv(out / "benchmark_coverage.csv", index=False)
    status_counts = audit.groupby(["year", "gics_status"]).size().rename("events").reset_index()
    status_counts.to_csv(out / "classification_status.csv", index=False)
    changes = audit.groupby("gvkey")[["pit_gsector", "pit_gind"]].nunique()
    summary = {
        "sector_classification_mode": args.sector_classification_mode,
        "classification_date": "New York call date; effective history, vendor availability unverified",
        "static_benchmark": LEGACY,
        "historical_sector_benchmark": "unavailable",
        "benchmark_sessions_audited": len(market_coverage),
        "constituent_sessions_fully_classified": int(market_coverage.unknown_members.eq(0).sum()),
        "static_frozen_evaluation_rows_verified": matches,
        "static_frozen_settings_verified": settings,
        "market_pit_events_without_frozen_inputs": int((audit.pit_healthcare & ~audit.frozen_market_input).sum()),
        "new_pit_events_pending_market_inputs": int((audit.pit_healthcare & ~audit.static_healthcare
                                                     & ~audit.frozen_market_input).sum()),
        "gvkeys_with_observed_sector_changes": int(changes.pit_gsector.gt(1).sum()),
        "gvkeys_with_observed_industry_changes": int(changes.pit_gind.gt(1).sum()),
        "classification_input_sha256": {(p / GICS).relative_to(ROOT).as_posix(): frozen.sha256(p / GICS)
                                        for p in (RAW, TEAM)},
    }
    (out / "integration_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
