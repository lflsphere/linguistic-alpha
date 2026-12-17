"""Command line entry point: ``la <stage> [--config path]``.

Stages run in order; each reads the previous stage's parquet files, so any stage can be
re-run on its own. Unimplemented stages fail with NotImplementedError by design.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from linguistic_alpha.config import REPO_ROOT, Config, load_config
from linguistic_alpha.data import transcripts
from linguistic_alpha.io import read_table, read_table_isin, write_table


def stage_pull(cfg: Config, args: argparse.Namespace) -> None:
    from linguistic_alpha.data.wrds_pull import run_pull

    run_pull(cfg, groups=tuple(args.groups))


def _trading_days(cfg: Config) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(read_table(cfg.paths.raw, "crsp_dsf_v2",
                                       columns=["dlycaldt"])["dlycaldt"].unique())


def _wrote(cfg: Config, path, n: int) -> None:
    print(f"wrote {path.relative_to(cfg.paths.interim.parent.parent)}: {n:,} rows")


def _raw_shards(folder, name: str) -> list:
    return sorted(folder.glob(f"{name}_[0-9][0-9][0-9][0-9].parquet"))


def stage_transcripts(cfg: Config, args: argparse.Namespace) -> None:
    """Two passes (docs/pipeline.md, Stage order), with ``la events`` in between.

    ``--pass parse``: every version -> ``interim/transcript_versions`` (all-version metadata) and
    ``interim/components_<yyyy>`` (one shard per raw component shard; all versions do not fit in
    one frame). ``--pass select``: one version per keydevid (``transcripts.select_versions``,
    capped at the entry close where ``la events`` found a release Day 0), for every call, then
    ``interim/transcript_calls``, ``qa_pairs``, ``call_sections``.
    ``--legacy``: components from the legacy panel.xlsx, then pairs and sections.
    """
    interim = cfg.paths.interim
    if args.legacy:
        panel = pd.read_excel(cfg.paths.legacy_panel, dtype={"gvkey": str})
        components = transcripts.components_from_legacy_panel(panel)
        _write_text_tables(cfg, components, with_components=True)
        return

    if args.pass_ == "parse":
        detail = read_table(cfg.paths.raw, "ciq_transcript_detail")
        _wrote(cfg, write_table(transcripts.annotate_versions(detail), interim,
                                "transcript_versions"), len(detail))
        for shard in _raw_shards(cfg.paths.raw, "ciq_transcript_component"):
            year = shard.stem[-4:]
            raw = pd.read_parquet(shard)
            tids = raw["transcriptid"].dropna().unique()
            try:
                persons = read_table_isin(cfg.paths.raw, "ciq_transcript_person", "transcriptid",
                                          tids, columns=["transcriptid", "transcriptpersonid",
                                                         "speakertypename"])
            except FileNotFoundError:
                persons = None
            comp = transcripts.build_components(raw, persons)
            _wrote(cfg, write_table(comp, interim, f"components_{year}"), len(comp))
        # io.read_table prefers a single file over shards: retire the old selected-only table
        single = interim / "components.parquet"
        if single.exists():
            legacy = interim / "legacy_select" / "components.parquet"
            legacy.parent.mkdir(exist_ok=True)
            if legacy.exists():
                single.unlink()
            else:
                single.replace(legacy)
            print(f"retired {single.name} (copy in {legacy.parent.name}/)")
        return

    # select pass
    versions = read_table(interim, "transcript_versions")
    day0 = None
    parts = []
    for name in ("events", "events_excluded"):
        try:
            parts.append(read_table(cfg.paths.processed, name, columns=["keydevid", "day0"]))
        except FileNotFoundError:
            pass
    if parts:
        d = pd.concat(parts).dropna().drop_duplicates("keydevid")
        day0 = d.set_index("keydevid")["day0"]
    else:
        print("no processed/events yet: version cutoff not capped at the entry (run la events)")
    detail = transcripts.select_versions(versions, _trading_days(cfg), cfg.raw, release_day0=day0)
    keep = detail["transcriptid"].dropna().unique()
    components = read_table_isin(interim, "components", "transcriptid", keep)
    _wrote(cfg, write_table(detail, interim, "transcript_calls"), len(detail))
    _write_text_tables(cfg, components, with_components=False)


def _write_text_tables(cfg: Config, components: pd.DataFrame, with_components: bool) -> None:
    out = [("qa_pairs", transcripts.pair_qa(components)),
           ("call_sections", transcripts.call_sections(components))]
    if with_components:
        out.insert(0, ("components", components))
    for name, df in out:
        _wrote(cfg, write_table(df, cfg.paths.interim, name), len(df))


def stage_events(cfg: Config, args: argparse.Namespace) -> None:
    """interim/transcript_versions + raw links, I/B/E/S, CRSP -> processed/events, events_excluded,
    and the attrition log outputs/validation/events_log.md."""
    from linguistic_alpha.events.build import build_events, write_log

    raw = {name: read_table(cfg.paths.raw, name) for name in
           ("ciq_wrds_gvkey", "crsp_ccmxpf_lnkhist", "wrdsapps_ibcrsphist", "crsp_msp500list_v2",
            "comp_co_hgic", "ibes_actu_epsus")}
    raw["crsp_dsf_v2"] = read_table(cfg.paths.raw, "crsp_dsf_v2",
                                    columns=["permno", "dlycaldt", "dlyret", "dlycap"])
    versions = read_table(cfg.paths.interim, "transcript_versions")
    events, excluded, log = build_events(versions, raw, cfg.raw)
    for name, df in (("events", events), ("events_excluded", excluded)):
        path = write_table(df, cfg.paths.processed, name)
        print(f"wrote {path.relative_to(cfg.paths.processed.parent.parent)}: {len(df):,} rows")
    out = write_log(REPO_ROOT / "outputs" / "validation" / "events_log.md", events, excluded, log,
                    cfg.raw)
    print(f"wrote {out.relative_to(REPO_ROOT)}")


def stage_targets(cfg: Config, args: argparse.Namespace) -> None:
    """processed/events + CRSP daily (crsp_dsf_v2, crsp_dsp500_v2, crsp_stkdelists) ->
    processed/targets (schemas.TARGETS plus coverage, market-model and delisting columns)."""
    from linguistic_alpha import schemas
    from linguistic_alpha.targets.car import build_targets

    tcfg = cfg.raw["targets"]
    events = read_table(cfg.paths.processed, "events", columns=["keydevid", "permno", "day0"])
    s = cfg.raw["sample"]
    events = events[(events["day0"] >= s["start"]) & (events["day0"] <= s["end"])]
    events = events.reset_index(drop=True)
    dsf = read_table_isin(cfg.paths.raw, "crsp_dsf_v2", "permno", events["permno"].unique(),
                          columns=["permno", "dlycaldt", "dlyret"])
    if tcfg.get("benchmark") == "vwmkt":
        bench = read_table(cfg.paths.raw, "crsp_vwmkt_daily")
    else:
        bench = read_table(cfg.paths.raw, "crsp_dsp500_v2")
    try:
        delists = read_table(cfg.paths.raw, "crsp_stkdelists", columns=["permno", "delistingdt"])
    except FileNotFoundError:
        delists = None
    out = build_targets(events, dsf, bench, delists, tcfg)
    schemas.validate(out, schemas.TARGETS, "targets", key="keydevid")
    path = write_table(out, cfg.paths.processed, "targets")
    print(f"wrote {path.relative_to(cfg.paths.processed.parent.parent)}: {len(out):,} rows")
    for c in tcfg["car_windows"]:
        print(f"  {c}: missing {out[c].isna().mean():.2%}")


def stage_controls(cfg: Config, args: argparse.Namespace) -> None:
    """processed/events + interim/transcript_calls + CRSP, Compustat, I/B/E/S -> processed/controls
    (schemas.CONTROLS + sue_ts + release metrics with flags; raw, not standardised)."""
    from linguistic_alpha.controls.build import build_controls

    raw, s = cfg.paths.raw, cfg.raw["sample"]
    events = read_table(cfg.paths.processed, "events")
    events = events[(events["day0"] >= s["start"]) & (events["day0"] <= s["end"])]
    events = events.reset_index(drop=True)
    dsf = read_table_isin(raw, "crsp_dsf_v2", "permno", events["permno"].unique(),
                          columns=["permno", "permco", "dlycaldt", "dlyret", "dlyprc", "dlycap"])
    # other share classes of the same firms, for the firm market cap
    permcos = dsf["permco"].dropna().unique()
    extra = read_table_isin(raw, "crsp_dsf_v2", "permco", permcos,
                            columns=["permno", "permco", "dlycaldt", "dlyret", "dlyprc", "dlycap"])
    dsf = pd.concat([dsf, extra]).drop_duplicates(["permno", "dlycaldt"])
    tables = {name: read_table(raw, name) for name in
              ("crsp_dsp500_v2", "comp_fundq", "ibes_actu_epsus", "ibes_statsumu_epsus",
               "ibes_act_xepsus", "ibes_det_guidance", "ibes_adj")}
    tables["ibes_statsum_xepsus"] = read_table(
        raw, "ibes_statsum_xepsus", columns=["ticker", "statpers", "measure", "fpi", "fpedats",
                                              "medest"])
    calls = read_table(cfg.paths.interim, "transcript_calls", columns=["keydevid", "version_final"])
    out, report = build_controls(events, dsf, tables, calls, cfg.raw)
    path = write_table(out, cfg.paths.processed, "controls")
    print(f"wrote {path.relative_to(cfg.paths.processed.parent.parent)}: {len(out):,} rows")
    log = REPO_ROOT / "outputs" / "validation" / "controls_log.md"
    log.write_text(report)
    print(f"wrote {log.relative_to(REPO_ROOT)}")
    print(report)


def _read_any(path):
    from pathlib import Path

    from linguistic_alpha.config import _resolve

    p = _resolve(str(path)) if not isinstance(path, Path) else path
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def stage_finbert(cfg: Config, args: argparse.Namespace) -> None:
    """processed/events (selected transcriptids) + interim/call_sections -> one table per FinBERT
    checkpoint (``features.finbert.checkpoints``): processed/finbert_scores_<name> and
    outputs/validation/finbert_log_<name>.md. Resumable: scores are cached in
    interim/finbert_cache_<name>.

    ``--checkpoint NAME``: one checkpoint (default: every one). ``--limit N``: benchmark.
    ``--export-colab ZIP``: calls + one settings file per checkpoint for a GPU run.
    ``--import-cache PATH``: install a cache scored elsewhere (its checkpoint is read from its
    manifest), then write that checkpoint's table."""
    import json

    from linguistic_alpha.features.finbert import (checkpoint_of, checkpoints, export_colab,
                                                   import_cache, peek_manifest, report,
                                                   score_calls, settings)

    events = read_table(cfg.paths.processed, "events",
                        columns=["keydevid", "transcriptid", "companyname", "day0"])
    sec = read_table(cfg.paths.interim, "call_sections",
                     columns=["transcriptid", "prepared_text", "answer_text"])
    calls = events[["transcriptid", "companyname"]].drop_duplicates("transcriptid") \
        .merge(sec, on="transcriptid", how="left")
    missing = calls["prepared_text"].isna() & calls["answer_text"].isna()
    if missing.any():
        print(f"{int(missing.sum())} events have no call sections; their tone stays missing")
    calls = calls[~missing].sort_values("transcriptid").reset_index(drop=True)
    if args.limit:
        calls = calls.head(args.limit)
    names = [args.checkpoint] if args.checkpoint else list(checkpoints(cfg.raw))
    if args.export_colab:
        info = export_colab(calls, [settings(cfg.raw, n) for n in names],
                            Path(args.export_colab))
        print(f"wrote {info['zip']}: {info['calls']:,} calls, {info['mb']} MB, checkpoints "
              f"{', '.join(names)}. Upload it (or its unzipped folder) to Google Drive and run "
              "notebooks/finbert_colab.ipynb on a GPU runtime.")
        return
    if args.import_cache:
        names = [checkpoint_of(peek_manifest(Path(args.import_cache)), cfg.raw)]
        s = settings(cfg.raw, names[0])
        info = import_cache(Path(args.import_cache), s, cfg.paths.interim / f"finbert_cache_{names[0]}")
        print(f"imported {info['shards']} shards for checkpoint {names[0]} ({s['model']})"
              + (f"; previous cache moved to {info['replaced']}" if info["replaced"] else ""))
    text_src = (cfg.raw["features"].get("build") or {}).get("text_source")
    text = _read_any(text_src)[["transcriptid", "TONE_P", "TONE_Q"]] if text_src else None
    for name in names:
        s = settings(cfg.raw, name)
        cache_dir = cfg.paths.interim / f"finbert_cache_{name}"
        print(f"checkpoint {name}: {s['model']} @ {s['revision'][:8]}")
        run = score_calls(calls, s, cache_dir)
        if args.limit:
            print(f"benchmark: {run.n_scored} calls, {run.sentences:,} sentences in "
                  f"{run.seconds:.0f} s ({run.sentences / max(run.seconds, 1e-9):,.0f} sent/s); "
                  f"cached in {cache_dir.name}, no table written")
            continue
        path = write_table(run.table, cfg.paths.processed, f"finbert_scores_{name}")
        print(f"wrote {path.relative_to(cfg.paths.processed.parent.parent)}: {len(run.table):,} rows")
        meta_path = cache_dir / "run_meta.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else None
        log = REPO_ROOT / "outputs" / "validation" / f"finbert_log_{name}.md"
        log.write_text(report(run.table, events, text, s, run, meta))
        print(f"wrote {log.relative_to(REPO_ROOT)}")


def stage_features(cfg: Config, args: argparse.Namespace) -> None:
    """Text measures (``features.build.text_source``) + processed/events + processed/controls ->
    processed/features_{communication_state,interaction_quality,consistency,interactions},
    processed/controls_std, processed/features_raw and outputs/validation/features_log.md."""
    from linguistic_alpha.features.build import build_features

    fcfg = cfg.raw["features"]["build"]
    events = read_table(cfg.paths.processed, "events", columns=["keydevid", "transcriptid", "day0"])
    controls = read_table(cfg.paths.processed, "controls")
    text = _read_any(fcfg["text_source"])
    from linguistic_alpha.config import _resolve

    finbert = {}
    for name, src in (fcfg.get("finbert_sources") or {}).items():
        if _resolve(str(src)).exists():
            finbert[name] = _read_any(src)
        else:
            print(f"FinBERT leg {name}: {src} not found, skipped (run la finbert)")
    t = build_features(events, text, controls, cfg.raw, finbert=finbert)
    out = {**{f"features_{k}": v for k, v in t.families.items()},
           "features_interactions": t.interactions, "controls_std": t.controls,
           "features_raw": t.raw, **{f"features_finbert_{k}": v for k, v in t.finbert.items()}}
    for name, df in out.items():
        path = write_table(df, cfg.paths.processed, name)
        print(f"wrote {path.relative_to(cfg.paths.processed.parent.parent)}: {len(df):,} rows")
    log = REPO_ROOT / "outputs" / "validation" / "features_log.md"
    log.write_text(t.report)
    print(f"wrote {log.relative_to(REPO_ROOT)}")


def _finbert_tables(proc) -> dict[str, pd.DataFrame]:
    """processed/features_finbert_<checkpoint> tables written by la features (FinBERT legs)."""
    return {f.stem[len("features_finbert_"):]: pd.read_parquet(f)
            for f in sorted(proc.glob("features_finbert_*.parquet"))}


def stage_select(cfg: Config, args: argparse.Namespace) -> None:
    """processed/{events,targets,controls_std,features_*} -> processed/selection (one row per
    window x target x feature, with the filter statistics and ``reason``) and
    outputs/validation/selection_log.md. Build period only; the holdout is never read."""
    from linguistic_alpha.models.selection import build_panel, run_selection, settings

    proc = cfg.paths.processed
    s = settings(cfg.raw)
    events = read_table(proc, "events", columns=["keydevid", "day0", s["industry"]])
    targets = read_table(proc, "targets")
    controls = read_table(proc, "controls_std")
    feats = [read_table(proc, f"features_{k}") for k in
             ("communication_state", "interaction_quality", "consistency", "interactions")]
    panel = build_panel(events, targets, controls, feats, cfg.raw, finbert=_finbert_tables(proc))
    sessions = pd.DatetimeIndex(pd.to_datetime(
        read_table(cfg.paths.raw, "crsp_dsp500_v2", columns=["caldt"])["caldt"]))
    sel = run_selection(panel, cfg.raw, sessions=sessions)
    path = write_table(sel.table, proc, "selection")
    print(f"wrote {path.relative_to(proc.parent.parent)}: {len(sel.table):,} rows")
    log = REPO_ROOT / "outputs" / "validation" / "selection_log.md"
    log.write_text(sel.report)
    print(f"wrote {log.relative_to(REPO_ROOT)}")


def stage_model(cfg: Config, args: argparse.Namespace) -> None:
    """processed/{events,targets,controls_std,features_*,selection} -> processed/predictions,
    processed/coefficients, processed/model_tuning and outputs/validation/model_log.md.
    Rolling build-period windows only; the holdout is never read."""
    from linguistic_alpha.models.selection import build_panel
    from linguistic_alpha.models.walkforward import run_models, run_settings

    proc = cfg.paths.processed
    r = run_settings(cfg.raw)
    events = read_table(proc, "events", columns=["keydevid", "day0", r["industry"]])
    targets = read_table(proc, "targets")
    controls = read_table(proc, "controls_std")
    feats = [read_table(proc, f"features_{k}") for k in
             ("communication_state", "interaction_quality", "consistency", "interactions")]
    panel = build_panel(events, targets, controls, feats, cfg.raw, target_cols=r["targets"],
                        finbert=_finbert_tables(proc))
    try:
        selection = read_table(proc, "selection") if r["use_selection"] else None
    except FileNotFoundError:
        selection = None
    sessions = pd.DatetimeIndex(pd.to_datetime(
        read_table(cfg.paths.raw, "crsp_dsp500_v2", columns=["caldt"])["caldt"]))
    run = run_models(panel, cfg.raw, selection, sessions)
    for name, df in (("predictions", run.predictions), ("coefficients", run.coefficients),
                     ("model_tuning", run.tuning)):
        path = write_table(df, proc, name)
        print(f"wrote {path.relative_to(proc.parent.parent)}: {len(df):,} rows")
    log = REPO_ROOT / "outputs" / "validation" / "model_log.md"
    log.write_text(run.report)
    print(f"wrote {log.relative_to(REPO_ROOT)}")


def stage_evaluate(cfg: Config, args: argparse.Namespace) -> None:
    """processed/predictions -> processed/eval_{models,comparisons,sectors,sector_comparisons}
    and outputs/evaluation/dev_evaluation.md (gross, build-period test blocks only)."""
    from linguistic_alpha.evaluation.evaluate import run_evaluation

    proc = cfg.paths.processed
    ev = run_evaluation(read_table(proc, "predictions"), cfg.raw)
    for name, df in (("eval_models", ev.models), ("eval_comparisons", ev.comparisons),
                     ("eval_sectors", ev.sectors),
                     ("eval_sector_comparisons", ev.sector_comparisons)):
        path = write_table(df, proc, name)
        print(f"wrote {path.relative_to(proc.parent.parent)}: {len(df):,} rows")
    out = REPO_ROOT / "outputs" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_evaluation.md").write_text(ev.report)
    print(f"wrote {(out / 'dev_evaluation.md').relative_to(REPO_ROOT)}")


def stage_backtest(cfg: Config, args: argparse.Namespace) -> None:
    """processed/predictions -> processed/backtest_{cohorts,summary} and
    outputs/evaluation/dev_backtest.md (weekly long-short, gross and on a cost grid)."""
    from linguistic_alpha.evaluation.backtest import long_short

    proc = cfg.paths.processed
    bt = long_short(read_table(proc, "predictions"), cfg.raw)
    for name, df in (("backtest_cohorts", bt.cohorts), ("backtest_summary", bt.summary)):
        path = write_table(df, proc, name)
        print(f"wrote {path.relative_to(proc.parent.parent)}: {len(df):,} rows")
    out = REPO_ROOT / "outputs" / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    (out / "dev_backtest.md").write_text(bt.report)
    print(f"wrote {(out / 'dev_backtest.md').relative_to(REPO_ROOT)}")


def _holdout_inputs(cfg: Config, holdout_rows: str):
    from linguistic_alpha.models.selection import build_panel
    from linguistic_alpha.models.walkforward import run_settings

    proc = cfg.paths.processed
    r = run_settings(cfg.raw)
    events = read_table(proc, "events", columns=["keydevid", "day0", r["industry"]])
    targets = read_table(proc, "targets")
    controls = read_table(proc, "controls_std")
    feats = [read_table(proc, f"features_{k}") for k in
             ("communication_state", "interaction_quality", "consistency", "interactions")]
    s = cfg.raw["sample"]
    events = events[(events["day0"] >= s["start"]) & (events["day0"] <= s["end"])]
    fb = _finbert_tables(proc)
    panel = build_panel(events, targets, controls, feats, cfg.raw, target_cols=r["targets"],
                        holdout_rows=holdout_rows, finbert=fb)
    sessions = pd.DatetimeIndex(pd.to_datetime(
        read_table(cfg.paths.raw, "crsp_dsp500_v2", columns=["caldt"])["caldt"]))
    return panel, (events, targets, controls, feats, r, fb), sessions


def _holdout_paths(cfg: Config):
    h = cfg.raw.get("holdout") or {}
    from linguistic_alpha.config import _resolve
    return (_resolve(h.get("frozen_spec", "outputs/frozen_spec.json")),
            _resolve(h.get("log", "outputs/holdout/holdout_log.json")))


def stage_freeze(cfg: Config, args: argparse.Namespace) -> None:
    """Freeze every model for the holdout: kept sets on the holdout split's training window
    (holdout targets masked), config and input hashes, git commit -> ``holdout.frozen_spec``."""
    import json

    from linguistic_alpha.models.holdout import freeze, git_state, read_log, table_hashes
    from linguistic_alpha.models.selection import build_panel

    spec_path, log_path = _holdout_paths(cfg)
    if read_log(log_path) and not args.force:
        raise SystemExit(f"the holdout was already scored ({log_path}); re-freezing would "
                         "void it. --force overrides and is recorded.")
    panel, (events, targets, controls, feats, r, fb), sessions = _holdout_inputs(cfg, "masked")
    build = build_panel(events, targets, controls, feats, cfg.raw, target_cols=r["targets"],
                        finbert=fb)
    spec = freeze(panel, build, cfg.raw, table_hashes(cfg.paths.processed),
                  git_state(REPO_ROOT), sessions)
    spec["forced"] = bool(args.force)
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=2, default=str))
    print(f"wrote {spec_path.relative_to(REPO_ROOT)}")
    for t, k in spec["kept_sets"].items():
        print(f"  {t}: B = {', '.join((k or {}).get('B', [])) or '(full list)'}")


def stage_holdout(cfg: Config, args: argparse.Namespace) -> None:
    """Score the holdout once with the frozen spec. Refuses if the config or the inputs changed
    since the freeze, or if the holdout was already scored; --force overrides (logged).
    Prints file paths only."""
    import json
    from datetime import datetime, timezone

    from linguistic_alpha.models.holdout import (append_log, git_state, holdout_problems,
                                                 read_log, run_holdout, table_hashes)

    spec_path, log_path = _holdout_paths(cfg)
    if not spec_path.exists():
        raise SystemExit(f"no frozen spec at {spec_path}: run la freeze first")
    spec = json.loads(spec_path.read_text())
    problems = holdout_problems(spec, cfg.raw, table_hashes(cfg.paths.processed),
                                read_log(log_path))
    if problems and not args.force:
        raise SystemExit("la holdout refused:\n  - " + "\n  - ".join(problems)
                         + "\n--force overrides and is recorded in the holdout log.")
    panel, _, sessions = _holdout_inputs(cfg, "revealed")
    res = run_holdout(panel, spec, paths=cfg.raw.get("paths"), sessions=sessions)
    proc = cfg.paths.processed
    for name, df in (("holdout_predictions", res.predictions),
                     ("holdout_coefficients", res.coefficients),
                     ("holdout_tuning", res.tuning),
                     ("holdout_eval_models", res.evaluation.models),
                     ("holdout_eval_comparisons", res.evaluation.comparisons),
                     ("holdout_eval_sectors", res.evaluation.sectors),
                     ("holdout_eval_sector_comparisons", res.evaluation.sector_comparisons),
                     ("holdout_backtest_cohorts", res.backtest.cohorts),
                     ("holdout_backtest_summary", res.backtest.summary)):
        path = write_table(df, proc, name)
        print(f"wrote {path.relative_to(proc.parent.parent)}")
    out = log_path.parent
    out.mkdir(parents=True, exist_ok=True)
    for name, text in (("holdout_report.md", res.report),
                       ("holdout_evaluation.md", res.evaluation.report),
                       ("holdout_backtest.md", res.backtest.report)):
        (out / name).write_text(text)
        print(f"wrote {(out / name).relative_to(REPO_ROOT)}")
    append_log(log_path, {"run_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                          "git": git_state(REPO_ROOT), "frozen_utc": spec["frozen_utc"],
                          "config_sha256": spec["config_sha256"], "forced": bool(args.force),
                          "overridden": problems, "primary": res.primary})
    print(f"logged the run in {log_path.relative_to(REPO_ROOT)}")


def _not_yet(stage: str):
    def run(cfg: Config, args: argparse.Namespace) -> None:
        raise NotImplementedError(f"stage '{stage}' is specified but not implemented yet; "
                                  "see docs/pipeline.md")
    return run


STAGES = {
    "pull": stage_pull,
    "transcripts": stage_transcripts,
    "events": stage_events,              # linking + universe + Day 0
    "targets": stage_targets,             # CARs + post-call volatility
    "controls": stage_controls,           # SUE, firm controls, release metrics
    "finbert": stage_finbert,             # FinBERT sentence tone per section (method 2)
    "features": stage_features,           # standardised text measures, interactions, controls
    "select": stage_select,               # five filters inside each training window
    "model": stage_model,                 # walk-forward A / B / C / C_alone x estimators
    "evaluate": stage_evaluate,           # gross IC, OOS R2, bootstrap, Clark-West, sectors
    "backtest": stage_backtest,           # weekly long-short, gross and on a cost grid
    "freeze": stage_freeze,               # frozen spec for the holdout (no holdout outcome read)
    "holdout": stage_holdout,             # once, on the frozen spec
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="la", description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", default=None)
    parser.add_argument("--legacy", action="store_true",
                        help="transcripts: read the legacy panel.xlsx instead of raw CIQ files")
    parser.add_argument("--pass", dest="pass_", choices=["parse", "select"], default="parse",
                        help="transcripts: parse (every version, before la events) or select "
                             "(one version per call, after la events)")
    parser.add_argument("--checkpoint", default=None,
                        help="finbert: one checkpoint of features.finbert.checkpoints (default: all)")
    parser.add_argument("--export-colab", default=None, metavar="ZIP",
                        help="finbert: write the calls, settings and runner to ZIP for a GPU run")
    parser.add_argument("--import-cache", default=None, metavar="PATH",
                        help="finbert: install a cache scored elsewhere (folder or .zip), then "
                             "write processed/finbert_tone")
    parser.add_argument("--limit", type=int, default=None,
                        help="finbert: score the first N calls only (benchmark, writes nothing)")
    parser.add_argument("--force", action="store_true",
                        help="freeze / holdout: override the one-run and hash checks (logged)")
    parser.add_argument("--groups", nargs="+", default=["core", "transcripts"],
                        help="pull: query groups (core, transcripts, optional)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    cfg.paths.ensure()
    STAGES[args.stage](cfg, args)


if __name__ == "__main__":
    main()
