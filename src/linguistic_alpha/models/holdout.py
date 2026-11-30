"""``la freeze`` and ``la holdout``: freeze every model on the build period, then score the
holdout (Day 0 from ``split.holdout_start``) once.

``freeze`` (no holdout outcome is read):
  * Language selection for the final fit: the five ``la select`` filters on the holdout split's
    training window (``splits.walk_forward(holdout=True)``: the ``train_quarters`` before the
    holdout, embargoed per target). Holdout events are in the panel only for their Day 0s (the
    embargo); their targets are set to NaN before anything runs (``build_panel(holdout_rows=
    "masked")``). The kept sets nest as in the walk-forward (``selection.kept_sets``).
  * The freeze-time sign-stability report (9 of 13 build years), for the record.
  * The spec (``holdout.frozen_spec``, JSON): the full config and its hash (paths excluded), the
    SHA-256 of every input table, the git commit, the kept sets, the training window and the
    pre-registered primary comparison (``holdout.primary``).

``run_holdout`` (once): refuses unless the config and the input tables hash as frozen and the
holdout log (``holdout.log``) is empty; ``--force`` overrides and is recorded in the log with
its reasons. Fits every leg x model x estimator with the frozen config and kept sets on the
frozen training window (``walkforward.fit_window``, the walk-forward's own code), predicts the
holdout, then scores it with ``la evaluate``'s and ``la backtest``'s code
(``period="holdout"``). The primary comparison is reported first; everything else is
secondary.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from linguistic_alpha.evaluation.backtest import Backtest, long_short
from linguistic_alpha.evaluation.evaluate import Evaluation, run_evaluation
from linguistic_alpha.models.selection import (candidates, freeze_stability, kept_sets,
                                               screen_window, settings)
from linguistic_alpha.models.specs import model_specs
from linguistic_alpha.models.splits import walk_forward
from linguistic_alpha.models.walkforward import fit_window, with_run_settings

INPUT_TABLES = ("events", "targets", "controls_std", "features_communication_state",
                "features_interaction_quality", "features_consistency", "features_interactions")
DEFAULT_PRIMARY = {"target": "car_2_20", "leg": "main", "base": "A", "alt": "B",
                   "estimator": "enet", "variant": "common_level"}


# ----------------------------------------------------------------------------- hashes
def config_hash(cfg: dict) -> str:
    """SHA-256 of the config without ``paths`` (machine-specific), keys sorted."""
    body = {k: v for k, v in cfg.items() if k != "paths"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def table_hashes(folder: Path, names=INPUT_TABLES) -> dict[str, str]:
    out = {}
    for n in names:
        p = folder / f"{n}.parquet"
        out[n] = file_hash(p) if p.exists() else "missing"
    return out


def git_state(repo: Path) -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


# ----------------------------------------------------------------------------- freeze
def _holdout_split(panel: pd.DataFrame, cfg: dict, target: str, sessions):
    split = list(walk_forward(panel, cfg, holdout=True, target=target, sessions=sessions))
    if len(split) != 1:
        raise ValueError("no holdout split: the panel has no events from split.holdout_start")
    return split[0]


def freeze(panel_masked: pd.DataFrame, panel_build: pd.DataFrame, cfg: dict,
           hashes: dict[str, str], git: dict | None = None,
           sessions: pd.DatetimeIndex | None = None) -> dict:
    """The frozen spec (a JSON-ready dict). ``panel_masked`` has holdout rows with NaN targets."""
    holdout = pd.Timestamp(cfg["split"]["holdout_start"])
    is_h = pd.to_datetime(panel_masked["day0"]) >= holdout
    cfg = with_run_settings(cfg)
    r = cfg["models"]["run"]
    tcols = [t for t in r["targets"] if t in panel_masked.columns]
    if panel_masked.loc[is_h, tcols].notna().any().any():
        raise ValueError("freeze must not see holdout targets: build the panel with 'masked'")
    s = settings(cfg)
    leg = cfg["controls"]["reaction_legs"][s["leg"]]
    cands = candidates(cfg)
    frozen, windows, tables = {}, {}, []
    for target in r["targets"]:
        tr, te = _holdout_split(panel_masked, cfg, target, sessions)
        train = panel_masked.loc[tr]
        train = train[train[target].notna()]
        regressors = list(model_specs(cfg, target, leg)["A"].regressors)
        tab = screen_window(train, cands, target, regressors, s).assign(window=0, target=target)
        tables.append(tab)
        frozen[target] = (kept_sets(tab, 0, target) if r["use_selection"] else None)
        windows[target] = {"train_start": train["quarter"].min(),
                           "train_end": train["quarter"].max(), "n_train": int(len(train)),
                           "holdout_start": str(holdout.date()), "n_holdout_events": int(len(te))}
    stab = freeze_stability(panel_build, cfg, cands, leg)
    h = cfg.get("holdout") or {}
    return {
        "frozen_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git": git or {}, "config_sha256": config_hash(cfg), "config": cfg,
        "input_sha256": hashes, "targets": r["targets"], "legs": r["legs"],
        "estimators": r["estimators"], "kept_sets": frozen, "training_window": windows,
        "primary": {**DEFAULT_PRIMARY, **(h.get("primary") or {})},
        "selection": pd.concat(tables).to_dict(orient="records"),
        "freeze_stability": stab.to_dict(orient="records"),
    }


def check_frozen(spec: dict, cfg: dict, hashes: dict[str, str]) -> list[str]:
    """Reasons the holdout must not run against this spec (empty list: all checks pass)."""
    problems = []
    if config_hash(with_run_settings(cfg)) != spec["config_sha256"]:
        problems.append("config changed since the freeze")
    for name, h in spec["input_sha256"].items():
        if hashes.get(name) != h:
            problems.append(f"input table {name} changed since the freeze")
    return problems


def holdout_problems(spec: dict, cfg: dict, hashes: dict[str, str], runs: list[dict]
                     ) -> list[str]:
    """Every reason ``la holdout`` refuses to run (without --force)."""
    problems = check_frozen(spec, cfg, hashes)
    if runs:
        problems.append(f"the holdout was already scored {len(runs)} time(s)")
    return problems


# ----------------------------------------------------------------------------- holdout
@dataclass
class HoldoutResult:
    predictions: pd.DataFrame
    coefficients: pd.DataFrame
    tuning: pd.DataFrame
    evaluation: Evaluation
    backtest: Backtest
    primary: dict
    report: str


def run_holdout(panel: pd.DataFrame, spec: dict, paths: dict | None = None,
                sessions: pd.DatetimeIndex | None = None) -> HoldoutResult:
    """Fit with the frozen config and kept sets, predict the holdout, score it once."""
    cfg = {**spec["config"], **({"paths": paths} if paths else {})}
    holdout = pd.Timestamp(cfg["split"]["holdout_start"])
    preds, coefs, tuning, skipped = [], [], [], set()
    for target in spec["targets"]:
        tr, te = _holdout_split(panel, cfg, target, sessions)
        assert (pd.to_datetime(panel.loc[tr, "day0"]) < holdout).all()
        assert (pd.to_datetime(panel.loc[te, "day0"]) >= holdout).all()
        p, c, t = fit_window(panel, tr, te, target, "holdout", spec["kept_sets"].get(target),
                             cfg, sessions, skipped)
        preds += p
        coefs += c
        tuning += t
    preds = pd.concat(preds, ignore_index=True)
    ev = run_evaluation(preds, cfg, period="holdout")
    bt = long_short(preds, cfg, period="holdout")
    primary = _primary(ev, spec["primary"])
    report = _report(spec, primary, ev, sorted(skipped))
    return HoldoutResult(preds, pd.concat(coefs, ignore_index=True), pd.DataFrame(tuning), ev,
                         bt, primary, report)


def _primary(ev: Evaluation, p: dict) -> dict:
    c = ev.comparisons
    sel = c
    for k in ("target", "leg", "base", "alt", "estimator", "variant"):
        if k in sel.columns:
            sel = sel[sel[k] == p[k]]
    if len(sel) != 1:
        return {**p, "found": False}
    row = sel.iloc[0]
    keep = ("n", "n_quarters", "ic_base", "ic_alt", "d_ic", "d_ic_p", "d_ic_ci_lo",
            "d_ic_ci_hi", "d_ic_t", "d_oos_r2", "d_r2_p", "cw_t", "cw_p")
    return {**p, "found": True, **{k: _py(row[k]) for k in keep if k in row}}


def _py(v):
    try:
        return v.item()
    except AttributeError:
        return v


def _report(spec: dict, primary: dict, ev: Evaluation, skipped: list[str]) -> str:
    w = spec["training_window"]
    lines = ["# la holdout: frozen models, scored once", "",
             f"Frozen {spec['frozen_utc']} at git {(spec.get('git') or {}).get('commit')}; "
             f"config {spec['config_sha256'][:12]}. Training window per target: "
             + "; ".join(f"{t}: {v['train_start']}–{v['train_end']} ({v['n_train']:,} events)"
                         for t, v in w.items()) + ".", ""]
    if skipped:
        lines += ["Skipped: " + "; ".join(skipped) + ".", ""]
    p = primary
    lines += ["## Pre-registered primary comparison", "",
              f"`{p['alt']}` − `{p['base']}`, target `{p['target']}`, leg `{p['leg']}`, "
              f"{p['estimator']}, {p['variant'].replace('_', ' ')}.", ""]
    if p.get("found"):
        lines += ["| ΔIC | 95% CI | p | t_NW | ΔOOS R² | p | CW t | CW p | quarters | n |",
                  "|---|---|---|---|---|---|---|---|---|---|",
                  f"| {p['d_ic']:.4f} | [{p['d_ic_ci_lo']:.4f}, {p['d_ic_ci_hi']:.4f}] | "
                  f"{p['d_ic_p']:.3f} | {p['d_ic_t']:.2f} | {p['d_oos_r2']:.5f} | "
                  f"{p['d_r2_p']:.3f} | {p['cw_t']:.2f} | {p['cw_p']:.3f} | {p['n_quarters']} | "
                  f"{p['n']:,} |", ""]
    else:
        lines += ["Not available (a model of the pair did not run).", ""]
    lines += ["Every other table (`holdout_evaluation.md`, `holdout_backtest.md`) is secondary.",
              ""]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- log
def read_log(path: Path) -> list[dict]:
    return json.loads(path.read_text()) if path.exists() else []


def append_log(path: Path, entry: dict) -> None:
    runs = read_log(path)
    runs.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(runs, indent=2, default=str))
