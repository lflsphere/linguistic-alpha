"""``la model``: walk-forward predictions for every target x leg x window x model x estimator.

For each rolling window of ``splits.walk_forward`` (build period only, embargoed per target):
  1. ``tone_resid`` / ``finbert_tone_resid`` are fitted on the training rows (``add_resid_terms``).
  2. Each model's language block is the spec's list (``specs.model_specs``) cut to the features
     ``la select`` kept in the same window (``selection.kept_sets``, matched on the test block),
     so C nests B. Without a selection row for the target the whole list is used.
     A model whose language columns do not exist yet (C, C_alone before FinBERT) is skipped.
  3. Every estimator in ``models.estimators.primary`` is fitted (``regression.fit_predict``),
     penalties chosen on ``splits.inner_cv`` folds inside the window.
Model A has no language block, so it is the same OLS fit under every estimator; it is written
once per estimator so every comparison pairs rows of the same estimator.

Outputs: predictions (keydevid x target x leg x model x estimator, with the window, Day 0,
quarter, industry and the realised target ``y``; ``pred`` with one common level, ``pred_ind`` =
``pred`` + ``ind_level``, the target's training industry effect), coefficients and tuning
tables, and a log.
Evaluation (IC, OOS R^2, Clark-West) is ``la evaluate``; the holdout is ``la holdout``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from linguistic_alpha.models.regression import add_resid_terms, fit_predict
from linguistic_alpha.models.selection import kept_sets
from linguistic_alpha.models.specs import ModelSpec, model_specs
from linguistic_alpha.models.splits import inner_cv, walk_forward

MODELS = ("A", "B", "C", "C_alone")


def run_settings(cfg: dict) -> dict:
    sel = cfg.get("selection") or {}
    r = {"targets": ["car_2_20"], "legs": list(cfg["controls"]["reaction_legs"]),
         "estimators": list(cfg["models"]["estimators"]["primary"]), "use_selection": True,
         "industry": sel.get("industry", "gsector"),
         "fill_zero": sel.get("fill_zero", ["d_tone", "d_uncertainty", "d_evasiveness"]),
         "target_winsor": [0.01, 0.99], "n_alphas": 30, "enet_l1_ratios": [0.1, 0.5, 0.9]}
    return {**r, **(cfg["models"].get("run") or {})}


@dataclass
class ModelRun:
    predictions: pd.DataFrame
    coefficients: pd.DataFrame
    tuning: pd.DataFrame
    skipped: list[str]
    report: str


def _language(spec: ModelSpec, a_cols: list[str], kept: list[str] | None) -> list[str]:
    lang = [c for c in spec.regressors if c not in a_cols]
    return lang if kept is None else [c for c in lang if c in kept]


def fit_window(panel: pd.DataFrame, tr: pd.Index, te: pd.Index, target: str, window,
               kept: dict[str, list[str]] | None, cfg: dict,
               sessions: pd.DatetimeIndex | None = None, skipped: set | None = None
               ) -> tuple[list, list, list]:
    """Fit every leg x model x estimator on training rows ``tr`` and predict rows ``te``.

    ``kept``: language kept per model (``selection.kept_sets``), or None for the full lists.
    Shared by the walk-forward (``run_models``) and the single holdout fit (``la holdout``)."""
    r = cfg["models"]["run"]
    skipped = set() if skipped is None else skipped
    release = list(cfg["controls"].get("release_metrics", ()))
    train = panel.loc[tr]
    train = train[train[target].notna()]
    test = panel.loc[te]
    train, test = add_resid_terms(train, test, release)
    folds = [(a[train.loc[a, target].notna().to_numpy()], v)
             for a, v in inner_cv(panel, train.index, cfg, target, sessions)]
    preds, coefs, tuning = [], [], []
    for leg in r["legs"]:
        reaction = cfg["controls"]["reaction_legs"][leg]
        specs = model_specs(cfg, target, reaction)
        a_cols = list(specs["A"].regressors)
        for m in MODELS:
            spec = specs[m]
            if m in ("C", "C_alone") and not any(
                    c in panel.columns for c in cfg["models"]["measures"]["finbert"]):
                skipped.add(f"{m}: FinBERT columns not available")
                continue
            lang = _language(spec, a_cols, kept[m] if kept else None) if m != "A" else []
            lang = [c for c in lang if c in train.columns]
            spec_w = ModelSpec(m, target, tuple(a_cols + lang), spec.fixed_effects)
            for est in r["estimators"]:
                p, coef, info, off = fit_predict(train, test, spec_w, a_cols, est, cfg, folds,
                                                 with_industry_level=True)
                key = {"target": target, "leg": leg, "model": m, "estimator": est,
                       "window": window}
                preds.append(pd.DataFrame({
                    "keydevid": test["keydevid"].to_numpy(), **key,
                    "day0": test["day0"].to_numpy(), "quarter": test["quarter"].to_numpy(),
                    r["industry"]: test[r["industry"]].to_numpy(),
                    "y": test[target].to_numpy(), "pred": p, "pred_ind": p + off,
                    "ind_level": off}))
                coefs.append(coef.rename("coef").rename_axis("feature").reset_index()
                             .assign(**key))
                tuning.append({**key, "train_start": train["quarter"].min(),
                               "train_end": train["quarter"].max(),
                               "test_start": test["quarter"].min(),
                               "test_end": test["quarter"].max(), "n_test": len(test),
                               "language": ",".join(lang), **info})
    return preds, coefs, tuning


def with_run_settings(cfg: dict) -> dict:
    return {**cfg, "models": {**cfg["models"], "run": run_settings(cfg)}}


def run_models(panel: pd.DataFrame, cfg: dict, selection: pd.DataFrame | None = None,
               sessions: pd.DatetimeIndex | None = None) -> ModelRun:
    cfg = with_run_settings(cfg)
    r = cfg["models"]["run"]
    holdout = pd.Timestamp(cfg["split"]["holdout_start"])
    assert pd.to_datetime(panel["day0"]).max() < holdout, "panel must stop before the holdout"
    preds, coefs, tuning, skipped = [], [], [], set()
    for target in r["targets"]:
        sel_t = None
        if r["use_selection"] and selection is not None and (selection["target"] == target).any():
            sel_t = selection[selection["target"] == target]
        elif r["use_selection"]:
            skipped.add(f"{target}: no selection rows, full measure lists used")
        for w, (tr, te) in enumerate(walk_forward(panel, cfg, target=target, sessions=sessions)):
            kept = None
            if sel_t is not None:
                test_start = panel.loc[te, "quarter"].min()
                sw = sel_t.loc[sel_t["test_start"] == test_start, "window"].unique()
                if len(sw) == 1:
                    kept = kept_sets(sel_t, int(sw[0]), target)
                else:
                    skipped.add(f"{target} window {w}: no matching selection window")
            p, c, t = fit_window(panel, tr, te, target, w, kept, cfg, sessions, skipped)
            preds += p
            coefs += c
            tuning += t
    out = ModelRun(pd.concat(preds, ignore_index=True), pd.concat(coefs, ignore_index=True),
                   pd.DataFrame(tuning), sorted(skipped), "")
    out.report = _report(out, r)
    return out


def _report(run: ModelRun, r: dict) -> str:
    t, p = run.tuning, run.predictions
    lines = ["# la model log", "",
             f"Build period only, {t['window'].nunique()} rolling windows "
             f"({t['train_start'].min()} to {t['test_end'].max()}); targets "
             f"{', '.join(r['targets'])}; legs {', '.join(r['legs'])}; estimators "
             f"{', '.join(r['estimators'])}; language from `la select` "
             f"{'on' if r['use_selection'] else 'off'}. Gross predictions only: evaluation is "
             "`la evaluate`.", ""]
    if run.skipped:
        lines += ["Skipped / notes: " + "; ".join(run.skipped) + ".", ""]
    lines += ["| target | leg | model | estimator | windows | test rows | missing pred | "
              "language cols (mean) | non-zero (mean) | all-zero windows | largest penalty | "
              "smallest penalty |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (tg, leg, m, e), x in t.groupby(["target", "leg", "model", "estimator"], sort=False):
        pr = p[(p["target"] == tg) & (p["leg"] == leg) & (p["model"] == m) & (p["estimator"] == e)]
        nz, allzero, top, low = "–", "–", "–", "–"
        if e in ("lasso", "ridge", "enet") and m != "A":
            nz = f"{x['n_nonzero'].mean():.1f}"
            top = int(x["alpha_index"].eq(0).sum())
            low = int(x["alpha_index"].eq(x["n_alphas"] - 1).sum())
            if e != "ridge":
                allzero = int(x["n_nonzero"].eq(0).sum())
        lines.append(f"| {tg} | {leg} | {m} | {e} | {len(x)} | {len(pr):,} | "
                     f"{pr['pred'].isna().mean():.2%} | {x['n_language'].mean():.1f} | {nz} | "
                     f"{allzero} | {top} | {low} |")
    lines += ["", "Largest / smallest penalty: windows whose validated penalty sits at the top of "
              "the grid (lasso / enet: every language coefficient 0, i.e. Model A) or at its "
              "bottom (1e-4 of the top: close to OLS).", ""]
    main = t[(t["leg"] == r["legs"][0]) & (t["estimator"] == "enet") & (t["model"] == "B")]
    if len(main):
        lines += [f"## Elastic net, Model B, leg `{r['legs'][0]}`: language kept per window", "",
                  "| window | test | language in | non-zero | alpha | l1_ratio |",
                  "|---|---|---|---|---|---|"]
        cf = run.coefficients
        for _, x in main.iterrows():
            c = cf[(cf["target"] == x["target"]) & (cf["leg"] == x["leg"]) & (cf["model"] == "B")
                   & (cf["estimator"] == "enet") & (cf["window"] == x["window"])]
            lang = [f for f in x["language"].split(",") if f]
            nzf = c[c["feature"].isin(lang) & c["coef"].abs().gt(0)]["feature"].tolist()
            lines.append(f"| {x['window']} | {x['test_start']}–{x['test_end']} | {len(lang)} | "
                         f"{', '.join(nzf) or '–'} | {x['alpha']:.2e} | {x['l1_ratio']:.1f} |")
    return "\n".join(lines) + "\n"
