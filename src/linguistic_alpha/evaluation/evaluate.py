"""``la evaluate``: gross metrics and model comparisons on the walk-forward predictions.

Reads ``processed/predictions`` (build-period test blocks only; refuses holdout dates) and
writes ``processed/eval_models``, ``eval_comparisons``, ``eval_sectors`` (model metrics by
sector) and ``eval_sector_comparisons``, plus ``outputs/evaluation/dev_evaluation.md``.
Costs and portfolios are ``backtest`` (further work).
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from linguistic_alpha.evaluation.metrics import compare_models, model_metrics

DEFAULTS = {"bootstrap_reps": 2000, "seed": 0, "min_quarter_n": 10, "sector": "gsector",
            "sector_min_quarter_n": 10}
SECTORS = {"10": "Energy", "15": "Materials", "20": "Industrials", "25": "Cons. Discretionary",
           "30": "Cons. Staples", "35": "Health Care", "40": "Financials", "45": "Info. Tech.",
           "50": "Comm. Services", "55": "Utilities", "60": "Real Estate"}


@dataclass
class Evaluation:
    models: pd.DataFrame
    comparisons: pd.DataFrame
    sectors: pd.DataFrame
    sector_comparisons: pd.DataFrame
    report: str


def settings(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("evaluation") or {})}


def run_evaluation(preds: pd.DataFrame, cfg: dict, period: str = "build") -> Evaluation:
    s = settings(cfg)
    holdout = pd.Timestamp(cfg["split"]["holdout_start"])
    day0 = pd.to_datetime(preds["day0"])
    if period == "build" and day0.max() >= holdout:
        raise ValueError("predictions reach the holdout: la evaluate scores the build period only")
    if period == "holdout" and day0.min() < holdout:
        raise ValueError("holdout scoring got build-period predictions")
    if period not in ("build", "holdout"):
        raise ValueError(period)
    preds = preds.copy()
    preds[s["sector"]] = preds[s["sector"]].astype(str)
    if "pred_ind" in preds.columns:     # both levels: common (main) and the training industry one
        preds = pd.concat([preds.assign(variant="common_level"),
                           preds.assign(variant="industry_level", pred=preds["pred_ind"])],
                          ignore_index=True)
    n, reps, seed = s["min_quarter_n"], s["bootstrap_reps"], s["seed"]
    models = model_metrics(preds, n)
    comps = compare_models(preds, reps, seed, n)
    by = [s["sector"]]
    sectors = model_metrics(preds, s["sector_min_quarter_n"], by)
    sector_comps = compare_models(preds, reps, seed, s["sector_min_quarter_n"], by)
    ev = Evaluation(models, comps, sectors, sector_comps, "")
    ev.report = _report(ev, preds, s, period)
    return ev


def _f(v, d=4):
    return "–" if pd.isna(v) else f"{v:.{d}f}"


def _p(v):
    return "–" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")


def _report(ev: Evaluation, preds: pd.DataFrame, s: dict, period: str = "build") -> str:
    q = preds["quarter"]
    title = ("# la evaluate: development sample (build-period test blocks)" if period == "build"
             else "# la holdout: evaluation (frozen models, scored once)")
    lines = [title, "",
             f"{preds['window'].nunique()} window(s), test quarters {q.min()} to {q.max()} "
             f"({q.nunique()} quarters). Gross: no trading costs. IC = Spearman within each Day 0 "
             f"quarter (>= {s['min_quarter_n']} events), averaged over quarters; t_NW is "
             "Newey-West over the quarter series. OOS R² against a zero forecast, on raw CAR. "
             f"p-values: quarter-block bootstrap ({s['bootstrap_reps']:,} draws), two-sided; "
             "Clark-West one-sided, SE clustered by quarter. Success bar: |t| > 3 or "
             "FDR-significant. Two prediction variants: common level (fixed effects as nuisance "
             "terms) and industry level (+ the target's training industry effect). Within a "
             "sector the two rank identically, so sector tables show the common level.", ""]
    vk = ["variant"] if "variant" in ev.models.columns else []
    for k, m in ev.models.groupby(["target", "leg"] + vk, sort=False):
        tg, leg = k[0], k[1]
        var = f", {k[2].replace('_', ' ')}" if vk else ""
        lines += [f"## `{tg}`, leg `{leg}`{var}", "",
                  "| model | estimator | n | IC | IC SD | ICIR | t | t_NW | hit | pooled IC | "
                  "OOS R² |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in m.sort_values(["model", "estimator"]).iterrows():
            lines.append(f"| {r['model']} | {r['estimator']} | {r['n']:,} | {_f(r['ic_mean'])} | "
                         f"{_f(r['ic_sd'])} | {_f(r['icir'], 2)} | {_f(r['ic_t'], 2)} | "
                         f"{_f(r['ic_t_nw'], 2)} | {_f(r['ic_hit'], 2)} | "
                         f"{_f(r['pooled_ic'])} | {_f(r['oos_r2'], 5)} |")
        c = ev.comparisons
        c = c[(c["target"] == tg) & (c["leg"] == leg)]
        if vk:
            c = c[c["variant"] == k[2]]
        if len(c):
            lines += ["", "| comparison | estimator | ΔIC | 95% CI | p | t_NW | ΔOOS R² | p | "
                      "CW t | CW p |", "|---|---|---|---|---|---|---|---|---|---|"]
            for _, r in c.iterrows():
                lines.append(
                    f"| {r['alt']} − {r['base']} | {r['estimator']} | {_f(r['d_ic'])} | "
                    f"[{_f(r['d_ic_ci_lo'])}, {_f(r['d_ic_ci_hi'])}] | {_p(r['d_ic_p'])} | "
                    f"{_f(r['d_ic_t'], 2)} | {_f(r['d_oos_r2'], 5)} | {_p(r['d_r2_p'])} | "
                    f"{_f(r['cw_t'], 2)} | {_p(r['cw_p'])} |")
        lines.append("")
    sc = ev.sector_comparisons
    if len(sc):
        sec = s["sector"]
        svk = ["variant"] if "variant" in sc.columns else []
        for k, x in sc.groupby(["target", "leg", "estimator"] + svk, sort=False):
            tg, leg, est = k[:3]
            if est not in ("ols", "enet") or (svk and k[3] != "common_level"):
                continue        # within a sector both variants rank the same (one level)
            lines += [f"## By sector: `{tg}`, leg `{leg}`, {est} (pooled fits, sliced)", "",
                      "| sector | n | quarters | IC A | IC B | ΔIC (B − A) | p | q (BH) | CW p |",
                      "|---|---|---|---|---|---|---|---|---|"]
            x = x[(x["base"] == "A") & (x["alt"] == "B")]
            for _, r in x.sort_values(sec).iterrows():
                lines.append(f"| {r[sec]} {SECTORS.get(r[sec], '')} | {r['n']:,} | "
                             f"{r['n_quarters']} | {_f(r['ic_base'])} | {_f(r['ic_alt'])} | "
                             f"{_f(r['d_ic'])} | {_p(r['d_ic_p'])} | {_p(r['d_ic_q'])} | "
                             f"{_p(r['cw_p'])} |")
            lines.append("")
    return "\n".join(lines)
