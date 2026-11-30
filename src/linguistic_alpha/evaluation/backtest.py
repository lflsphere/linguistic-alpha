"""``la backtest``: weekly long-short on predicted CAR[+2,+20], gross and net of costs.

Build-period test blocks only (refuses holdout dates). Rule (docs/pipeline.md):
  * Cohorts: events grouped by the calendar week of Day 0 (weeks end Friday). Enter at the
    Day +1 close, exit at the Day +20 close, so each trade earns the event's CAR[+2,+20]
    (stock minus S&P 500 total return, compounded; raw, never winsorised).
  * Each week with at least ``min_week_events`` predicted events and a signal that is not
    constant (a lasso / enet window with no language gives L = 0: no view, no trade):
    equal-weight long the top
    ``quantile`` of the signal, short the bottom. The index legs cancel, so no hedge is needed
    and the cohort return is mean CAR(long) - mean CAR(short). Events without a realised CAR
    (delisting, short coverage) are left out.
  * Signals: ``A`` (Model A's prediction), ``B`` (Model B's), ``L`` (language only: B - A on
    the same event), and the same for C / C_alone when they exist; for every leg, estimator and
    prediction variant (common level, industry level).
  * Costs (``backtest.costs``): the sources are open, so net returns come from a grid of flat
    costs: ``bps_per_side`` per trade side (each cohort opens and closes both legs: 4 sides) and
    ``borrow_bps_annual`` on the short leg over the 19-session hold. A configured
    ``fallback_bps_per_side`` is added to the grid.
  * Statistics over cohorts: mean, SD, t (Newey-West with ``nw_lags`` = 4, since a 19-session
    hold overlaps about four later weekly cohorts), hit rate and an annualised Sharpe ratio
    mean / SD * sqrt(52), the Sharpe of a strategy that puts 1/4 of its capital in each of four
    overlapping cohorts if the overlap correlation is ignored; it is an approximation.
    Daily P&L, drawdowns, capacity and decay by day need daily returns: further work.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from linguistic_alpha.evaluation.metrics import nw_t

DEFAULTS = {"quantile": 0.2, "min_week_events": 10, "nw_lags": 4, "hold_sessions": 19,
            "bps_per_side": [0, 5, 10, 20], "borrow_bps_annual": [0, 50], "signals": "all"}
KEYS = ["target", "leg", "estimator", "variant"]


def settings(cfg: dict) -> dict:
    b = cfg.get("backtest") or {}
    s = {**DEFAULTS, **{k: v for k, v in b.items() if k in DEFAULTS}}
    fb = (b.get("costs") or {}).get("fallback_bps_per_side")
    if fb is not None and fb not in s["bps_per_side"]:
        s["bps_per_side"] = sorted([*s["bps_per_side"], fb])
    return s


def signals(preds: pd.DataFrame) -> pd.DataFrame:
    """Long frame of (keys, keydevid, signal name, value) incl. language-only ``L`` = B - A."""
    var = []
    if "pred_ind" in preds.columns:
        var = [preds.drop(columns="pred_ind").assign(variant="common_level"),
               preds.assign(pred=preds["pred_ind"]).drop(columns="pred_ind")
               .assign(variant="industry_level")]
    else:
        var = [preds.assign(variant="common_level")]
    p = pd.concat(var, ignore_index=True)
    base = ["target", "leg", "estimator", "variant", "keydevid", "day0", "y"]
    wide = p.set_index(base + ["model"])["pred"].unstack("model").reset_index()
    wide = wide[wide["y"].notna()]
    out = []
    models = [m for m in wide.columns if m in ("A", "B") or str(m).startswith("C")]
    for m in models:
        out.append(wide[base].assign(signal=m, value=wide[m]))
    if {"A", "B"} <= set(models):
        out.append(wide[base].assign(signal="L", value=wide["B"] - wide["A"]))
    for m in models:                               # FinBERT only: C_alone[@leg] - A
        if str(m).startswith("C_alone") and "A" in models:
            out.append(wide[base].assign(signal="L_finbert" + str(m)[len("C_alone"):],
                                         value=wide[m] - wide["A"]))
    return pd.concat(out, ignore_index=True).dropna(subset=["value"])


def cohorts(sig: pd.DataFrame, quantile: float = 0.2, min_n: int = 10) -> pd.DataFrame:
    """One row per keys x signal x week: long / short counts and the gross spread return."""
    d = sig.copy()
    d["week"] = pd.to_datetime(d["day0"]).dt.to_period("W-FRI").astype(str)
    g = d.groupby(KEYS + ["signal", "week"], sort=False)
    d["n_week"] = g["value"].transform("size")
    # no view: a week whose signal is constant (lasso / enet with every language coefficient 0
    # make L = B - A = 0) is not traded, rather than sorted on row order
    d["spread"] = g["value"].transform(lambda v: v.max() - v.min())
    d = d[(d["n_week"] >= min_n) & (d["spread"] > 1e-12)]
    g = d.groupby(KEYS + ["signal", "week"], sort=False)
    r = g["value"].rank(pct=True, method="first")
    d["side"] = np.where(r > 1 - quantile, 1, np.where(r <= quantile, -1, 0))
    d = d[d["side"] != 0]
    if d.empty:
        return pd.DataFrame(columns=KEYS + ["signal", "week", "ret_long", "ret_short", "n_long",
                                            "n_short", "gross"])
    out = (d.groupby(KEYS + ["signal", "week", "side"], sort=False)["y"]
           .agg(["mean", "size"]).unstack("side"))
    out.columns = [f"{a}_{'long' if b == 1 else 'short'}" for a, b in out.columns]
    out = out.reset_index().rename(columns={"size_long": "n_long", "size_short": "n_short",
                                            "mean_long": "ret_long", "mean_short": "ret_short"})
    out["gross"] = out["ret_long"] - out["ret_short"]
    return out.sort_values(KEYS + ["signal", "week"]).reset_index(drop=True)


def summary(coh: pd.DataFrame, s: dict) -> pd.DataFrame:
    rows = []
    for k, x in coh.groupby(KEYS + ["signal"], sort=False):
        for c in s["bps_per_side"]:
            for b in s["borrow_bps_annual"]:
                net = x["gross"] - 4 * c / 1e4 - b / 1e4 * s["hold_sessions"] / 252
                sd = net.std(ddof=1)
                rows.append({**dict(zip(KEYS + ["signal"], k)), "bps_per_side": c,
                             "borrow_bps_annual": b, "weeks": len(x),
                             "mean_bps": net.mean() * 1e4, "sd_bps": sd * 1e4,
                             "t_nw": nw_t(net.to_numpy(), s["nw_lags"]),
                             "hit": (net > 0).mean(),
                             "sharpe_ann": net.mean() / sd * np.sqrt(52) if sd > 0 else np.nan,
                             "long_bps": x["ret_long"].mean() * 1e4,
                             "short_bps": x["ret_short"].mean() * 1e4,
                             "names_per_side": (x["n_long"] + x["n_short"]).mean() / 2,
                             "breakeven_bps_per_side": x["gross"].mean() * 1e4 / 4})
    return pd.DataFrame(rows)


@dataclass
class Backtest:
    cohorts: pd.DataFrame
    summary: pd.DataFrame
    report: str


def long_short(preds: pd.DataFrame, cfg: dict, period: str = "build") -> Backtest:
    s = settings(cfg)
    holdout = pd.Timestamp(cfg["split"]["holdout_start"])
    day0 = pd.to_datetime(preds["day0"])
    if period == "build" and day0.max() >= holdout:
        raise ValueError("predictions reach the holdout: la backtest runs on the build period only")
    if period == "holdout" and day0.min() < holdout:
        raise ValueError("holdout scoring got build-period predictions")
    if period not in ("build", "holdout"):
        raise ValueError(period)
    coh = cohorts(signals(preds), s["quantile"], s["min_week_events"])
    summ = summary(coh, s)
    return Backtest(coh, summ, _report(coh, summ, s, period))


def _f(v, d=1):
    return "–" if pd.isna(v) else f"{v:.{d}f}"


def _report(coh: pd.DataFrame, summ: pd.DataFrame, s: dict, period: str = "build") -> str:
    q = int(round(s["quantile"] * 100))
    title = ("# la backtest: development sample (build-period test blocks)" if period == "build"
             else "# la holdout: backtest (frozen models, scored once)")
    lines = [title, "",
             f"Weekly cohorts by Day 0 (weeks to Friday) with >= {s['min_week_events']} events: "
             f"long the top {q}%, short the bottom {q}% of the signal, equal weight, enter Day +1 "
             f"close, exit Day +20 close (CAR[+2,+20], raw). {coh['week'].nunique()} weeks "
             f"({coh['week'].min()} to {coh['week'].max()}). Returns per cohort in bps; "
             f"t: Newey-West, {s['nw_lags']} lags; Sharpe ≈ mean / SD × √52. Signals: A, B, "
             "L = B − A (language only). Costs are a grid (sources open): bps per side × 4 "
             "sides per cohort, borrow on the short leg over 19 sessions.", ""]
    legs = sorted(summ["leg"].unique(), key=lambda v: (v != "main", v))
    summ = summ.assign(_leg=summ["leg"].map({v: i for i, v in enumerate(legs)})) \
        .sort_values(["target", "_leg", "variant"]).drop(columns="_leg")
    zero = summ[(summ["bps_per_side"] == 0) & (summ["borrow_bps_annual"] == 0)]
    for (tg, leg, var), x in zero.groupby(["target", "leg", "variant"], sort=False):
        lines += [f"## Gross: `{tg}`, leg `{leg}`, {var.replace('_', ' ')}", "",
                  "| signal | estimator | weeks | names/side | mean | SD | t_NW | hit | Sharpe | "
                  "long | short | break-even bps/side |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        x = x[~((x["signal"] == "A") & (x["estimator"] != "ols"))]   # A is the same fit
        for _, r in x.sort_values(["signal", "estimator"]).iterrows():
            lines.append(f"| {r['signal']} | {r['estimator']} | {r['weeks']} | "
                         f"{_f(r['names_per_side'])} | {_f(r['mean_bps'])} | {_f(r['sd_bps'])} | "
                         f"{_f(r['t_nw'], 2)} | {_f(r['hit'], 2)} | {_f(r['sharpe_ann'], 2)} | "
                         f"{_f(r['long_bps'])} | {_f(r['short_bps'])} | "
                         f"{_f(r['breakeven_bps_per_side'])} |")
        lines.append("")
    main = summ[(summ["leg"] == legs[0]) & (summ["variant"] == "common_level")
                & (summ["estimator"] == "enet")]
    if len(main):
        lines += [f"## Net of costs: leg `{main['leg'].iloc[0]}`, enet, common level", "",
                  "| signal | bps/side | borrow bps/yr | mean | t_NW | Sharpe |",
                  "|---|---|---|---|---|---|"]
        for _, r in main.sort_values(["signal", "bps_per_side", "borrow_bps_annual"]).iterrows():
            lines.append(f"| {r['signal']} | {r['bps_per_side']:g} | {r['borrow_bps_annual']:g} "
                         f"| {_f(r['mean_bps'])} | {_f(r['t_nw'], 2)} | "
                         f"{_f(r['sharpe_ann'], 2)} |")
        lines.append("")
    return "\n".join(lines)
