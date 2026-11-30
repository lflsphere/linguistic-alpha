"""Gross prediction quality (``la evaluate``), on the walk-forward test blocks of the build period.

Everything is computed within one target x leg x estimator, on events with a realised target.
  * Information coefficient: Spearman(pred, realised CAR) within each Day 0 quarter (at least
    ``min_quarter_n`` events), then the mean over quarters, its SD, ICIR, t (plain and
    Newey-West over the quarter series) and the share of positive quarters. ``pooled_ic`` ranks
    all test events at once.
  * OOS R^2 against a zero forecast (CAR is an abnormal return, so zero is the natural
    benchmark): 1 - SSE / sum(y^2), on raw (unwinsorised) test targets.
  * Comparisons (``specs.COMPARISONS``): alt minus base on the same events. Delta IC = mean over
    quarters of IC(alt) - IC(base); Delta R^2 = (SSE_base - SSE_alt) / sum(y^2). p-values from a
    quarter-block bootstrap (whole quarters resampled with replacement, which keeps the
    within-quarter dependence of overlapping CAR windows), two-sided. Clark-West (2007) for
    nested pairs only, one-sided (H1: the larger model forecasts better), with a standard error
    clustered by quarter.
  * Variants: with a ``variant`` column (``la evaluate`` stacks ``pred`` as ``common_level`` and
    ``pred_ind`` as ``industry_level``) every result is computed per variant.
  * Sector slices: the pooled predictions cut by point-in-time GICS sector, no refits; BH
    q-values across sectors for the Delta IC p-values. The success bar (docs/pipeline.md):
    |t| > 3 or FDR-significant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from linguistic_alpha.models.specs import COMPARISONS

KEYS = ["target", "leg", "estimator"]


def _keys(preds: pd.DataFrame) -> list[str]:
    """Grouping keys; ``variant`` (common vs. industry level) when the frame has one."""
    return KEYS + (["variant"] if "variant" in preds.columns else [])


def spearman(a, b, min_n: int = 5) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < min_n or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return np.nan
    return float(stats.spearmanr(a[m], b[m]).statistic)


def information_coefficient(pred: pd.Series, actual: pd.Series, period: pd.Series,
                            min_n: int = 10) -> pd.Series:
    """Spearman IC per period."""
    d = pd.DataFrame({"p": np.asarray(pred, float), "y": np.asarray(actual, float),
                      "g": np.asarray(period)})
    return pd.Series({g: spearman(x["p"], x["y"], min_n) for g, x in d.groupby("g")}, dtype=float)


def nw_t(x: np.ndarray, lags: int | None = None) -> float:
    """t-stat of a mean with a Newey-West (Bartlett) standard error."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return np.nan
    lags = int(np.floor(4 * (n / 100) ** (2 / 9))) if lags is None else lags
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        s += 2 * (1 - k / (lags + 1)) * (e[k:] @ e[:-k]) / n
    return float(x.mean() / np.sqrt(s / n)) if s > 0 else np.nan


def ic_stats(ic: pd.Series) -> dict:
    s = pd.Series(ic, dtype=float).dropna()
    n = len(s)
    sd = s.std(ddof=1) if n > 1 else np.nan
    ok = n > 1 and sd > 0
    return {"ic_mean": s.mean() if n else np.nan, "ic_sd": sd,
            "icir": s.mean() / sd if ok else np.nan,
            "ic_t": s.mean() / (sd / np.sqrt(n)) if ok else np.nan,
            "ic_t_nw": nw_t(s.to_numpy()), "ic_hit": (s > 0).mean() if n else np.nan,
            "n_quarters": n}


def oos_r2(y, f) -> float:
    y, f = np.asarray(y, float), np.asarray(f, float)
    m = np.isfinite(y) & np.isfinite(f)
    den = (y[m] ** 2).sum()
    return float(1 - ((y[m] - f[m]) ** 2).sum() / den) if den > 0 else np.nan


def model_metrics(preds: pd.DataFrame, min_n: int = 10, by: list[str] | None = None
                  ) -> pd.DataFrame:
    """One row per target x leg x estimator x model (x ``by``)."""
    keys = _keys(preds) + ["model"] + (by or [])
    rows = []
    for k, g in preds[preds["y"].notna()].groupby(keys, sort=False):
        ic = information_coefficient(g["pred"], g["y"], g["quarter"], min_n)
        rows.append({**dict(zip(keys, k)), "n": len(g), "pooled_ic": spearman(g["pred"], g["y"]),
                     **ic_stats(ic), "oos_r2": oos_r2(g["y"], g["pred"]),
                     "rmse": float(np.sqrt(((g["y"] - g["pred"]) ** 2).mean()))})
    return pd.DataFrame(rows)


def _pair_frame(g: pd.DataFrame, base: str, alt: str) -> pd.DataFrame:
    a = g[g["model"] == base].set_index("keydevid")
    b = g[g["model"] == alt].set_index("keydevid")
    idx = a.index.intersection(b.index)
    d = a.loc[idx, ["quarter", "y", "pred"]].rename(columns={"pred": "f_base"})
    d["f_alt"] = b.loc[idx, "pred"]
    return d[d["y"].notna() & d["f_base"].notna() & d["f_alt"].notna()]


def compare_pair(d: pd.DataFrame, nested: bool, reps: int = 2000, seed: int = 0,
                 min_n: int = 10) -> dict:
    """Delta IC / Delta R^2 with quarter-block bootstrap p-values, Clark-West if nested."""
    y, fa, fb = (d[c].to_numpy(float) for c in ("y", "f_base", "f_alt"))
    q = d["quarter"].to_numpy()
    codes, quarters = pd.factorize(q)
    nq = len(quarters)
    ic_a = information_coefficient(fa, y, q, min_n).reindex(quarters).to_numpy()
    ic_b = information_coefficient(fb, y, q, min_n).reindex(quarters).to_numpy()
    dic = ic_b - ic_a
    ok = np.isfinite(dic)
    sse_a = np.bincount(codes, (y - fa) ** 2, nq)
    sse_b = np.bincount(codes, (y - fb) ** 2, nq)
    sst = np.bincount(codes, y ** 2, nq)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(nq, np.full(nq, 1 / nq), size=reps).astype(float)
    b_dic = (w[:, ok] @ dic[ok]) / w[:, ok].sum(axis=1)
    b_dr2 = (w @ (sse_a - sse_b)) / (w @ sst)
    out = {"n": len(d), "n_quarters": int(ok.sum()), "ic_base": np.nanmean(ic_a),
           "ic_alt": np.nanmean(ic_b), "d_ic": dic[ok].mean() if ok.any() else np.nan,
           "d_ic_p": _boot_p(b_dic), "d_ic_ci_lo": np.nanquantile(b_dic, 0.025),
           "d_ic_ci_hi": np.nanquantile(b_dic, 0.975),
           "d_ic_t": nw_t(dic[ok]),
           "d_oos_r2": (sse_a.sum() - sse_b.sum()) / sst.sum(), "d_r2_p": _boot_p(b_dr2),
           "cw_t": np.nan, "cw_p": np.nan}
    if nested:
        out["cw_t"], out["cw_p"] = clark_west(y, fa, fb, codes)
    return out


def _boot_p(draws: np.ndarray) -> float:
    d = draws[np.isfinite(draws)]
    return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan


def clark_west(y, f_small, f_big, clusters) -> tuple[float, float]:
    """Clark-West MSPE-adjusted t (one-sided), SE clustered by ``clusters``."""
    adj = (y - f_small) ** 2 - ((y - f_big) ** 2 - (f_small - f_big) ** 2)
    n = len(adj)
    e = adj - adj.mean()
    s = np.bincount(clusters, e)
    g = len(s)
    var = (s ** 2).sum() / n ** 2 * g / max(g - 1, 1)
    if var <= 0:
        return np.nan, np.nan
    t = adj.mean() / np.sqrt(var)
    return float(t), float(stats.norm.sf(t))


def compare_models(preds: pd.DataFrame, reps: int = 2000, seed: int = 0, min_n: int = 10,
                   by: list[str] | None = None) -> pd.DataFrame:
    """Every pair in ``specs.COMPARISONS`` whose two models are both in ``preds``."""
    base_keys = _keys(preds)
    keys = base_keys + (by or [])
    rows = []
    for k, g in preds.groupby(keys, sort=False):
        have = set(g["model"])
        for base, alt, nested in COMPARISONS:
            if {base, alt} <= have:
                d = _pair_frame(g, base, alt)
                if len(d) < 2 * min_n:
                    continue
                rows.append({**dict(zip(keys, k)), "base": base, "alt": alt, "nested": nested,
                             **compare_pair(d, nested, reps, seed, min_n)})
    out = pd.DataFrame(rows)
    if by and len(out):
        out["d_ic_q"] = out.groupby(base_keys + ["base", "alt"])["d_ic_p"].transform(_bh)
    return out


def _bh(p: pd.Series) -> pd.Series:
    v = p.dropna()
    out = pd.Series(np.nan, index=p.index)
    if v.empty:
        return out
    o = v.sort_values()
    n = len(o)
    q = np.minimum.accumulate((o.to_numpy() * n / np.arange(1, n + 1))[::-1])[::-1]
    out.loc[o.index] = np.minimum(q, 1)
    return out
