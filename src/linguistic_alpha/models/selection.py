"""Feature selection (``la select``): five filters run inside every walk-forward training window.

Only training rows are read; test blocks and the holdout never enter a statistic. Each window
writes one row per candidate feature with the statistics of every filter it reached and the
first filter it failed (``reason``); ``kept`` is True when it passed all five.

  1. Universe: only the measures listed in ``models.measures`` are screened, in that order
     (the order is the priority for filter 3). Selection drops features, never adds them.
     Controls, release metrics and the reaction window are never filtered. ``*_resid`` terms
     are fitted in the model stage, so they pass through unscreened (``reason = model_stage``).
     A listed measure that has no column yet (FinBERT before it is run) is ``not_available``.
  2. Coverage and variance: missing share <= ``max_missing`` after the fill rules
     (``fill_zero``: history changes are 0 when there is no earlier call, as ``has_history``
     flags), the most common value covers <= ``max_top_share`` of rows, and SD > 0.
  3. Redundancy: |Spearman| > ``max_abs_spearman`` with a measure earlier in the list drops the
     later one (``redundant``, with ``redundant_with``).
  4. Signal beyond Model A (partial rank IC): the target (winsorised at the window's own
     cutoffs) and the feature are each residualised on Model A's regressors plus industry and
     quarter dummies (Frisch-Waugh), then the Spearman IC of the two residuals is taken within
     each quarter. t = mean IC / (SD / sqrt(quarters)); BH q-values across the window's
     candidates in the same group. Passes on |t| >= ``ic_t_min`` or q <= ``ic_q_max`` (a loose
     bar: post-earnings R^2 is under 1%).
  5. Sign stability and collinearity: the quarter ICs have the sign of the mean IC in at least
     ``sign_min_share`` of the window's quarters, and VIF = 1 / (1 - R^2) of the feature on
     Model A's regressors and the dummies is below ``max_vif``.

Groups are screened separately, so the kept sets nest (``kept_sets``):
  * ``dictionary`` (``measures.dictionary`` + ``measures.interactions``) -> Model B;
  * ``finbert`` (``measures.finbert`` + ``measures.finbert_interactions``), screened once per
    FinBERT checkpoint (group ``finbert@<name>``): C@<name> = B's kept set + that checkpoint's
    kept FinBERT measures, C_alone@<name> = its kept FinBERT measures and interactions.
    Screening FinBERT on its own keeps C - B = FinBERT even when it correlates with dictionary
    tone;
  * ``later`` (``measures.later``): tested one at a time in the spec, so no redundancy filter;
    reported, never added to A / B / C.
Elastic net does the final pruning in the model stage.

``freeze_stability`` is the freeze-time rule from docs/pipeline.md (same sign in at least 9 of
the 13 build years). It reads the whole build period, so it is a report for the final freeze
only and is never used to pick features inside the walk-forward.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from linguistic_alpha.models.specs import model_specs
from linguistic_alpha.models.splits import walk_forward

MODEL_STAGE = ("tone_resid", "finbert_tone_resid")
DEFAULTS = {"targets": ["car_2_20"], "leg": "main", "industry": "gsector",
            "fill_zero": ["d_tone", "d_uncertainty", "d_evasiveness"], "max_missing": 0.10,
            "max_top_share": 0.95, "max_abs_spearman": 0.8, "ic_t_min": 1.0, "ic_q_max": 0.2,
            "sign_min_share": 0.625, "max_vif": 5.0, "target_winsor": [0.01, 0.99],
            "freeze_min_years": 9}


def settings(cfg: dict) -> dict:
    return {**DEFAULTS, **(cfg.get("selection") or {})}


def candidates(cfg: dict) -> list[tuple[str, str]]:
    """(group, feature) in priority order."""
    m = cfg["models"]["measures"]
    groups = {"dictionary": list(m["dictionary"]) + list(m.get("interactions", ())),
              "finbert": list(m["finbert"]) + list(m.get("finbert_interactions", ())),
              "later": list(m.get("later", ()))}
    return [(g, f) for g, feats in groups.items() for f in feats]


def bh_qvalues(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values (NaN p-values stay NaN)."""
    out = pd.Series(np.nan, index=p.index)
    v = p.dropna()
    if v.empty:
        return out
    order = v.sort_values()
    n = len(order)
    q = order.to_numpy() * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out.loc[order.index] = np.minimum(q, 1.0)
    return out


def _design(df: pd.DataFrame, regressors: list[str], industry: str) -> np.ndarray:
    """Model A regressors (missing -> window median) + intercept + industry and quarter dummies."""
    x = df[regressors].astype(float)
    x = x.fillna(x.median()).fillna(0.0)
    dummies = pd.get_dummies(df[[industry, "quarter"]].astype(str), drop_first=True, dtype=float)
    return np.column_stack([np.ones(len(df)), x.to_numpy(), dummies.to_numpy()])


def _resid(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    tss = ((y - y.mean()) ** 2).sum()
    return r, (1 - (r ** 2).sum() / tss) if tss > 0 else np.nan


def partial_ic(df: pd.DataFrame, feature: str, target: str, regressors: list[str],
               industry: str) -> dict:
    """Per-quarter Spearman IC of feature and target, both residualised on Model A + FE."""
    sub = df[df[feature].notna() & df[target].notna()]
    if len(sub) < 30:
        return {"ic_mean": np.nan, "ic_t": np.nan, "ic_p": np.nan, "sign_share": np.nan,
                "vif": np.nan, "n_quarters": 0}
    X = _design(sub, regressors, industry)
    ry, _ = _resid(X, sub[target].to_numpy(float))
    rf, r2 = _resid(X, sub[feature].to_numpy(float))
    res = pd.DataFrame({"q": sub["quarter"].to_numpy(), "f": rf, "y": ry})
    ics = res.groupby("q").apply(
        lambda g: stats.spearmanr(g["f"], g["y"]).statistic if len(g) >= 10 and g["f"].std() > 0
        else np.nan, include_groups=False).dropna()
    n = len(ics)
    mean = ics.mean() if n else np.nan
    if n >= 2 and ics.std() > 0:
        t = mean / (ics.std(ddof=1) / np.sqrt(n))
        p = 2 * stats.t.sf(abs(t), df=n - 1)
    else:
        t = p = np.nan
    sign = (np.sign(ics) == np.sign(mean)).mean() if n and mean != 0 else np.nan
    vif = 1 / (1 - r2) if r2 < 1 else np.inf
    return {"ic_mean": mean, "ic_t": t, "ic_p": p, "sign_share": sign, "vif": vif,
            "n_quarters": n}


def screen_window(df: pd.DataFrame, cands: list[tuple[str, str]], target: str,
                  regressors: list[str], s: dict) -> pd.DataFrame:
    """Run the five filters on one training window; one row per candidate."""
    df = df.copy()
    lo, hi = df[target].quantile(s["target_winsor"])
    df[target] = df[target].clip(lo, hi)
    rows = []
    for group, f in cands:
        row = {"group": group, "feature": f, "reason": None}
        if f in MODEL_STAGE:
            rows.append({**row, "reason": "model_stage"})
            continue
        if f not in df.columns:
            rows.append({**row, "reason": "not_available"})
            continue
        x = df[f]
        top = x.value_counts(normalize=True).iloc[0] if x.notna().any() else 1.0
        row.update(missing=x.isna().mean(), top_share=top, sd=x.std())
        if (row["missing"] > s["max_missing"] or top > s["max_top_share"]
                or not row["sd"] > 0):
            row["reason"] = "coverage"
        rows.append(row)
    out = pd.DataFrame(rows)
    out["reason"] = out["reason"].astype(object)

    # 3. redundancy, within group, in list order (the later group member is dropped)
    out["redundant_with"] = None
    out["rho_max"] = np.nan
    for group in [g for g in out["group"].unique() if g == "dictionary" or g.startswith("finbert")]:
        alive = out.index[(out["group"] == group) & out["reason"].isna()]
        if len(alive) < 2:
            continue
        feats = out.loc[alive, "feature"].tolist()
        rho = df[feats].corr(method="spearman").abs()
        kept: list[str] = []
        for i, f in zip(alive, feats):
            if kept:
                r = rho.loc[f, kept]
                out.loc[i, "rho_max"] = r.max()
                if r.max() > s["max_abs_spearman"]:
                    out.loc[i, ["reason", "redundant_with"]] = ["redundant", r.idxmax()]
                    continue
            kept.append(f)

    # 4-5. partial IC, sign stability, VIF (computed for every covered feature, for diagnostics)
    industry = s["industry"]
    for col in ("ic_mean", "ic_t", "ic_p", "sign_share", "vif", "n_quarters", "ic_q"):
        out[col] = np.nan
    for i in out.index[out["reason"].isna() | out["reason"].eq("redundant")]:
        for k, v in partial_ic(df, out.loc[i, "feature"], target, regressors, industry).items():
            out.loc[i, k] = v
    for group in out["group"].unique():
        g = out.index[(out["group"] == group) & out["reason"].isna()]
        out.loc[g, "ic_q"] = bh_qvalues(out.loc[g, "ic_p"].astype(float))
    live = out["reason"].isna()
    signal = out["ic_t"].abs().ge(s["ic_t_min"]) | out["ic_q"].le(s["ic_q_max"])
    out.loc[live & ~signal, "reason"] = "partial_ic"
    live = out["reason"].isna()
    out.loc[live & ~out["sign_share"].ge(s["sign_min_share"]), "reason"] = "sign_stability"
    live = out["reason"].isna()
    out.loc[live & ~out["vif"].lt(s["max_vif"]), "reason"] = "vif"
    out["kept"] = out["reason"].isna() | out["reason"].eq("model_stage")
    out["reason"] = out["reason"].fillna("kept")
    return out


def finbert_legs(df: pd.DataFrame) -> list[str]:
    """FinBERT checkpoints in a panel: columns ``<measure>@<checkpoint>`` (``build_panel``)."""
    return sorted({c.split("@", 1)[1] for c in df.columns if "@" in c})


def leg_view(df: pd.DataFrame, leg: str | None) -> pd.DataFrame:
    """The panel as one FinBERT leg sees it: that checkpoint's columns under their canonical
    names and no other checkpoint's (``leg=None``: no FinBERT column at all)."""
    suffixed = [c for c in df.columns if "@" in c]
    out = df.drop(columns=suffixed)
    if leg is not None:
        mine = {c: c.split("@", 1)[0] for c in suffixed if c.split("@", 1)[1] == leg}
        out = out.join(df[list(mine)].rename(columns=mine))
    return out


def screen_all(train: pd.DataFrame, cands: list[tuple[str, str]], target: str,
               regressors: list[str], s: dict) -> pd.DataFrame:
    """``screen_window`` for the dictionary and later groups, and once per FinBERT leg for the
    FinBERT group (group ``finbert@<checkpoint>``); ``finbert`` rows are ``not_available`` when
    the panel has no leg."""
    base = [c for c in cands if c[0] != "finbert"]
    fb = [c for c in cands if c[0] == "finbert"]
    legs = finbert_legs(train)
    parts = [screen_window(leg_view(train, None), base + ([] if legs else fb), target,
                           regressors, s)]
    for v in legs:
        parts.append(screen_window(leg_view(train, v), [(f"finbert@{v}", f) for _, f in fb],
                                   target, regressors, s))
    return pd.concat(parts, ignore_index=True)


@dataclass
class Selection:
    table: pd.DataFrame        # one row per window x target x feature
    freeze: pd.DataFrame       # freeze-time 9-of-13-years report (never used in walk-forward)
    report: str


def build_panel(events: pd.DataFrame, targets: pd.DataFrame, controls_std: pd.DataFrame,
                features: list[pd.DataFrame], cfg: dict,
                target_cols: list[str] | None = None, holdout_rows: str = "drop",
                finbert: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """One row per keydevid. ``holdout_rows`` (Day 0 on or after ``split.holdout_start``):
    ``drop`` (every build-period stage), ``masked`` (kept with their targets set to NaN: the
    freeze needs their Day 0s for the embargo, never their outcomes) or ``revealed``
    (``la holdout`` only)."""
    if holdout_rows not in ("drop", "masked", "revealed"):
        raise ValueError(holdout_rows)
    s = settings(cfg)
    if target_cols is not None:
        s["targets"] = list(target_cols)
    holdout = pd.Timestamp(cfg["split"]["holdout_start"])
    ev = events[["keydevid", "day0", s["industry"]]].copy()
    in_holdout = pd.to_datetime(ev["day0"]) >= holdout
    if holdout_rows == "drop":
        ev = ev[~in_holdout]
    tcols = ["keydevid"] + [t for t in s["targets"] if t in targets.columns]
    panel = ev.merge(targets[tcols], on="keydevid", how="left")
    if holdout_rows == "masked":
        panel.loc[pd.to_datetime(panel["day0"]) >= holdout, tcols[1:]] = np.nan
    panel = panel.merge(controls_std.drop(columns=["transcriptid"], errors="ignore"),
                        on="keydevid", how="left")
    for f in features:
        f = f.drop(columns=[c for c in ("transcriptid", "quarter") if c in f.columns])
        panel = panel.merge(f, on="keydevid", how="left")
    for name, f in (finbert or {}).items():      # FinBERT legs: <measure>@<checkpoint>
        f = f.drop(columns=[c for c in ("transcriptid", "quarter") if c in f.columns])
        panel = panel.merge(f.rename(columns={c: f"{c}@{name}" for c in f.columns
                                              if c != "keydevid"}), on="keydevid", how="left")
    panel["quarter"] = pd.to_datetime(panel["day0"]).dt.to_period("Q").astype(str)
    for c in s["fill_zero"]:
        if c in panel:
            panel[c] = panel[c].fillna(0.0)
    return panel.reset_index(drop=True)


def run_selection(panel: pd.DataFrame, cfg: dict,
                  sessions: pd.DatetimeIndex | None = None) -> Selection:
    s = settings(cfg)
    cands = candidates(cfg)
    leg = cfg["controls"]["reaction_legs"][s["leg"]]
    tables = []
    for target in s["targets"]:
        regressors = list(model_specs(cfg, target, leg)["A"].regressors)
        for w, (tr, te) in enumerate(walk_forward(panel, cfg, target=target, sessions=sessions)):
            train = panel.loc[tr]
            train = train[train[target].notna()]
            res = screen_all(train, cands, target, regressors, s)
            q_tr, q_te = train["quarter"], panel.loc[te, "quarter"]
            res.insert(0, "window", w)
            res.insert(1, "target", target)
            res.insert(2, "leg", s["leg"])
            res.insert(3, "train_start", q_tr.min())
            res.insert(4, "train_end", q_tr.max())
            res.insert(5, "test_start", q_te.min())
            res.insert(6, "test_end", q_te.max())
            res.insert(7, "n_train", len(train))
            tables.append(res)
    table = pd.concat(tables, ignore_index=True)
    freeze = freeze_stability(panel, cfg, cands, leg)
    return Selection(table, freeze, _report(table, freeze, s))


def kept_sets(table: pd.DataFrame, window: int, target: str = "car_2_20") -> dict[str, list[str]]:
    """Kept language features per model in one window; C nests B by construction."""
    t = table[(table["window"] == window) & (table["target"] == target) & table["kept"]]
    dic = t.loc[t["group"] == "dictionary", "feature"].tolist()
    out = {"A": [], "B": dic}
    for g in sorted(x for x in table["group"].unique() if x.startswith("finbert")):
        suffix = g[len("finbert"):]                  # "" or "@<checkpoint>"
        fb = t.loc[t["group"] == g, "feature"].tolist()
        fbm = [f for f in fb if f.startswith("finbert_tone_") and f != "finbert_tone_resid"]
        out[f"C{suffix}"], out[f"C_alone{suffix}"] = dic + fbm, fb
    return out


def freeze_stability(panel: pd.DataFrame, cfg: dict, cands: list[tuple[str, str]],
                     leg: str) -> pd.DataFrame:
    """Partial IC by build year over the whole build period: same sign in >= 9 of 13 years.
    Report for the final freeze only; never feeds the walk-forward selection."""
    s = settings(cfg)
    target = s["targets"][0]
    regressors = list(model_specs(cfg, target, leg)["A"].regressors)
    df = panel[panel[target].notna()].copy()
    lo, hi = df[target].quantile(s["target_winsor"])
    df[target] = df[target].clip(lo, hi)
    df["year"] = pd.to_datetime(df["day0"]).dt.year
    rows = []
    for group, f in cands:
        if f not in df.columns:
            continue
        by_year = {y: partial_ic(g, f, target, regressors, s["industry"])["ic_mean"]
                   for y, g in df.groupby("year")}
        ic = pd.Series(by_year).dropna()
        sign = np.sign(ic.mean()) if len(ic) else 0
        same = int((np.sign(ic) == sign).sum()) if sign else 0
        rows.append({"group": group, "feature": f, "years": len(ic), "ic_mean": ic.mean(),
                     "same_sign_years": same, "stable": same >= s["freeze_min_years"]})
    return pd.DataFrame(rows)


def _report(table: pd.DataFrame, freeze: pd.DataFrame, s: dict) -> str:
    lines = ["# la select log", ""]
    for target, t in table.groupby("target"):
        nw = t["window"].nunique()
        lines += [f"Target `{target}`, leg `{s['leg']}` (Model A residual), {nw} rolling windows "
                  f"({t['train_start'].min()} to {t['test_end'].max()}, build period only). "
                  f"Filters: missing <= {s['max_missing']:.0%}, top value <= "
                  f"{s['max_top_share']:.0%}, |Spearman| <= {s['max_abs_spearman']}, partial IC "
                  f"|t| >= {s['ic_t_min']} or q <= {s['ic_q_max']}, sign share >= "
                  f"{s['sign_min_share']:.3f}, VIF < {s['max_vif']}.", "",
                  "## Selection frequency across windows", "",
                  "| group | feature | kept | coverage | redundant | partial_ic | sign_stability "
                  "| vif | mean IC | mean t | other |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for (g, f), x in t.groupby(["group", "feature"], sort=False):
            c = x["reason"].value_counts()
            other = ", ".join(r for r in c.index if r in ("model_stage", "not_available"))
            lines.append(
                f"| {g} | {f} | {int(x['kept'].sum()) if not other else '–'}/{nw} | "
                + " | ".join(str(int(c.get(r, 0))) for r in
                             ("coverage", "redundant", "partial_ic", "sign_stability", "vif"))
                + f" | {_fmt(x['ic_mean'].mean(), 4)} | {_fmt(x['ic_t'].mean(), 2)} | {other} |")
        red = t.dropna(subset=["redundant_with"])
        if len(red):
            lines += ["", "Redundant pairs: " + ", ".join(
                f"{a} ~ {b} ({n}×)" for (a, b), n in
                red.groupby(["feature", "redundant_with"]).size().items()) + "."]
        lines += ["", "## Kept dictionary set per window", "",
                  "| window | train | test | n_train | B |", "|---|---|---|---|---|"]
        for w, x in t.groupby("window"):
            k = x.loc[x["kept"] & x["group"].eq("dictionary"), "feature"].tolist()
            r = x.iloc[0]
            lines.append(f"| {w} | {r['train_start']}–{r['train_end']} | "
                         f"{r['test_start']}–{r['test_end']} | {r['n_train']:,} | "
                         f"{', '.join(k) or '–'} |")
    lines += ["", f"## Freeze-time sign stability (whole build period, >= "
              f"{s['freeze_min_years']} years; report only, not used above)", "",
              "| group | feature | years | same sign | mean IC | stable |", "|---|---|---|---|---|---|"]
    for _, r in freeze.iterrows():
        lines.append(f"| {r['group']} | {r['feature']} | {r['years']} | {r['same_sign_years']} | "
                     f"{_fmt(r['ic_mean'], 4)} | {'yes' if r['stable'] else 'no'} |")
    return "\n".join(lines) + "\n"


def _fmt(v, d):
    return "–" if pd.isna(v) else f"{v:.{d}f}"
