"""``la features``: text measures + controls -> model-ready, standardised feature tables.

Inputs
  * the call-level text measures written by ``scripts/01_build_features.py --source full``
    (``features.build.text_source``, default ``data/features_text_full.csv``; legacy column names such
    as TONE_P are mapped to the config names by ``SOURCE_MAP``),
  * optionally FinBERT section tone, one table per checkpoint (``features.build.finbert_sources``:
    ``la finbert`` output keyed by ``transcriptid`` with ``finbert_tone_prepared`` and
    ``finbert_tone_answers``); each becomes its own ``features_finbert_<name>`` table (the
    standardised FinBERT measures and FinBERT interactions under their canonical names), so the
    model stage can run C and C_alone once per checkpoint,
  * ``processed/events`` (the event set, Day 0, the selected ``transcriptid``),
  * ``processed/controls`` (raw controls and release metrics).

Text measures are used only when their ``transcriptid`` is the version ``la events`` selected
(``text_match``); otherwise every text column of the event is missing, so no text from a
version the event did not choose (possibly created after the trade entry) leaks in.

Standardisation (docs/pipeline.md, Standardisation) is done within the calendar quarter of
Day 0, so it uses no other quarter and needs no training-window fit. Interactions are products
of quarter ranks in [-0.5, 0.5] (flags enter as they are). ``tone_resid`` /
``finbert_tone_resid`` are model-stage features (fitted inside each training window) and are
not built here. Missing values stay missing; the model stage decides how to fill them, and the
``has_*`` flags say why a value is missing.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# config name -> column in the text-measure source (scripts/full_source.py)
SOURCE_MAP = {
    "tone_prepared": "TONE_P",
    "tone_answers": "TONE_Q",       # LM net tone of management's answers
    "tone_gap": "TONE_GAP",         # tone_answers - tone_prepared
    "tone_call": "TONE_M",          # whole call (management): base of d_tone and the tone flags
    "uncertainty": "UNC",
    "hedging": "HEDGE",
    "qa_relevance": "REL",
    "evasiveness": "EVADE_CLF",     # pair classifier, call mean (F3 not validated: OOF AUC 0.61)
    "non_answer_rate": "NONANS",    # rule-based share of pairs with an explicit refusal
    "d_tone": "dTONE",
    "d_uncertainty": "dUNC",
    "d_evasiveness": "dEVADE",      # change in 1 - qa_relevance vs. the previous 4 calls
    "novelty": "NOVEL",
    "div_qa_prepared": "DIV_QP",
}
FINBERT = ("finbert_tone_prepared", "finbert_tone_answers", "finbert_tone_gap")

FAMILIES = {
    "communication_state": ("tone_prepared", "tone_answers", "tone_gap", "tone_call",
                            "uncertainty", "hedging") + FINBERT,
    "interaction_quality": ("qa_relevance", "evasiveness", "non_answer_rate"),
    "consistency": ("d_tone", "d_uncertainty", "d_evasiveness", "novelty", "div_qa_prepared"),
}

# measure -> scheme (docs/pipeline.md, Standardisation)
SCHEMES = {
    # bounded tone ratios: winsorise 1/99, z-score
    **{m: "winsor_z" for m in ("tone_prepared", "tone_answers", "tone_call") + FINBERT[:2]},
    # differences: winsorise, z-score, no demeaning by firm
    **{m: "winsor_z" for m in ("tone_gap", "finbert_tone_gap", "d_tone", "d_uncertainty",
                               "d_evasiveness", "div_qa_prepared")},
    # word densities: log(1 + x), z-score
    "uncertainty": "log_z", "hedging": "log_z",
    # shares: rank to [0, 1]
    "non_answer_rate": "rank01", "evasiveness": "rank01",
    # similarities: z-score
    "qa_relevance": "z", "novelty": "z",
    # controls
    "sue_ts": "winsor_rank01", "rev_sue": "winsor_rank01",
    "size": "winsor_z", "bm": "winsor_z", "mom": "winsor_z", "vol_pre": "winsor_z",
    "dispersion": "log_winsor_z", "n_analysts": "log_winsor_z",
    "net_revisions": "winsor_z", "forecast_range": "winsor_z",
    # zero-filled guidance amounts (controls.release_missing: flag_and_zero): scaled by the
    # quarter SD of the reported values, not centred, so 0 still means "no guidance / none"
    "guidance_vs_consensus": "winsor_scale_reported", "guidance_width": "winsor_scale_reported",
    # reaction windows: winsorise only (return units)
    "car_m1_1": "winsor", "car_0_1": "winsor",
    # flags: as they are
    "guidance_given": "none", "guidance_change": "none", "version_final": "none",
}

CONTROLS = ("sue_ts", "rev_sue", "size", "bm", "mom", "vol_pre", "n_analysts", "dispersion",
            "net_revisions", "forecast_range", "guidance_vs_consensus", "guidance_width",
            "car_m1_1", "car_0_1", "guidance_given", "guidance_change", "version_final")


# --------------------------------------------------------------------------- transforms
def winsorize(s: pd.Series, groups: pd.Series, lo: float, hi: float) -> pd.Series:
    """Clip at the group's ``lo`` / ``hi`` quantiles."""
    g = s.groupby(groups)
    return s.clip(g.transform(lambda x: x.quantile(lo)), g.transform(lambda x: x.quantile(hi)))


def zscore(s: pd.Series, groups: pd.Series) -> pd.Series:
    g = s.groupby(groups)
    sd = g.transform("std")
    return (s - g.transform("mean")) / sd.where(sd > 0)


def rank01(s: pd.Series, groups: pd.Series) -> pd.Series:
    """Average rank mapped to [0, 1] within the group (NaN stays NaN; a group of one -> 0.5)."""
    r = s.groupby(groups).rank(method="average")
    n = s.notna().groupby(groups).transform("sum")
    return ((r - 1) / (n - 1)).where(n > 1, 0.5).where(s.notna())


def rank_centered(s: pd.Series, groups: pd.Series) -> pd.Series:
    return rank01(s, groups) - 0.5


def standardise(s: pd.Series, groups: pd.Series, scheme: str,
                winsor: tuple[float, float] = (0.01, 0.99),
                reported: pd.Series | None = None) -> pd.Series:
    lo, hi = winsor
    s = s.astype(float)
    if scheme == "none":
        return s
    if scheme == "winsor":
        return winsorize(s, groups, lo, hi)
    if scheme == "winsor_z":
        return zscore(winsorize(s, groups, lo, hi), groups)
    if scheme == "z":
        return zscore(s, groups)
    if scheme == "log_z":
        return zscore(np.log1p(s.clip(lower=0)), groups)
    if scheme == "log_winsor_z":
        return zscore(winsorize(np.log1p(s.clip(lower=0)), groups, lo, hi), groups)
    if scheme == "rank01":
        return rank01(s, groups)
    if scheme == "winsor_rank01":
        return rank01(winsorize(s, groups, lo, hi), groups)
    if scheme == "winsor_scale_reported":
        # quantiles and SD from the reported (not zero-filled) values only
        rep = s.where(reported.astype(bool)) if reported is not None else s
        g = rep.groupby(groups)
        clipped = s.clip(g.transform(lambda x: x.quantile(lo)), g.transform(lambda x: x.quantile(hi)))
        clipped = clipped.where(rep.notna(), s)          # filled zeros stay 0
        sd = clipped.where(rep.notna()).groupby(groups).transform("std")
        return clipped / sd.where(sd > 0)
    raise ValueError(f"unknown scheme {scheme!r}")


# --------------------------------------------------------------------------- inputs
def align_text(events: pd.DataFrame, text: pd.DataFrame) -> pd.DataFrame:
    """One row per event: the config-named text measures, missing unless the text source holds
    the same transcript version as the event (``text_match``)."""
    have = [c for c in SOURCE_MAP.values() if c in text.columns]
    src = text[["keydevid", "transcriptid"] + have].rename(
        columns={v: k for k, v in SOURCE_MAP.items()} | {"transcriptid": "transcriptid_text"})
    src = src.drop_duplicates("keydevid")
    out = events[["keydevid", "transcriptid"]].merge(src, on="keydevid", how="left")
    out["text_match"] = (out["transcriptid_text"] == out["transcriptid"]).astype("int8")
    cols = [k for k in SOURCE_MAP if k in out.columns]
    out.loc[out["text_match"] == 0, cols] = np.nan
    return out.drop(columns="transcriptid_text")


def add_finbert(feats: pd.DataFrame, finbert: pd.DataFrame | None) -> pd.DataFrame:
    if finbert is None:
        return feats
    fb = finbert[["transcriptid", "finbert_tone_prepared", "finbert_tone_answers"]]
    fb = fb.drop_duplicates("transcriptid")
    out = feats.merge(fb, on="transcriptid", how="left")
    out["finbert_tone_gap"] = out["finbert_tone_answers"] - out["finbert_tone_prepared"]
    return out


# --------------------------------------------------------------------------- interactions
def interactions(raw: pd.DataFrame, quarter: pd.Series, tone_q: float = 1 / 3,
                 finbert: bool = False) -> pd.DataFrame:
    """Release x call interactions (``models.measures.interactions`` / ``finbert_interactions``,
    except the ``*_resid`` terms, which the model stage fits).

    * ``sue_x_<tone>``: rank(sue_ts) x rank(tone), both quarter ranks in [-0.5, 0.5].
    * ``beat_neg_tone`` / ``miss_pos_tone``: sue_ts > 0 (< 0) and whole-call tone in the bottom
      (top) ``tone_q`` of its quarter. FinBERT versions use the mean of the two section tones.
    * ``guidance_change_x_<gap>``: guidance_change (-1 / 0 / +1) x rank(tone gap).
    * ``guidance_width_x_uncertainty``: rank of guidance_width among the quarter's range guiders
      (``guidance_width_missing`` = 0 and width > 0) x rank(uncertainty); 0 for everyone else.
    Missing inputs give a missing product; flags are missing when the tone or SUE is.
    """
    r = lambda c: rank_centered(raw[c], quarter)  # noqa: E731
    out = pd.DataFrame(index=raw.index)
    sue = r("sue_ts")
    beat, miss = raw["sue_ts"] > 0, raw["sue_ts"] < 0

    def flags(tone: pd.Series, name_neg: str, name_pos: str) -> None:
        q = rank01(tone, quarter)
        ok = q.notna() & raw["sue_ts"].notna()
        out[name_neg] = (beat & (q <= tone_q)).astype(float).where(ok)
        out[name_pos] = (miss & (q >= 1 - tone_q)).astype(float).where(ok)

    flags(raw["tone_call"], "beat_neg_tone", "miss_pos_tone")
    for t in ("tone_prepared", "tone_answers", "tone_gap"):
        out[f"sue_x_{t}"] = sue * r(t)
    out["guidance_change_x_tone_gap"] = raw["guidance_change"] * r("tone_gap")
    ranged = (raw["guidance_width"] > 0)
    if "guidance_width_missing" in raw:
        ranged &= raw["guidance_width_missing"] == 0
    gw = rank_centered(raw["guidance_width"].where(ranged), quarter)
    out["guidance_width_x_uncertainty"] = (gw * r("uncertainty")).where(ranged, 0.0)
    out.loc[raw["uncertainty"].isna(), "guidance_width_x_uncertainty"] = np.nan

    if finbert:
        flags((raw["finbert_tone_prepared"] + raw["finbert_tone_answers"]) / 2,
              "beat_neg_finbert", "miss_pos_finbert")
        for t, name in (("finbert_tone_prepared", "prepared"), ("finbert_tone_answers", "answers"),
                        ("finbert_tone_gap", "gap")):
            out[f"sue_x_finbert_{name}"] = sue * r(t)
        out["guidance_change_x_finbert_gap"] = raw["guidance_change"] * r("finbert_tone_gap")
    return out


# --------------------------------------------------------------------------- build
@dataclass
class FeatureTables:
    raw: pd.DataFrame                 # keydevid, transcriptid, quarter, raw measures + flags
    families: dict[str, pd.DataFrame]  # standardised, one table per family
    interactions: pd.DataFrame
    controls: pd.DataFrame            # standardised controls + release metrics + reaction legs
    report: str
    finbert: dict[str, pd.DataFrame] = None   # checkpoint -> FinBERT measures + interactions


def build_features(events: pd.DataFrame, text: pd.DataFrame, controls: pd.DataFrame,
                   cfg: dict, finbert: dict[str, pd.DataFrame] | pd.DataFrame | None = None
                   ) -> FeatureTables:
    fcfg = cfg.get("features", {}).get("build", {})
    winsor = tuple(fcfg.get("winsor", (0.01, 0.99)))
    tone_q = float(fcfg.get("tone_flag_quantile", 1 / 3))

    ev = events[["keydevid", "transcriptid", "day0"]].copy()
    ev["quarter"] = pd.PeriodIndex(pd.to_datetime(ev["day0"]), freq="Q").astype(str)
    if isinstance(finbert, pd.DataFrame):
        finbert = {"finbert": finbert}
    finbert = finbert or {}
    feats = align_text(ev, text)
    feats["has_history"] = feats["d_tone"].notna().astype("int8")
    feats["has_qa"] = feats["qa_relevance"].notna().astype("int8")

    ctl_cols = [c for c in CONTROLS if c in controls.columns]
    flag_cols = [c for c in controls.columns if c.endswith("_missing")]
    raw = ev.merge(feats, on=["keydevid", "transcriptid"], how="left").merge(
        controls[["keydevid"] + ctl_cols + flag_cols], on="keydevid", how="left")
    q = raw["quarter"]

    def std(cols):
        out = raw[["keydevid", "transcriptid", "quarter"]].copy()
        for c in cols:
            rep = None
            if SCHEMES[c] == "winsor_scale_reported":
                miss = raw.get(f"{c}_missing")
                rep = (miss == 0) & (raw.get("guidance_given", 1) == 1) if miss is not None else None
            out[c] = standardise(raw[c], q, SCHEMES[c], winsor, rep)
        return out

    families = {}
    for fam, measures in FAMILIES.items():
        cols = [m for m in measures if m in raw.columns]
        families[fam] = std(cols)
    for fam, flag in (("consistency", "has_history"), ("interaction_quality", "has_qa")):
        families[fam][flag] = raw[flag]
    families["communication_state"]["text_match"] = raw["text_match"]

    inter = raw[["keydevid", "transcriptid", "quarter"]].join(interactions(raw, q, tone_q))
    ctl = std(ctl_cols)
    for c in flag_cols:
        ctl[c] = raw[c]

    fb_tables = {}
    for name, fb in finbert.items():            # one FinBERT leg per checkpoint
        rawf = add_finbert(raw, fb)
        t = rawf[["keydevid", "transcriptid", "quarter"]].copy()
        for c in FINBERT:
            t[c] = standardise(rawf[c], rawf["quarter"], SCHEMES[c], winsor)
        fi = interactions(rawf, rawf["quarter"], tone_q, finbert=True)
        fb_tables[name] = t.join(fi[[c for c in fi.columns if "finbert" in c]])

    report = _report(raw, families, inter, ctl, sorted(fb_tables), winsor, tone_q, fb_tables)
    return FeatureTables(raw=raw, families=families, interactions=inter, controls=ctl,
                         report=report, finbert=fb_tables)


def _report(raw, families, inter, ctl, has_fb, winsor, tone_q, fb_tables=None) -> str:
    n = len(raw)
    lines = ["# la features log", "",
             f"{n:,} events, {raw['quarter'].nunique()} quarters ({raw['quarter'].min()} to "
             f"{raw['quarter'].max()}). Standardised within the calendar quarter of Day 0; "
             f"winsor {winsor[0]:.0%}/{winsor[1]:.0%}; tone flags use the bottom / top "
             f"{tone_q:.0%} of the quarter.", "",
             f"- Text version matches the event's transcript: {int(raw['text_match'].sum()):,} "
             f"({raw['text_match'].mean():.2%}); the other "
             f"{int((raw['text_match'] == 0).sum())} events have no text measures.",
             "- FinBERT legs: " + (", ".join(f"`{n}`" for n in has_fb) + " (one "
                                    "`features_finbert_<name>` table each; C and C_alone run per leg)"
                                    if has_fb else "none available (`la finbert` not run); C, "
                                    "C_alone and the FinBERT interactions cannot run") + ".",
             "- `tone_resid` / `finbert_tone_resid`: model stage (fitted inside each training window).",
             "", "## Columns", "",
             "| table | column | scheme | missing % | mean | sd | min | max |",
             "|---|---|---|---|---|---|---|---|"]
    tables = {**{f"features_{k}": v for k, v in families.items()},
              "features_interactions": inter, "controls_std": ctl,
              **{f"features_finbert_{k}": v for k, v in (fb_tables or {}).items()}}
    skip = {"keydevid", "transcriptid", "quarter"}
    for name, t in tables.items():
        for c in t.columns:
            if c in skip:
                continue
            s = t[c].astype(float)
            kind = SCHEMES.get(c, "interaction" if (name.endswith("interactions") or "finbert_" in name)
                               else "flag")
            lines.append(f"| {name} | {c} | {kind} | "
                         f"{s.isna().mean():.1%} | {s.mean():.3f} | {s.std():.3f} | {s.min():.3f} | {s.max():.3f} |")
    yr = raw.assign(year=raw["quarter"].str[:4])
    miss = yr.groupby("year")[["tone_prepared", "qa_relevance", "d_tone", "novelty"]].agg(
        lambda s: s.isna().mean() * 100).round(1)
    lines += ["", "## Missing text measures by year (%)", "",
              "| year | " + " | ".join(miss.columns) + " |",
              "|---|" + "---|" * len(miss.columns)]
    lines += [f"| {y} | " + " | ".join(f"{v:.1f}" for v in row) + " |" for y, row in miss.iterrows()]
    return "\n".join(lines) + "\n"
