"""la features: alignment to the selected version, per-quarter standardisation, interactions."""

import numpy as np
import pandas as pd
import pytest

from linguistic_alpha.features.build import (SCHEMES, align_text, build_features, rank01,
                                             standardise)


def _toy(n_per_q=40, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.to_datetime(["2015-02-10"] * n_per_q + ["2015-05-10"] * n_per_q)
    n = len(days)
    events = pd.DataFrame({"keydevid": np.arange(n), "transcriptid": np.arange(n) + 1000,
                           "day0": days})
    text = pd.DataFrame({
        "keydevid": events["keydevid"], "transcriptid": events["transcriptid"],
        "TONE_P": rng.uniform(-1, 1, n), "TONE_Q": rng.uniform(-1, 1, n),
        "TONE_M": rng.uniform(-1, 1, n), "UNC": rng.gamma(2, 2, n), "HEDGE": rng.gamma(3, 3, n),
        "REL": rng.normal(0.5, 0.06, n), "EVADE_CLF": rng.uniform(0, 0.3, n),
        "NONANS": rng.choice([0, 0, 0.05, 0.1], n), "dTONE": rng.normal(0, 0.2, n),
        "dUNC": rng.normal(0, 1, n), "dEVADE": rng.normal(0, 0.05, n),
        "NOVEL": rng.gamma(2, 0.03, n), "DIV_QP": rng.normal(0.2, 0.1, n)})
    text["TONE_GAP"] = text["TONE_Q"] - text["TONE_P"]
    text.loc[[3, 50], "dTONE"] = np.nan
    text.loc[0, "transcriptid"] = 999          # a different version than the event selected
    given = rng.integers(0, 2, n)
    controls = pd.DataFrame({
        "keydevid": events["keydevid"], "sue_ts": rng.normal(0.5, 2, n),
        "rev_sue": rng.standard_t(2, n), "size": rng.normal(24, 1, n), "bm": rng.gamma(2, 0.2, n),
        "mom": rng.normal(0.1, 0.4, n), "vol_pre": rng.gamma(4, 0.05, n),
        "n_analysts": rng.integers(1, 40, n).astype(float), "dispersion": rng.gamma(1, 0.1, n),
        "net_revisions": rng.normal(0, 0.2, n), "forecast_range": rng.gamma(1, 0.004, n),
        "guidance_given": given.astype(float),
        "guidance_vs_consensus": np.where(given == 1, rng.normal(0, 0.004, n), 0.0),
        "guidance_width": np.where(given == 1, rng.gamma(1, 0.001, n), 0.0),
        "guidance_change": np.where(given == 1, rng.choice([-1, 0, 1], n), 0).astype(float),
        "guidance_vs_consensus_missing": 1 - given, "guidance_width_missing": 1 - given,
        "car_m1_1": rng.normal(0, 0.06, n), "car_0_1": rng.normal(0, 0.05, n),
        "version_final": rng.integers(0, 2, n)})
    controls.loc[5, "sue_ts"] = np.nan
    return events, text, controls


def test_text_used_only_for_the_selected_version():
    events, text, _ = _toy()
    out = align_text(events, text)
    assert out.loc[0, "text_match"] == 0
    assert out.loc[0, ["tone_prepared", "qa_relevance", "d_tone"]].isna().all()
    assert out.loc[1:, "text_match"].eq(1).all()


def test_standardise_within_quarter():
    events, text, controls = _toy()
    t = build_features(events, text, controls, {"features": {}})
    cs = t.families["communication_state"]
    g = cs.groupby("quarter")["tone_prepared"]
    assert np.allclose(g.mean(), 0, atol=1e-12)
    assert np.allclose(g.std(), 1)
    ranks = t.families["interaction_quality"].groupby("quarter")["non_answer_rate"]
    # average ranks: tied values share one rank, so the ends need not be exactly 0 and 1
    assert ranks.min().between(0, 1).all() and ranks.max().between(0, 1).all()
    nonans = t.families["interaction_quality"]
    zeros = t.raw["non_answer_rate"].eq(0)
    assert nonans.loc[zeros].groupby("quarter")["non_answer_rate"].nunique().eq(1).all()
    # missing stays missing, with a flag
    con = t.families["consistency"]
    assert con.loc[[3, 50], "d_tone"].isna().all()
    assert con.loc[[3, 50], "has_history"].eq(0).all()


def test_quarter_isolation():
    """Changing one quarter's data leaves the other quarter's standardised values unchanged."""
    events, text, controls = _toy()
    a = build_features(events, text, controls, {"features": {}})
    text2 = text.copy()
    text2.loc[40:, "TONE_P"] = text2.loc[40:, "TONE_P"] * 5 + 3
    b = build_features(events, text2, controls, {"features": {}})
    q1 = a.families["communication_state"]["quarter"] == "2015Q1"
    pd.testing.assert_series_equal(a.families["communication_state"].loc[q1, "tone_prepared"],
                                   b.families["communication_state"].loc[q1, "tone_prepared"])


def test_zero_filled_guidance_stays_zero():
    events, text, controls = _toy()
    ctl = build_features(events, text, controls, {"features": {}}).controls
    none = controls["guidance_given"] == 0
    assert ctl.loc[none, "guidance_vs_consensus"].eq(0).all()
    assert ctl.loc[none, "guidance_width"].eq(0).all()
    assert ctl.loc[~none, "guidance_vs_consensus"].abs().gt(0).any()
    assert ctl["guidance_change"].isin([-1, 0, 1]).all()


def test_interactions():
    events, text, controls = _toy()
    t = build_features(events, text, controls, {"features": {"build": {"tone_flag_quantile": 1 / 3}}})
    it = t.interactions
    assert it[["sue_x_tone_prepared", "sue_x_tone_gap"]].abs().max().max() <= 0.25 + 1e-12
    assert set(it["beat_neg_tone"].dropna().unique()) <= {0.0, 1.0}
    assert np.isnan(it.loc[5, "beat_neg_tone"]) and np.isnan(it.loc[5, "sue_x_tone_answers"])
    # beat_neg only on beats, miss_pos only on misses
    raw = t.raw
    assert not ((it["beat_neg_tone"] == 1) & ~(raw["sue_ts"] > 0)).any()
    assert not ((it["miss_pos_tone"] == 1) & ~(raw["sue_ts"] < 0)).any()
    # no guidance -> no guidance interactions
    none = controls["guidance_given"] == 0
    assert it.loc[none, "guidance_change_x_tone_gap"].fillna(0).eq(0).all()
    has_text = t.raw["text_match"] == 1
    assert it.loc[none & has_text, "guidance_width_x_uncertainty"].eq(0).all()
    assert np.isnan(it.loc[0, "guidance_width_x_uncertainty"])   # no text -> missing
    assert "tone_resid" not in it.columns          # model stage


def test_finbert_legs_get_their_own_tables():
    events, text, controls = _toy()
    fb = pd.DataFrame({"transcriptid": events["transcriptid"],
                       "finbert_tone_prepared": np.linspace(-1, 1, len(events)),
                       "finbert_tone_answers": np.linspace(1, -1, len(events))})
    t = build_features(events, text, controls, {"features": {}},
                       finbert={"prosus": fb, "tone": fb.assign(finbert_tone_answers=0.3)})
    assert set(t.finbert) == {"prosus", "tone"}
    assert "finbert_tone_gap" not in t.families["communication_state"]   # not in the base tables
    assert not any("finbert" in c for c in t.interactions.columns)
    p = t.finbert["prosus"]
    assert {"finbert_tone_prepared", "finbert_tone_gap", "sue_x_finbert_gap", "beat_neg_finbert",
            "guidance_change_x_finbert_gap"} <= set(p.columns)
    assert np.allclose(p.groupby("quarter")["finbert_tone_prepared"].mean(), 0, atol=1e-12)
    assert not t.finbert["tone"]["finbert_tone_gap"].equals(p["finbert_tone_gap"])
    assert "`prosus`, `tone`" in t.report


def test_rank01_edges():
    s = pd.Series([1.0, np.nan, 3.0, 2.0, 5.0])
    g = pd.Series(["a", "a", "a", "b", "b"])
    r = rank01(s, g)
    assert r.tolist()[0] == 0 and np.isnan(r[1]) and r[2] == 1 and r[3] == 0 and r[4] == 1


def test_every_config_measure_has_a_scheme():
    from linguistic_alpha.config import load_config

    cfg = load_config().raw
    names = cfg["models"]["measures"]["dictionary"] + cfg["models"]["measures"]["finbert"] + \
        cfg["controls"]["include"] + cfg["controls"]["release_metrics"]
    missing = [m for m in names if m not in SCHEMES]
    assert not missing, missing
    with pytest.raises(ValueError):
        standardise(pd.Series([1.0]), pd.Series(["a"]), "nope")
