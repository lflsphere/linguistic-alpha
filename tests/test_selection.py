"""la select: the five filters, nesting of kept sets, build period only."""

import numpy as np
import pandas as pd

from linguistic_alpha.models.selection import (bh_qvalues, build_panel, kept_sets, run_selection,
                                               screen_window, settings)

CONTROLS = ["sue_ts", "size"]


def _cfg(**sel):
    return {
        "split": {"holdout_start": "2018-01-01",
                  "walk_forward": {"train_quarters": 8, "test_quarters": 2}},
        "targets": {"car_windows": {"car_2_20": [2, 20]}},
        "controls": {"include": CONTROLS, "release_metrics": [],
                     "reaction_legs": {"main": "car_m1_1", "comparison": "car_0_1"}},
        "models": {"fixed_effects": ["industry", "quarter"], "measures": {
            "dictionary": ["signal", "signal_copy", "noise", "sparse", "collinear"],
            "interactions": ["tone_resid"],
            "finbert": ["finbert_tone_prepared"], "finbert_interactions": [],
            "later": ["signal_later"]}},
        "selection": {"targets": ["car_2_20"], **sel}}


def _data(n_per_q=250, seed=1):
    rng = np.random.default_rng(seed)
    q = pd.period_range("2014Q1", "2018Q4", freq="Q")
    day0 = np.concatenate([pd.date_range(pd.Timestamp(p.start_time) + pd.Timedelta(days=20), periods=n_per_q,
                                         freq="4h") for p in q])
    n = len(day0)
    ev = pd.DataFrame({"keydevid": np.arange(n), "day0": day0,
                       "gsector": rng.choice([10, 20, 45], n)})
    sig = rng.normal(size=n)
    size = rng.normal(size=n)
    y = 0.02 * sig + 0.01 * size + rng.normal(0, 0.05, n)
    y = np.where(ev["day0"] >= "2018-01-01", 9.0, y)    # holdout rows: must never be read
    tg = pd.DataFrame({"keydevid": ev["keydevid"], "car_2_20": y})
    ctl = pd.DataFrame({"keydevid": ev["keydevid"], "transcriptid": ev["keydevid"],
                        "sue_ts": rng.uniform(size=n), "size": size,
                        "car_m1_1": rng.normal(0, 0.05, n), "car_0_1": rng.normal(0, 0.05, n)})
    sparse = np.where(rng.uniform(size=n) < 0.02, 1.0, 0.0)
    feats = pd.DataFrame({"keydevid": ev["keydevid"], "quarter": "x", "signal": sig,
                          "signal_copy": sig + rng.normal(0, 0.05, n),
                          "noise": rng.normal(size=n), "sparse": sparse,
                          "collinear": size + rng.normal(0, 0.05, n), "signal_later": sig})
    return ev, tg, ctl, feats


def test_filters_and_reasons():
    ev, tg, ctl, feats = _data()
    cfg = _cfg()
    panel = build_panel(ev, tg, ctl, [feats], cfg)
    assert pd.to_datetime(panel["day0"]).max() < pd.Timestamp("2018-01-01")
    sel = run_selection(panel, cfg)
    t = sel.table
    assert t["window"].nunique() == 4                    # 16 build quarters: 8 train, roll by 2
    r = t.groupby("feature")["reason"].agg(lambda s: s.value_counts().idxmax())
    assert r["signal"] == "kept"
    assert r["signal_copy"] == "redundant"
    assert (t.loc[t["feature"] == "signal_copy", "redundant_with"] == "signal").all()
    assert r["sparse"] == "coverage"
    assert r["tone_resid"] == "model_stage"
    assert r["finbert_tone_prepared"] == "not_available"
    assert r["signal_later"] == "kept"                   # 'later' has no redundancy filter
    # pure noise: no strong partial IC (the loose |t| >= 1 bar still lets some through, by design)
    assert t.loc[t["feature"] == "noise", "ic_t"].abs().max() < 3
    assert t.loc[t["feature"] == "signal", "kept"].all()
    # test blocks never inside the training window
    assert (t["train_end"] < t["test_start"]).all()
    assert t["test_end"].max() < "2018Q1"


def test_vif_filter():
    ev, tg, ctl, feats = _data()
    cfg = _cfg(ic_t_min=0.0)                             # every feature passes filter 4
    panel = build_panel(ev, tg, ctl, [feats], cfg)
    train = panel[panel["quarter"] < "2016Q1"]
    s = settings(cfg)
    out = screen_window(train, [("dictionary", "collinear"), ("dictionary", "signal")],
                        "car_2_20", CONTROLS + ["car_m1_1"], s).set_index("feature")
    assert out.loc["collinear", "vif"] > 100
    assert out.loc["collinear", "reason"] in ("vif", "sign_stability")
    assert out.loc["signal", "vif"] < 1.5


def test_fill_zero_and_kept_sets_nest():
    ev, tg, ctl, feats = _data()
    feats["d_tone"] = np.where(np.arange(len(feats)) % 3 == 0, np.nan, 0.5)
    cfg = _cfg()
    panel = build_panel(ev, tg, ctl, [feats], cfg)
    assert panel["d_tone"].notna().all()
    t = run_selection(panel, cfg).table
    t = pd.concat([t, t[t["feature"] == "signal"].assign(
        group="finbert", feature="finbert_tone_prepared")])
    k = kept_sets(t, 0)
    assert k["C"][:len(k["B"])] == k["B"]
    assert "finbert_tone_prepared" in k["C"] and "finbert_tone_prepared" in k["C_alone"]
    assert "tone_resid" in k["B"]


def test_bh_qvalues():
    q = bh_qvalues(pd.Series([0.01, 0.04, 0.03, np.nan, 0.5]))
    assert np.allclose(q[[0, 1, 2, 4]], [0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])
    assert np.isnan(q[3])
