"""la freeze / la holdout on synthetic data: no holdout outcome before the run, one run only."""

import json

import numpy as np
import pandas as pd
import pytest

from linguistic_alpha.models.holdout import (append_log, config_hash, freeze, holdout_problems,
                                             read_log, run_holdout)
from linguistic_alpha.models.selection import build_panel


def _data(seed=0):
    rng = np.random.default_rng(seed)
    q = pd.period_range("2015Q1", "2019Q2", freq="Q")
    day0 = np.concatenate([pd.date_range(pd.Timestamp(p.start_time) + pd.Timedelta(days=20),
                                         periods=200, freq="4h") for p in q])
    n = len(day0)
    ev = pd.DataFrame({"keydevid": np.arange(n), "day0": day0,
                       "gsector": rng.choice([10, 20, 45], n)})
    sig = rng.normal(size=n)
    tg = pd.DataFrame({"keydevid": ev["keydevid"],
                       "car_2_20": 0.02 * sig + rng.normal(0, 0.05, n)})
    ctl = pd.DataFrame({"keydevid": ev["keydevid"], "sue_ts": rng.uniform(size=n),
                        "rev_sue": rng.normal(size=n), "car_m1_1": rng.normal(0, .05, n),
                        "car_0_1": rng.normal(0, .05, n)})
    ft = pd.DataFrame({"keydevid": ev["keydevid"], "tone_prepared": sig,
                       "tone_call": sig + rng.normal(size=n), "hedging": rng.normal(size=n)})
    cfg = {"split": {"holdout_start": "2018-01-01",
                     "walk_forward": {"train_quarters": 8, "test_quarters": 2},
                     "inner_cv": {"folds": 2}},
           "targets": {"car_windows": {"car_2_20": [2, 20]}},
           "controls": {"include": ["sue_ts"], "release_metrics": ["rev_sue"],
                        "reaction_legs": {"main": "car_m1_1", "comparison": "car_0_1"}},
           "models": {"fixed_effects": ["industry", "quarter"],
                      "estimators": {"primary": ["ols", "enet"]},
                      "measures": {"dictionary": ["tone_prepared", "hedging"],
                                   "interactions": ["tone_resid"], "finbert": ["finbert_x"],
                                   "finbert_interactions": [], "later": []},
                      "run": {"n_alphas": 8}},
           "selection": {"targets": ["car_2_20"]},
           "evaluation": {"bootstrap_reps": 200}, "backtest": {"min_week_events": 10}}
    return ev, tg, ctl, [ft], cfg


def _freeze(ev, tg, ctl, ft, cfg):
    masked = build_panel(ev, tg, ctl, ft, cfg, holdout_rows="masked")
    build = build_panel(ev, tg, ctl, ft, cfg)
    return freeze(masked, build, cfg, {"targets": "h1"}, {"commit": "abc", "dirty": False})


def test_freeze_never_reads_holdout_outcomes():
    ev, tg, ctl, ft, cfg = _data()
    spec = _freeze(ev, tg, ctl, ft, cfg)
    tg2 = tg.copy()
    late = ev["day0"] >= "2018-01-01"
    tg2.loc[late, "car_2_20"] = 99.0                     # holdout outcomes changed
    spec2 = _freeze(ev, tg2, ctl, ft, cfg)
    assert spec["kept_sets"] == spec2["kept_sets"]
    pd.testing.assert_frame_equal(pd.DataFrame(spec["selection"]),
                                  pd.DataFrame(spec2["selection"]))
    w = spec["training_window"]["car_2_20"]
    assert w["train_end"] < "2018Q1" and w["n_holdout_events"] == int(late.sum())
    k = spec["kept_sets"]["car_2_20"]
    assert k["C"][:len(k["B"])] == k["B"] and "tone_resid" in k["B"]
    json.dumps(spec, default=str)                        # JSON-ready
    with pytest.raises(ValueError):                      # an unmasked panel is refused
        freeze(build_panel(ev, tg, ctl, ft, cfg, holdout_rows="revealed"),
               build_panel(ev, tg, ctl, ft, cfg), cfg, {})


def test_refusals_config_data_and_second_run(tmp_path):
    ev, tg, ctl, ft, cfg = _data()
    spec = _freeze(ev, tg, ctl, ft, cfg)
    assert holdout_problems(spec, cfg, {"targets": "h1"}, []) == []
    changed = {**cfg, "split": {**cfg["split"], "holdout_start": "2017-10-01"}}
    assert "config changed since the freeze" in holdout_problems(spec, changed,
                                                                 {"targets": "h1"}, [])
    assert any("targets" in p for p in holdout_problems(spec, cfg, {"targets": "h2"}, []))
    # paths are machine-specific and excluded from the hash
    assert config_hash({**cfg, "paths": {"raw": "/x"}}) == config_hash(cfg)
    log = tmp_path / "log.json"
    append_log(log, {"run_utc": "t"})
    assert any("already scored 1" in p
               for p in holdout_problems(spec, cfg, {"targets": "h1"}, read_log(log)))


def test_run_holdout_scores_only_the_holdout_with_the_frozen_spec():
    ev, tg, ctl, ft, cfg = _data()
    spec = json.loads(json.dumps(_freeze(ev, tg, ctl, ft, cfg), default=str))
    panel = build_panel(ev, tg, ctl, ft, cfg, holdout_rows="revealed")
    res = run_holdout(panel, spec)
    p = res.predictions
    assert pd.to_datetime(p["day0"]).min() >= pd.Timestamp("2018-01-01")
    assert set(p["window"]) == {"holdout"} and set(p["model"]) == {"A", "B"}
    t = res.tuning
    assert (t["train_end"] < "2018Q1").all()
    kept = spec["kept_sets"]["car_2_20"]["B"]
    for lang in t.loc[t["model"] == "B", "language"]:
        assert set(filter(None, lang.split(","))) <= set(kept)
    assert res.primary["found"] and res.primary["alt"] == "B"
    assert np.isfinite(res.primary["d_ic"])
    assert "Pre-registered primary comparison" in res.report
    assert "la holdout" in res.evaluation.report and "la holdout" in res.backtest.report
