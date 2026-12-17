"""la evaluate: IC, OOS R^2, block-bootstrap comparisons, Clark-West, sector slices."""

import numpy as np
import pandas as pd
import pytest

from linguistic_alpha.evaluation.evaluate import run_evaluation
from linguistic_alpha.evaluation.metrics import (clark_west, compare_models, ic_stats,
                                                 information_coefficient, model_metrics, oos_r2)

CFG = {"split": {"holdout_start": "2024-01-01"}, "evaluation": {"bootstrap_reps": 500}}


def _preds(n_q=20, per_q=150, beta_b=0.5, seed=0):
    rng = np.random.default_rng(seed)
    quarters = [str(p) for p in pd.period_range("2015Q1", periods=n_q, freq="Q")]
    q = np.repeat(quarters, per_q)
    n = len(q)
    s = rng.normal(size=n)
    y = 0.01 * s + rng.normal(0, 0.05, n)
    base = pd.DataFrame({"keydevid": np.arange(n), "target": "car_2_20", "leg": "main",
                         "estimator": "ols", "window": np.repeat(np.arange(n_q) // 2, per_q),
                         "quarter": q, "day0": pd.PeriodIndex(q, freq="Q").start_time,
                         "gsector": rng.choice([10, 45], n), "y": y})
    noise = rng.normal(0, 0.01, n)
    a = base.assign(model="A", pred=noise)
    b = base.assign(model="B", pred=noise + beta_b * 0.01 * s)
    return pd.concat([a, b], ignore_index=True)


def test_ic_and_r2_basics():
    y = pd.Series([1.0, 2, 3, 4, 5, 6])
    assert information_coefficient(y, y, pd.Series(["a"] * 6), min_n=5)["a"] == pytest.approx(1)
    assert np.isnan(information_coefficient(y, y, pd.Series(["a"] * 6), min_n=7)["a"])
    assert oos_r2([1.0, -1.0], [0.0, 0.0]) == 0
    assert oos_r2([1.0, -1.0], [1.0, -1.0]) == 1
    st = ic_stats(pd.Series([0.1, 0.0, 0.2, 0.1]))
    assert st["ic_mean"] == pytest.approx(0.1) and st["ic_hit"] == 0.75 and st["n_quarters"] == 4


def test_informative_model_beats_base():
    p = _preds()
    m = model_metrics(p).set_index("model")
    assert m.loc["B", "ic_mean"] > 0.05 > abs(m.loc["A", "ic_mean"])
    c = compare_models(p, reps=500).iloc[0]
    assert (c["base"], c["alt"], c["nested"]) == ("A", "B", True)
    assert c["d_ic"] > 0.05 and c["d_ic_p"] < 0.01 and c["d_ic_ci_lo"] > 0
    assert c["d_oos_r2"] > 0 and c["cw_t"] > 3 and c["cw_p"] < 0.01
    # same seed, same p-values
    assert compare_models(p, reps=500).iloc[0]["d_ic_ci_lo"] == c["d_ic_ci_lo"]


def test_identical_models_show_no_gain():
    p = _preds(beta_b=0.0)
    c = compare_models(p, reps=500).iloc[0]
    assert c["d_ic"] == 0 and c["d_oos_r2"] == 0 and c["d_ic_p"] == 1


def test_clark_west_clustered():
    rng = np.random.default_rng(1)
    y = rng.normal(size=400)
    t, pv = clark_west(y, np.zeros(400), np.zeros(400), np.repeat(np.arange(20), 20))
    assert np.isnan(t) and np.isnan(pv)          # identical forecasts: no variance
    t, pv = clark_west(y, np.zeros(400), 0.5 * y, np.repeat(np.arange(20), 20))
    assert t > 5 and pv < 1e-6


def test_run_evaluation_sectors_and_holdout_guard():
    p = _preds()
    ev = run_evaluation(p, CFG)
    assert set(ev.sectors["gsector"]) == {"10", "45"}
    sc = ev.sector_comparisons
    assert {"d_ic_q"} <= set(sc.columns) and (sc["d_ic_q"] >= sc["d_ic_p"]).all()
    assert "By sector" in ev.report and "B − A" in ev.report
    late = p.assign(day0=pd.Timestamp("2024-02-01"))
    with pytest.raises(ValueError):
        run_evaluation(late, CFG)


def test_run_evaluation_scores_both_levels():
    p = _preds()
    p["pred_ind"] = p["pred"] + np.where(p["gsector"] == 10, 0.01, -0.01)
    ev = run_evaluation(p, CFG)
    assert set(ev.models["variant"]) == {"common_level", "industry_level"}
    assert set(ev.comparisons["variant"]) == {"common_level", "industry_level"}
    s = ev.sectors.pivot_table(index=["model", "gsector"], columns="variant", values="ic_mean")
    assert np.allclose(s["common_level"], s["industry_level"])   # one level within a sector
    assert "industry level" in ev.report
