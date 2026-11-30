"""la backtest: weekly cohorts, long-short spread, language-only signal, cost grid."""

import numpy as np
import pandas as pd
import pytest

from linguistic_alpha.evaluation.backtest import cohorts, long_short, settings, signals

CFG = {"split": {"holdout_start": "2024-01-01"}}


def _preds(weeks=30, per_week=50, seed=0):
    rng = np.random.default_rng(seed)
    day0 = np.concatenate([pd.date_range(pd.Timestamp("2016-01-04") + pd.Timedelta(weeks=w),
                                         periods=per_week, freq="2h") for w in range(weeks)])
    n = len(day0)
    s = rng.normal(size=n)
    y = 0.01 * s + rng.normal(0, 0.03, n)
    base = pd.DataFrame({"keydevid": np.arange(n), "target": "car_2_20", "leg": "main",
                         "estimator": "enet", "day0": day0, "y": y})
    a = base.assign(model="A", pred=rng.normal(0, 0.01, n))
    b = base.assign(model="B", pred=a["pred"] + 0.01 * s)
    p = pd.concat([a, b], ignore_index=True)
    p["pred_ind"] = p["pred"] + 0.001
    return p


def test_signals_include_language_only_and_both_variants():
    sig = signals(_preds())
    assert set(sig["signal"]) == {"A", "B", "L"} and set(sig["variant"]) == {
        "common_level", "industry_level"}
    w = sig[sig["variant"] == "common_level"].pivot_table(index="keydevid", columns="signal",
                                                          values="value")
    assert np.allclose(w["L"], w["B"] - w["A"])


def test_cohort_spread_and_minimum_size():
    sig = pd.DataFrame({"target": "t", "leg": "main", "estimator": "ols",
                        "variant": "common_level", "signal": "B", "keydevid": range(12),
                        "day0": pd.Timestamp("2016-01-05"), "value": np.arange(12.0),
                        "y": np.arange(12.0) / 100})
    c = cohorts(sig, 0.25, 10).iloc[0]
    assert c["n_long"] == 3 and c["n_short"] == 3
    assert c["gross"] == pytest.approx((np.mean([9, 10, 11]) - np.mean([0, 1, 2])) / 100)
    assert cohorts(sig, 0.25, 13).empty                     # too few events that week


def test_long_short_profits_from_informative_signal_and_costs_bite():
    bt = long_short(_preds(), CFG)
    s = bt.summary
    g = s[(s["variant"] == "common_level") & (s["bps_per_side"] == 0)
          & (s["borrow_bps_annual"] == 0)].set_index("signal")
    assert g.loc["B", "mean_bps"] > 100 and g.loc["B", "t_nw"] > 3
    assert abs(g.loc["A", "t_nw"]) < 3
    b = s[(s["signal"] == "B") & (s["variant"] == "common_level") & (s["borrow_bps_annual"] == 0)]
    b = b.set_index("bps_per_side")["mean_bps"]
    assert b[0] - b[10] == pytest.approx(40)                # 4 sides x 10 bps
    assert g.loc["B", "breakeven_bps_per_side"] == pytest.approx(g.loc["B", "mean_bps"] / 4)
    assert "Net of costs" in bt.report


def test_fallback_cost_joins_the_grid_and_holdout_guard():
    s = settings({"backtest": {"costs": {"fallback_bps_per_side": 7.5}}})
    assert 7.5 in s["bps_per_side"]
    with pytest.raises(ValueError):
        long_short(_preds().assign(day0=pd.Timestamp("2024-03-01")), CFG)


def test_constant_signal_week_is_not_traded():
    sig = pd.DataFrame({"target": "t", "leg": "main", "estimator": "lasso",
                        "variant": "common_level", "signal": "L", "keydevid": range(12),
                        "day0": pd.Timestamp("2016-01-05"), "value": 0.0,
                        "y": np.arange(12.0) / 100})
    assert cohorts(sig, 0.2, 10).empty


def test_finbert_leg_signals():
    p = _preds()
    extra = p[p["model"] == "B"].assign(model="C_alone@tone")
    sig = signals(pd.concat([p, extra], ignore_index=True))
    assert {"C_alone@tone", "L_finbert@tone"} <= set(sig["signal"])
