"""la model: FE demeaning, unpenalised controls, penalties from inner folds, walk-forward run."""

import numpy as np
import pandas as pd
import pytest

from linguistic_alpha.models.regression import Prep, add_resid_terms, fit_predict, prepare
from linguistic_alpha.models.selection import build_panel, run_selection
from linguistic_alpha.models.specs import ModelSpec
from linguistic_alpha.models.walkforward import run_models

A = ["sue_ts", "size", "car_m1_1"]


def _window(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    q = rng.choice(["2015Q1", "2015Q2", "2015Q3", "2015Q4"], n, p=[0.1, 0.3, 0.3, 0.3])
    ind = rng.choice(["10", "20", "45", "60"], n, p=[0.5, 0.3, 0.15, 0.05])
    qfx = pd.Series({"2015Q1": 0.02, "2015Q2": -0.01, "2015Q3": 0.0, "2015Q4": 0.03})
    ifx = pd.Series({"10": 0.01, "20": -0.02, "45": 0.04, "60": 0.0})
    d = pd.DataFrame({"quarter": q, "gsector": ind, "sue_ts": rng.normal(size=n),
                      "size": rng.normal(size=n) + (ind == "45"), "car_m1_1": rng.normal(size=n),
                      "sig": rng.normal(size=n), "noise1": rng.normal(size=n),
                      "noise2": rng.normal(size=n)})
    d["car_2_20"] = (0.01 * d["sue_ts"] + 0.02 * d["sig"] + qfx[q].to_numpy() + ifx[ind].to_numpy()
                     + rng.normal(0, 0.05, n))
    return d


def _cfg(**run):
    return {"models": {"run": {"industry": "gsector", "target_winsor": [0, 1], **run}}}


def test_demeaning_equals_unpenalised_dummies():
    d = _window()
    spec = ModelSpec("B", "car_2_20", tuple(A + ["sig", "noise1"]))
    _, coef, _ = fit_predict(d, d.head(5), spec, A, "ols", _cfg())
    X = pd.get_dummies(d[["gsector", "quarter"]], drop_first=True, dtype=float)
    X = np.column_stack([np.ones(len(d)), d[A + ["sig", "noise1"]], X])
    b = np.linalg.lstsq(X, d["car_2_20"].to_numpy(), rcond=None)[0]
    assert np.allclose(coef[A + ["sig", "noise1"]].to_numpy(), b[1:6], atol=1e-8)


def test_model_a_is_ols_under_every_estimator_and_controls_unpenalised():
    d = _window()
    test = _window(seed=1).head(200)
    a = ModelSpec("A", "car_2_20", tuple(A))
    preds = [fit_predict(d, test, a, A, e, _cfg())[0] for e in ("ols", "lasso", "ridge", "enet")]
    for p in preds[1:]:
        assert np.allclose(p, preds[0])
    # a huge ridge penalty shrinks language to ~0 and leaves the controls at Model A's OLS
    f = prepare(d, A, ["sig", "noise1"], "car_2_20", "gsector")
    beta = f.path_coefs("ridge", np.array([1e12]), 0.0)[:, 0]
    a_only = prepare(d, A, [], "car_2_20", "gsector")
    assert np.abs(beta).max() < 1e-8
    assert np.allclose(f.coefficients(beta)[A], a_only.coefficients(np.zeros(0))[A], atol=1e-10)
    # ridge at zero penalty is OLS
    b0 = f.path_coefs("ridge", np.array([0.0]), 0.0)[:, 0]
    assert np.allclose(b0, f.path_coefs("ols", np.zeros(1), 0.0)[:, 0])


def test_penalised_fit_uses_inner_folds_never_the_test_target():
    d = _window(n=2000)
    test = _window(seed=3).head(300)
    spec = ModelSpec("B", "car_2_20", tuple(A + ["sig", "noise1", "noise2"]))
    q = d["quarter"]
    folds = [(d.index[q < v], d.index[q == v]) for v in ("2015Q3", "2015Q4")]
    p1, coef, info = fit_predict(d, test, spec, A, "lasso", _cfg(), folds)
    test2 = test.assign(car_2_20=99.0)
    p2, _, _ = fit_predict(d, test2, spec, A, "lasso", _cfg(), folds)
    assert np.allclose(p1, p2)
    assert coef["sig"] > 0.01 and info["n_nonzero"] >= 1
    assert abs(coef["noise1"]) < abs(coef["sig"]) / 3


def test_unseen_industry_and_missing_values_predict():
    d = _window()
    test = _window(seed=4).head(50).copy()
    test.loc[test.index[:5], "gsector"] = "99"           # first seen in the test block
    test.loc[test.index[5:10], "sig"] = np.nan
    spec = ModelSpec("B", "car_2_20", tuple(A + ["sig"]))
    p, _, _ = fit_predict(d, test, spec, A, "ridge", _cfg(),
                          [(d.index[d["quarter"] < "2015Q4"], d.index[d["quarter"] == "2015Q4"])])
    assert np.isfinite(p).all()


def test_prep_two_way_residuals_have_zero_group_means():
    d = _window()
    _, r = Prep.fit(d, ["size", "sig"], "car_2_20", "gsector")
    for g in ("gsector", "quarter"):
        assert r.groupby(d[g]).mean().abs().max().max() < 1e-8


def test_tone_resid_is_orthogonal_to_release_metrics_in_training():
    rng = np.random.default_rng(5)
    n = 500
    tr = pd.DataFrame({"rev_sue": rng.normal(size=n), "guidance_change": rng.choice([-1, 0, 1], n)})
    tr["tone_call"] = 0.5 * tr["rev_sue"] + rng.normal(size=n)
    te = tr.head(20).copy()
    tr2, te2 = add_resid_terms(tr, te, ["rev_sue", "guidance_change"])
    assert abs(np.corrcoef(tr2["tone_resid"], tr2["rev_sue"])[0, 1]) < 1e-10
    assert np.allclose(te2["tone_resid"], tr2["tone_resid"].head(20))
    assert "finbert_tone_resid" not in tr2


def _panel_cfg():
    rng = np.random.default_rng(7)
    q = pd.period_range("2014Q1", "2018Q4", freq="Q")
    day0 = np.concatenate([pd.date_range(pd.Timestamp(p.start_time) + pd.Timedelta(days=20),
                                         periods=200, freq="4h") for p in q])
    n = len(day0)
    ev = pd.DataFrame({"keydevid": np.arange(n), "day0": day0,
                       "gsector": rng.choice([10, 20, 45], n)})
    sig = rng.normal(size=n)
    y = 0.02 * sig + rng.normal(0, 0.05, n)
    tg = pd.DataFrame({"keydevid": ev["keydevid"], "car_2_20": y})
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
                      "estimators": {"primary": ["ols", "lasso", "ridge", "enet"]},
                      "measures": {"dictionary": ["tone_prepared", "hedging"],
                                   "interactions": ["tone_resid"], "finbert": ["finbert_tone_prepared"],
                                   "finbert_interactions": [], "later": []},
                      "run": {"n_alphas": 10}},
           "selection": {"targets": ["car_2_20"]}}
    return build_panel(ev, tg, ctl, [ft], cfg), cfg


def test_run_models_walk_forward():
    panel, cfg = _panel_cfg()
    sel = run_selection(panel, cfg).table
    run = run_models(panel, cfg, sel)
    p, t = run.predictions, run.tuning
    assert set(p["model"]) == {"A", "B"}                       # no FinBERT -> no C, C_alone
    assert any("FinBERT" in s for s in run.skipped)
    assert p["quarter"].max() < "2018Q1" and t["window"].nunique() == 4
    assert set(p["leg"]) == {"main", "comparison"}
    assert np.allclose(p["pred_ind"], p["pred"] + p["ind_level"])
    assert p.groupby(["window", "gsector"])["ind_level"].nunique().max() == 1
    # Model A is identical under every estimator
    a = p[(p["model"] == "A") & (p["leg"] == "main")].pivot_table(
        index=["keydevid", "window"], columns="estimator", values="pred")
    assert np.allclose(a.to_numpy(), a[["ols"]].to_numpy())
    # B's language is within la select's kept set for the same test block
    for _, x in t[t["model"] == "B"].iterrows():
        kept = set(sel.loc[(sel["test_start"] == x["test_start"]) & sel["kept"], "feature"])
        assert set(filter(None, x["language"].split(","))) <= kept
    with pytest.raises(AssertionError):
        run_models(panel.assign(day0=pd.Timestamp("2019-01-02")), cfg, sel)


def test_both_prediction_levels():
    d = _window()
    row = d.head(1)
    test = pd.concat([row.assign(gsector="10"), row.assign(gsector="45")], ignore_index=True)
    a = ModelSpec("A", "car_2_20", tuple(A))
    p, _, _, off = fit_predict(d, test, a, A, "ols", _cfg(), with_industry_level=True)
    p3, _, _ = fit_predict(d, test, a, A, "ols", _cfg())
    assert np.allclose(p, p3)                                # common level unchanged
    # regressors are still demeaned by industry; the offset is the target's own industry level
    assert off[1] - off[0] == pytest.approx(0.03, abs=0.01)  # true effect gap 0.04 - 0.01
    assert abs(p[1] - p[0]) < 0.01


def test_two_finbert_legs_run_c_and_c_alone_each():
    from linguistic_alpha.models.specs import comparisons

    panel, cfg = _panel_cfg()
    rng = np.random.default_rng(3)
    n = len(panel)
    for leg, scale in (("prosus", 1.0), ("tone", 0.2)):
        panel[f"finbert_tone_prepared@{leg}"] = scale * panel["tone_prepared"] + rng.normal(size=n)
        panel[f"finbert_tone_answers@{leg}"] = rng.normal(size=n)
    sel = run_selection(panel, cfg).table
    assert {"finbert@prosus", "finbert@tone"} <= set(sel["group"])
    run = run_models(panel, cfg, sel)
    have = set(run.predictions["model"])
    assert have == {"A", "B", "C@prosus", "C_alone@prosus", "C@tone", "C_alone@tone"}
    t = run.tuning
    for _, x in t[t["model"].str.startswith("C@")].iterrows():   # C nests B in every window
        b = t[(t["model"] == "B") & (t["window"] == x["window"]) & (t["leg"] == x["leg"])
              & (t["estimator"] == x["estimator"])]["language"].iloc[0]
        assert x["language"].startswith(b)
    c = comparisons(have)
    assert ("B", "C@tone", True) in c and ("B", "C_alone@prosus", False) in c
    assert ("C@prosus", "C@tone", False) in c and ("C_alone@prosus", "C_alone@tone", False) in c
