"""
Feature significance and best-model-vs-baseline detail for the CD results.

1. Significance: OLS of the ranked target (rank / n, as the models are trained) on the standardised
   B* set (16 controls + 9 LM) and the C* set (16 controls + 13 FinBERT), TRAINING calls only,
   with firm-clustered standard errors. Same preprocessing as the models (winsorise, impute, scale).
2. Holdout detail for Model A and the best text models: mean CAR[+2,+20] by prediction quintile.

Usage: PYTHONPATH=src:. python cd_feature_significance.py   ->  cd_results/cd_feature_significance.json
"""
import json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
import cv_protocol as P
import it_model_c_finbert as C

R = json.load(open("cd_results/cd_cv_protocol_results.json"))
fb = pd.read_parquet("cd_results/finbert_features.parquet")
out = {}
for opt, fn in zip(R, ["model_table_opt1.parquet", "model_table_opt2.parquet"]):
    df = pd.read_parquet(f"cd_results/{fn}")
    df["call_date"] = pd.to_datetime(df["call_date"])
    df = df.merge(fb, on="transcriptid", how="left")
    df = df[df[P.TARGET].notna()]
    train = df[df["call_date"] <= P.TRAIN_END - pd.Timedelta(days=P.PURGE_DAYS)].reset_index(drop=True)
    test = df[df["call_date"] > P.TRAIN_END].reset_index(drop=True)
    base = [c for c in P.CONTROLS if c in df]
    sig = {}
    for name, extra in [("LM (B* spec)", P.LM), ("FinBERT (C* spec)", P.FB)]:
        feats = base + extra
        X, _, _, _ = C.preprocess(train, test, feats)
        y = stats.rankdata(train[P.TARGET].values) / len(train)
        m = sm.OLS(y, sm.add_constant(X)).fit(cov_type="cluster", cov_kwds={"groups": train["permno"].values})
        sig[name] = [{"feature": f, "coef": float(m.params[i + 1]), "t": float(m.tvalues[i + 1]),
                      "p": float(m.pvalues[i + 1]), "text": f in extra} for i, f in enumerate(feats)]
    # holdout quintiles for A, the CV-selected B and C, and the fixed B*, C*
    pool, y_te = P.algos(), test[P.TARGET].values
    quint = {}
    for key, feats in [("A", base), ("B*", base + P.LM), ("C*", base + P.FB)]:
        p = P.fit_pred(train, test, P.fixed(feats), pool[R[opt][key]["algo"]])
        q = pd.qcut(pd.Series(p).rank(method="first"), 5, labels=False)
        quint[key] = [round(float(v), 5) for v in pd.Series(y_te).groupby(q.values).mean()]
    for key in ["B", "C"]:
        sel = R[opt][key]
        fs = next(s for s in R[opt]["forward_selection"][key[0]])  # base step
        added = [s["added"] for s in R[opt]["forward_selection"][key[0]] if s["added"]]
        if sel["selected"].endswith("forward selection"):
            p = P.fit_pred(train, test, P.fixed(base + added), pool[sel["algo"]])
            q = pd.qcut(pd.Series(p).rank(method="first"), 5, labels=False)
            quint[key] = [round(float(v), 5) for v in pd.Series(y_te).groupby(q.values).mean()]
    out[opt] = {"n_train": len(train), "n_firms_train": int(train["permno"].nunique()),
                "significance": sig, "holdout_quintile_mean_car": quint}
json.dump(out, open("cd_results/cd_feature_significance.json", "w"), indent=2)
for opt, v in out.items():
    print(opt)
    for name, rows in v["significance"].items():
        print(" ", name)
        for r in rows:
            if r["text"] or abs(r["t"]) > 1.96:
                print(f"    {r['feature']:24s} t={r['t']:+6.2f} p={r['p']:.3f}{'  (control)' if not r['text'] else ''}")
    print("  quintiles", v["holdout_quintile_mean_car"])
