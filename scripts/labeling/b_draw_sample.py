"""Labeller B: draw the 90-pair overlap set from data/qa_label_sample_full.csv (seed 7).

Stratified by year (>= 6 per year) and covering every GICS sector. Uses only the sample
file (label columns empty); never reads data/qa_labels.csv.

Usage: .venv/bin/python scripts/labeling/b_draw_sample.py OUT.csv
"""
import sys

import numpy as np
import pandas as pd

N, PER_YEAR, SEED = 90, 6, 7

d = pd.read_csv("data/qa_label_sample_full.csv", usecols=["pair_id", "gsector", "call_date"])
d["year"] = d["call_date"].str[:4].astype(int)
rng = np.random.default_rng(SEED)
d = d.iloc[rng.permutation(len(d))].reset_index(drop=True)

picked: list[int] = []
for _, g in d.groupby("year", sort=True):
    # within year: first one row per sector (in shuffled order), then fill to PER_YEAR
    first = g.drop_duplicates("gsector").index.tolist()
    rest = [i for i in g.index if i not in first]
    picked += (first + rest)[:PER_YEAR]

# make sure every sector is present overall
for s in sorted(set(d["gsector"]) - set(d.loc[picked, "gsector"])):
    picked.append(d.index[(d["gsector"] == s) & ~d.index.isin(picked)][0])

remaining = d.index[~d.index.isin(picked)]
picked += list(remaining[: N - len(picked)])
out = d.loc[picked].sort_values(["year", "pair_id"])
assert len(out) == N and out["pair_id"].is_unique
assert out["year"].value_counts().min() >= PER_YEAR
assert set(out["gsector"]) == set(d["gsector"])
out[["pair_id", "year", "gsector"]].to_csv(sys.argv[1], index=False)
print(out["year"].value_counts().sort_index().to_dict())
print(out["gsector"].value_counts().sort_index().to_dict())
