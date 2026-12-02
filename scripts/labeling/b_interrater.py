"""Labeller B: inter-rater agreement between data/qa_labels.csv (A) and data/qa_labels_b.csv (B).

Writes outputs/validation/label_interrater.csv and label_disagreements.csv (with an empty
proposed-resolution column that b_resolve fills). Never modifies A's file.
"""
import pandas as pd
from sklearn.metrics import cohen_kappa_score

a = pd.read_csv("data/qa_labels.csv", usecols=["pair_id", "evasive", "non_answer", "notes"])
b = pd.read_csv("data/qa_labels_b.csv")
m = b.merge(a, on="pair_id", suffixes=("_b", "_a"), how="left", validate="one_to_one")
missing = m["evasive_a"].isna().sum()
assert missing == 0, f"{missing} pair_ids not labelled by A"

rows = []
for lab in ["evasive", "non_answer"]:
    ya, yb = m[f"{lab}_a"].astype(int), m[f"{lab}_b"].astype(int)
    rows.append(dict(label=lab, n=len(m), kappa=round(cohen_kappa_score(ya, yb), 3),
                     raw_agreement=round((ya == yb).mean(), 3),
                     n1_a=int(ya.sum()), n1_b=int(yb.sum()),
                     base_rate_a=round(ya.mean(), 3), base_rate_b=round(yb.mean(), 3),
                     n_a1_b0=int(((ya == 1) & (yb == 0)).sum()),
                     n_a0_b1=int(((ya == 0) & (yb == 1)).sum())))
pd.DataFrame(rows).to_csv("outputs/validation/label_interrater.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))

dis = m[(m.evasive_a != m.evasive_b) | (m.non_answer_a != m.non_answer_b)].copy()
dis = dis[["pair_id", "evasive_a", "evasive_b", "non_answer_a", "non_answer_b", "notes_a", "notes_b"]]
dis.to_csv("/dev/stdout", index=False)
