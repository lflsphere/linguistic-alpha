"""Labeller B: build the human-check sheet: all A/B disagreements plus 20 random agreed pairs.

The 20 are drawn with seed 20261126 from the overlap pairs where A and B agree on both labels,
so the human sees each pair's two label sets. Human columns are left blank.
Writes outputs/validation/label_human_check.csv.
"""
import pandas as pd

N_RANDOM, SEED = 20, 20261126
a = pd.read_csv("data/qa_labels.csv", usecols=["pair_id", "evasive", "non_answer", "notes"])
b = pd.read_csv("data/qa_labels_b.csv")
s = pd.read_csv("data/qa_label_sample_full.csv", usecols=["pair_id", "call_date", "gsector", "question", "answer"])
m = b.merge(a, on="pair_id", suffixes=("_b", "_a"), validate="one_to_one")
dis = (m.evasive_a != m.evasive_b) | (m.non_answer_a != m.non_answer_b)
rand = m[~dis].sample(N_RANDOM, random_state=SEED)
out = pd.concat([m[dis].assign(check_reason="disagreement"), rand.assign(check_reason="random")])
out = out.merge(s, on="pair_id", validate="one_to_one")
for c in ["evasive_human", "non_answer_human", "notes_human"]:
    out[c] = ""
cols = ["pair_id", "check_reason", "call_date", "gsector", "question", "answer",
        "evasive_a", "evasive_b", "non_answer_a", "non_answer_b", "notes_a", "notes_b",
        "evasive_human", "non_answer_human", "notes_human"]
out[cols].to_csv("outputs/validation/label_human_check.csv", index=False)
r = out[out.check_reason == "random"]
print(r[["pair_id", "call_date", "evasive_a", "non_answer_a"]].to_string(index=False))
print("random 1s: evasive", int(r.evasive_a.sum()), "non_answer", int(r.non_answer_a.sum()),
      "| years", r.call_date.str[:4].nunique(), "| sectors", r.gsector.nunique())
