"""Labeller B: write outputs/validation/label_disagreements.csv with B's proposed resolutions.

Proposals only; labeller A's file is not changed (resolution is a team decision).
"""
import pandas as pd

P = {  # pair_id -> (evasive, non_answer, pattern, reason)
"684260_005": (0, 0, "decline of extra detail",
    "Yes/no question answered (growing in line); the declined growth-rate detail was not asked, so non_answer=0."),
"708188_035": (1, 1, "refusal plus directional remark",
    "Incremental margin explicitly not broken out; 'lower end and moving up' is margin level, not the asked incremental margin. Refusal of main ask -> both."),
"1185856_016": (1, 0, "skipped sub-question",
    "Gulf of Mexico competition for capital (one of two main asks) gets only 'benefiting from cash flow'; main ask skipped."),
"1264233_004": (1, 1, "explicit 'can't predict' with estimate",
    "Explicit 'really can't predict' / 'not going to try to anticipate' on the timeline; the lawsuit part is skipped. A's label is right."),
"1725646_020": (1, 1, "no breakdown + too early",
    "Chinese auto bookings 'not broken down'; answers China overall (easier question) and says it's too early to see the VAT effect."),
"1862805_011": (1, 0, "target reaffirmed instead of progress",
    "Asked where synergies are tracking; reply reaffirms 3-year targets and says 'I pay less attention to synergies' with no progress figure."),
"2268586_020": (0, 0, "high-level answer where analyst invited one",
    "Analyst asked 'do you already have an idea' without preempting June; naming the levers is responsive. B's 1 is too strict."),
}

a = pd.read_csv("data/qa_labels.csv", usecols=["pair_id", "evasive", "non_answer", "notes"])
b = pd.read_csv("data/qa_labels_b.csv")
m = b.merge(a, on="pair_id", suffixes=("_b", "_a"), validate="one_to_one")
d = m[(m.evasive_a != m.evasive_b) | (m.non_answer_a != m.non_answer_b)].copy()
assert set(d.pair_id) == set(P), set(d.pair_id) ^ set(P)
d["disagree_on"] = d.apply(lambda r: ",".join(l for l in ["evasive", "non_answer"]
                                                if r[f"{l}_a"] != r[f"{l}_b"]), axis=1)
d["evasive_resolved"] = d.pair_id.map(lambda p: P[p][0])
d["non_answer_resolved"] = d.pair_id.map(lambda p: P[p][1])
d["pattern"] = d.pair_id.map(lambda p: P[p][2])
d["resolution_reason"] = d.pair_id.map(lambda p: P[p][3])
cols = ["pair_id", "disagree_on", "evasive_a", "evasive_b", "evasive_resolved", "non_answer_a",
        "non_answer_b", "non_answer_resolved", "notes_a", "notes_b", "pattern", "resolution_reason"]
d[cols].to_csv("outputs/validation/label_disagreements.csv", index=False)
print(d[["pair_id", "disagree_on", "evasive_resolved", "non_answer_resolved"]].to_string(index=False))
