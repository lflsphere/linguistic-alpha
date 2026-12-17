"""Merge labeller A's labels (pair_id|evasive|non_answer|notes) into the sample and write data/qa_labels.csv.

Applies the second-pass changes listed in SECOND_PASS and prints base rates for the report.
Run from the repo root: .venv/bin/python scripts/labeling/finalize_labels.py <labels.psv>
"""
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SECOND_PASS = {  # pair_id: (evasive, non_answer, note)
    "1063340_002": (0, 1, "borderline: \"wouldn't want to project with any level of certainty\", though answers that visibility depends on December"),
    "1784402_002": (1, 1, "asked how much Apex/Sims bookings were realised; no amount, \"that's all I can really tell you because it's just early days\""),
    "2192038_003": (0, 0, "borderline: confirms the 2021 headwind and that lapping it will help in 2022; size and offsets not quantified"),
    "1862805_011": (0, 0, "borderline: says CapEx and cost synergy targets are achievable/realistic, but gives no progress figure"),
    "2418386_013": (0, 1, "borderline: gives the 55-65% payout range and balance-sheet priority; \"don't want to get ahead of our Board\" on growth"),
}

def main(psv: str) -> None:
    s = pd.read_csv(ROOT / "data/qa_label_sample_full.csv", dtype={"gvkey": str, "gsector": str})
    l = pd.read_csv(psv, sep="|", header=None, names=["pair_id", "evasive", "non_answer", "notes"],
                    dtype={"pair_id": str}, keep_default_na=False)
    assert l.pair_id.is_unique and list(l.pair_id) == list(s.pair_id)
    for pid, (e, n, note) in SECOND_PASS.items():
        i = l.index[l.pair_id == pid][0]
        l.loc[i, ["evasive", "non_answer", "notes"]] = [e, n, note]
    out = s.drop(columns=["evasive", "non_answer", "notes"]).merge(l, on="pair_id")
    out[["evasive", "non_answer"]] = out[["evasive", "non_answer"]].astype(int)
    assert out[["evasive", "non_answer"]].isin([0, 1]).all().all()
    assert not out[["evasive", "non_answer"]].isna().any().any()
    pos = (out.evasive == 1) | (out.non_answer == 1)
    assert (out.loc[pos, "notes"].str.len() > 0).all()
    out.to_csv(ROOT / "data/qa_labels.csv", index=False)
    out["year"] = out.call_date.str[:4]
    print("n", len(out), "| evasive", out.evasive.sum(), f"({out.evasive.mean():.1%})",
          "| non_answer", out.non_answer.sum(), f"({out.non_answer.mean():.1%})",
          "| borderline", out.notes.str.startswith("borderline").sum(),
          "| truncated", out.notes.str.contains("truncated").sum())
    print(pd.crosstab(out.evasive, out.non_answer))
    for k in ["year", "gsector"]:
        t = out.groupby(k).agg(n=("pair_id", "size"), evasive=("evasive", "mean"), non_answer=("non_answer", "mean"))
        print(t.round(3).to_string())

if __name__ == "__main__":
    main(sys.argv[1])
