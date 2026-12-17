"""Put the cached Haiku judge answers next to A's and B's labels for the 27 human-check rows
(outputs/validation/label_human_check.csv: 7 A/B disagreements + 20 random). The source file is not edited;
the human columns stay empty for the reviewer.

Judge calls: `p_*` and `reason` from llm_judge_<model>.jsonl. `judge_*` = 1 when p is at or above the cutoff
that flags the same share of the 414 labelled pairs as A's base rate (p_evasive is miscalibrated, so 0.5
would flag 58% of pairs).

    .venv/bin/python scripts/f3/judge_human_check.py [--model claude-haiku-5-5]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f3common as G  # noqa: E402
import llm_judge as J  # noqa: E402

HUMAN_CHECK = G.ROOT / "outputs" / "validation" / "label_human_check.csv"


def cutoffs(j, d):
    m = d.merge(j, on="pair_id")
    return {t: float(m[f"p_{t}"].quantile(1 - m[t].mean())) for t in G.TARGETS}


def main(model):
    d = pd.read_pickle(G.CACHE / "labelled.pkl")[["pair_id", *G.TARGETS]]
    j = J.load(model)
    cut = cutoffs(j, d)
    h = pd.read_csv(HUMAN_CHECK)
    m = h.merge(j[["pair_id", "p_evasive", "p_non_answer", "reason"]], on="pair_id", how="left")
    for t in G.TARGETS:
        m[f"judge_{t}"] = (m[f"p_{t}"] >= cut[t]).astype(int)
    m = m.rename(columns={"reason": "judge_reason"})
    front = ["pair_id", "check_reason", "call_date", "gsector"]
    lab = [c for t in G.TARGETS for c in (f"{t}_a", f"{t}_b", f"judge_{t}", f"p_{t}")]
    rest = ["judge_reason", "notes_a", "notes_b", "question", "answer", "evasive_human", "non_answer_human",
            "notes_human"]
    m = m[front + lab + rest]
    out = G.OUT / f"human_check_with_judge_{model}.csv"
    m.to_csv(out, index=False)
    print("cutoffs:", {k: round(v, 3) for k, v in cut.items()})
    for t in G.TARGETS:
        for grp, g in m.groupby("check_reason"):
            print(f"{t:10s} {grp:12s} n={len(g):2d}  judge=A {(g[f'judge_{t}'] == g[f'{t}_a']).sum():2d}  "
                  f"judge=B {(g[f'judge_{t}'] == g[f'{t}_b']).sum():2d}  A=B {(g[f'{t}_a'] == g[f'{t}_b']).sum():2d}")
    dis = m[m.check_reason == "disagreement"]
    print(dis[["pair_id"] + lab].to_string(index=False))
    print(f"wrote {out.relative_to(G.ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=J.DEFAULT_MODEL)
    main(ap.parse_args().model)
