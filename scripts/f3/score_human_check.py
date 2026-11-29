"""Score the judge, A and B against the human labels filled into the review CSV written by
judge_human_check.py. Rows with empty human columns are skipped, so a partial pass works.

    .venv/bin/python scripts/f3/score_human_check.py [--model claude-haiku-5-5]
    .venv/bin/python scripts/f3/score_human_check.py --xlsx outputs/validation/f3_relevance/human_check_review.xlsx

Writes human_check_scores_<model>.csv (no transcript text). With 27 rows, read the counts, not the decimals.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f3common as G  # noqa: E402
import llm_judge as J  # noqa: E402


def score(m: pd.DataFrame) -> pd.DataFrame:
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    rows = []
    for t in G.TARGETS:
        h = pd.to_numeric(m[f"{t}_human"], errors="coerce")
        ok = h.isin([0, 1])
        for grp in ("all", *sorted(m.loc[ok, "check_reason"].unique())):
            sel = ok & ((m["check_reason"] == grp) if grp != "all" else True)
            y = h[sel].astype(int)
            if y.empty:
                continue
            for rater, col in (("A", f"{t}_a"), ("B", f"{t}_b"), ("judge", f"judge_{t}")):
                x = m.loc[sel, col].astype(int)
                kappa = cohen_kappa_score(y, x) if y.nunique() > 1 or x.nunique() > 1 else np.nan
                rows.append(dict(target=t, rows=grp, rater=rater, n=len(y), n_pos_human=int(y.sum()),
                                 agree=int((x == y).sum()), false_pos=int(((x == 1) & (y == 0)).sum()),
                                 false_neg=int(((x == 0) & (y == 1)).sum()), kappa=kappa))
            p = m.loc[sel, f"p_{t}"]
            rows.append(dict(target=t, rows=grp, rater="judge p (AUC)", n=len(y), n_pos_human=int(y.sum()),
                             auc=roc_auc_score(y, p) if y.nunique() > 1 else np.nan))
    return pd.DataFrame(rows)


HUMAN = ["evasive_human", "non_answer_human", "notes_human"]


def from_xlsx(key: pd.DataFrame, xlsx) -> pd.DataFrame:
    """Merge the human columns of every 'Reviewer N' sheet into the key (A/B/judge) on pair_id."""
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype={"pair_id": str})
    h = pd.concat([df.assign(reviewer=name) for name, df in sheets.items() if name.startswith("Reviewer")],
                  ignore_index=True)[["pair_id", "reviewer", *HUMAN]]
    dup = h["pair_id"].duplicated(keep=False)
    if dup.any():
        sys.exit(f"pair_id on more than one reviewer sheet: {sorted(h.loc[dup, 'pair_id'].unique())}")
    return key.drop(columns=HUMAN, errors="ignore").merge(h, on="pair_id", how="left")


def main(model, xlsx=None):
    f = G.OUT / f"human_check_with_judge_{model}.csv"
    m = pd.read_csv(f, dtype={"pair_id": str})
    if xlsx:
        m = from_xlsx(m, xlsx)
    n_done = {t: int(pd.to_numeric(m[f"{t}_human"], errors="coerce").isin([0, 1]).sum()) for t in G.TARGETS}
    print("human labels filled:", n_done, "of", len(m))
    if not any(n_done.values()):
        sys.exit("no human labels yet: fill evasive_human / non_answer_human with 0 or 1")
    res = score(m)
    res.to_csv(G.OUT / f"human_check_scores_{model}.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=J.DEFAULT_MODEL)
    ap.add_argument("--xlsx", help="filled review workbook from make_review_xlsx.py")
    a = ap.parse_args()
    main(a.model, a.xlsx)
