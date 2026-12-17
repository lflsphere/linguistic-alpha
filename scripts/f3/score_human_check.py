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


def read_sheets(xlsx, assignment=None) -> pd.DataFrame:
    """Long table: one row per (pair_id, reviewer) with the human columns and role (primary / overlap)."""
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype={"pair_id": str})
    h = pd.concat([df.assign(reviewer=name) for name, df in sheets.items() if name.startswith("Reviewer")],
                  ignore_index=True)[["pair_id", "reviewer", *HUMAN]]
    if assignment is None:
        assignment = Path(xlsx).with_name(Path(xlsx).stem + "_assignment.csv")
    if Path(assignment).exists():
        a = pd.read_csv(assignment, dtype={"pair_id": str})
        h = h.merge(a, on=["pair_id", "reviewer"], how="left")
    else:
        h["role"] = np.where(h["pair_id"].duplicated(), "overlap", "primary")
    return h


def from_xlsx(key: pd.DataFrame, xlsx, assignment=None) -> pd.DataFrame:
    """One human label per pair for scoring the raters: the primary reviewer's, else the overlap reviewer's."""
    h = read_sheets(xlsx, assignment)
    h["_filled"] = sum(pd.to_numeric(h[c], errors="coerce").isin([0, 1]) for c in HUMAN[:2])
    h = h.sort_values(["pair_id", "_filled", "role"], ascending=[True, False, False])  # primary > overlap
    one = h.drop_duplicates("pair_id").drop(columns="_filled")
    return key.drop(columns=HUMAN, errors="ignore").merge(one, on="pair_id", how="left")


def agreement(h: pd.DataFrame) -> pd.DataFrame:
    """Human-human agreement on double-labelled pairs, per label."""
    from sklearn.metrics import cohen_kappa_score
    rows = []
    for t in G.TARGETS:
        c = f"{t}_human"
        x = h.assign(v=pd.to_numeric(h[c], errors="coerce")).dropna(subset=["v"])
        w = x.pivot_table(index="pair_id", columns="role", values="v", aggfunc="first")
        if not {"primary", "overlap"} <= set(w.columns):
            continue
        w = w.dropna(subset=["primary", "overlap"])
        if w.empty:
            continue
        a, b = w["primary"].astype(int), w["overlap"].astype(int)
        k = cohen_kappa_score(a, b) if a.nunique() > 1 or b.nunique() > 1 else np.nan
        rows.append(dict(target=t, rows="overlap pairs", rater="human vs human", n=len(w),
                         n_pos_human=int(a.sum() + b.sum()), agree=int((a == b).sum()), kappa=k))
    return pd.DataFrame(rows)


def main(model, xlsx=None, assignment=None):
    f = G.OUT / f"human_check_with_judge_{model}.csv"
    m = pd.read_csv(f, dtype={"pair_id": str})
    hh = pd.DataFrame()
    if xlsx:
        assignment = assignment or (G.OUT / "human_check_review_assignment.csv")
        hh = agreement(read_sheets(xlsx, assignment))
        m = from_xlsx(m, xlsx, assignment)
    n_done = {t: int(pd.to_numeric(m[f"{t}_human"], errors="coerce").isin([0, 1]).sum()) for t in G.TARGETS}
    print("human labels filled:", n_done, "of", len(m))
    if not any(n_done.values()):
        sys.exit("no human labels yet: fill evasive_human / non_answer_human with 0 or 1")
    res = pd.concat([score(m), hh], ignore_index=True)
    res.to_csv(G.OUT / f"human_check_scores_{model}.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=J.DEFAULT_MODEL)
    ap.add_argument("--xlsx", help="filled review workbook from make_review_xlsx.py")
    ap.add_argument("--assignment", help="primary/overlap map (default: human_check_review_assignment.csv)")
    a = ap.parse_args()
    main(a.model, a.xlsx, a.assignment)
