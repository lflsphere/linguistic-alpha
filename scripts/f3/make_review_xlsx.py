"""Blind human-review workbook for the 27 human-check rows, split across reviewers.

Sheet 1 "Column guide" defines every column and the labelling rules. Sheets "Reviewer 1".."Reviewer K"
hold the rows. Each of the 27 rows has one primary reviewer (stratified so each gets a similar share of A/B
disagreements and random rows). On top, each reviewer gets `overlap` rows that are the next reviewer's
primary rows (a ring, so every row is double-labelled at most once and adjacent reviewers share rows),
for human-human agreement. Overlap rows look the same as the rest; the sheet is shuffled. Which row is
primary or overlap is written to human_check_review_assignment.csv (no text). A's, B's and the judge's labels, and the row type, are left out (blind); the key
stays in human_check_with_judge_<model>.csv. score_human_check.py --xlsx reads the filled workbook back.

    .venv/bin/python scripts/f3/make_review_xlsx.py [--reviewers 4] [--overlap 3] [--seed 11]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import f3common as G  # noqa: E402
import llm_judge as J  # noqa: E402

COLS = ["pair_id", "call_date", "gsector", "question", "answer", "evasive_human", "non_answer_human", "notes_human"]
FILL = ["evasive_human", "non_answer_human", "notes_human"]
GUIDE = [
    ("pair_id", "Given", "Unique id of the Q&A pair: <transcriptid>_<pair number in the call>. Do not edit; it links your labels back."),
    ("call_date", "Given", "Date of the earnings call (YYYY-MM-DD)."),
    ("gsector", "Given", "GICS sector code of the firm (e.g. 10 Energy, 20 Industrials, 45 Information Technology)."),
    ("question", "Given", "The analyst's question, as transcribed (may be cut off)."),
    ("answer", "Given", "Management's full answer to that question (all answer turns joined; may be cut off)."),
    ("evasive_human", "Fill in: 0 or 1", "1 = the answer does not give the specific information asked for: it changes the topic, falls back on generic talking points, answers an easier question, or covers only part of a multi-part question while skipping the main ask. 0 = it engages with the question, even if the news is bad or the answer is brief."),
    ("non_answer_human", "Fill in: 0 or 1", "1 = management explicitly declines or cannot answer (\"we don't disclose\", \"too early to say\", \"we don't guide to that\", \"we'll follow up offline\"). A refusal is usually also evasive = 1; an answer can be evasive without being a refusal."),
    ("notes_human", "Optional", "Free text: why, or what made it borderline. Mark hard calls with \"borderline:\"."),
]


def split(m: pd.DataFrame, k: int, seed: int, overlap: int = 0) -> list[pd.DataFrame]:
    """One DataFrame per reviewer: COLS plus `role` (primary / overlap), shuffled."""
    rng = np.random.default_rng(seed)
    prim = [[] for _ in range(k)]
    start = 0
    for _, g in m.groupby("check_reason", sort=True):        # deal each stratum round-robin
        idx = rng.permutation(g.index.to_numpy())
        for j, ix in enumerate(idx):
            prim[(start + j) % k].append(ix)
        start = (start + len(idx)) % k
    over = [[] for _ in range(k)]
    if overlap and k > 1:
        for r in range(k):                                    # take from the next reviewer's primary rows,
            src = prim[(r + 1) % k]                            # disagreement rows first, then random
            src = sorted(src, key=lambda ix: (m.at[ix, "check_reason"] != "disagreement", rng.random()))
            over[r] = src[:overlap]
    out = []
    for r in range(k):
        p = m.loc[prim[r], COLS].assign(role="primary")
        o = m.loc[over[r], COLS].assign(role="overlap")
        d = pd.concat([p, o])
        out.append(d.iloc[rng.permutation(len(d))].reset_index(drop=True))
    return out


def build(m: pd.DataFrame, out: Path, k=4, seed=11, overlap=3):
    font, bold = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True)
    head = PatternFill("solid", fgColor="D9D9D9")
    yellow = PatternFill("solid", fgColor="FFFF00")
    thin = Border(*(Side(style="thin", color="BFBFBF"),) * 4)
    wrap = Alignment(wrap_text=True, vertical="top")
    wb = Workbook()
    g = wb.active
    g.title = "Column guide"
    g["A1"] = "F3 human check: blind labelling of earnings-call Q&A pairs"
    g["A1"].font = Font(name="Arial", size=12, bold=True)
    notes = [
        f"Each reviewer labels the rows on their own sheet (Reviewer 1..{k}). Fill only the yellow cells.",
        "Judge each pair only from its question and answer. Other raters' labels are deliberately not shown.",
        "Some pairs appear on two reviewers' sheets (to measure agreement): label them on your own, without comparing.",
        "Do not edit, sort, add or delete rows, and do not rename sheets; pair_id links the labels back.",
        "Enter 0 or 1 (drop-down). Leave a cell blank if you skip a row; blank rows are ignored.",
    ]
    for r, t in enumerate(notes, 2):
        g.cell(r, 1, t).font = font
    r0 = len(notes) + 3
    for c, h in enumerate(["Column", "Type", "Definition"], 1):
        x = g.cell(r0, c, h); x.font, x.fill, x.border = bold, head, thin
    for i, row in enumerate(GUIDE, r0 + 1):
        for c, v in enumerate(row, 1):
            x = g.cell(i, c, v); x.font, x.alignment, x.border = font, wrap, thin
            if c == 2 and v.startswith("Fill"):
                x.fill = yellow
    ex = r0 + len(GUIDE) + 2
    g.cell(ex, 1, "Example of a filled row (format only; not one of the pairs to label):").font = bold
    sample = ["1234567_012", "2019-10-24", "45", "Can you quantify the margin impact of the new tariffs?",
              "We don't break that out, but we feel good about our ability to offset it over time.", 1, 1,
              "declines to quantify; says 'we don't break that out'"]
    for c, (h, v) in enumerate(zip(COLS, sample), 1):
        hx = g.cell(ex + 1, c, h); hx.font, hx.fill, hx.border = bold, head, thin
        vx = g.cell(ex + 2, c, v); vx.font, vx.alignment, vx.border = font, wrap, thin
    for col, w in zip("ABCDEFGH", (18, 16, 100, 40, 40, 14, 16, 30)):
        g.column_dimensions[col].width = w
    parts = split(m, k, seed, overlap)
    for n, p in enumerate(parts, 1):
        s = wb.create_sheet(f"Reviewer {n}")
        for c, h in enumerate(COLS, 1):
            x = s.cell(1, c, h); x.font, x.fill, x.border = bold, head, thin
        dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True, showErrorMessage=True,
                            errorTitle="0 or 1", error="Enter 0 or 1, or leave blank.")
        s.add_data_validation(dv)
        for i, row in enumerate(p.itertuples(index=False), 2):
            for c, (h, v) in enumerate(zip(COLS, row[:len(COLS)]), 1):
                v = "" if pd.isna(v) else v
                x = s.cell(i, c, str(v) if h in ("pair_id", "call_date", "gsector") else v)
                x.font, x.alignment, x.border = font, wrap, thin
                if h in FILL:
                    x.value = None
                    x.fill = yellow
            dv.add(f"F{i}:G{i}")
        for col, w in zip("ABCDEFGH", (14, 12, 9, 55, 80, 13, 16, 30)):
            s.column_dimensions[col].width = w
        s.freeze_panes = "B2"
    wb.save(out)
    return parts


def assignment(parts) -> pd.DataFrame:
    return pd.concat([p[["pair_id", "role"]].assign(reviewer=f"Reviewer {n}") for n, p in enumerate(parts, 1)],
                     ignore_index=True)


def main(model, k, seed, overlap):
    m = pd.read_csv(G.OUT / f"human_check_with_judge_{model}.csv", dtype={"pair_id": str})
    out = G.OUT / "human_check_review.xlsx"
    parts = build(m, out, k, seed, overlap)
    assignment(parts).to_csv(G.OUT / "human_check_review_assignment.csv", index=False)
    key = m.set_index("pair_id")["check_reason"]
    for n, p in enumerate(parts, 1):
        print(f"Reviewer {n}: {len(p)} rows ({(p.role == 'primary').sum()} primary, {(p.role == 'overlap').sum()} overlap), "
              f"{key[p.pair_id].value_counts().to_dict()}")
    print(f"wrote {out.relative_to(G.ROOT)} and human_check_review_assignment.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=J.DEFAULT_MODEL)
    ap.add_argument("--reviewers", type=int, default=4)
    ap.add_argument("--overlap", type=int, default=3)
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    main(a.model, a.reviewers, a.seed, a.overlap)
