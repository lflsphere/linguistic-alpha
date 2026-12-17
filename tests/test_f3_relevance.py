"""Agent G's F3 relevance helpers (scripts/f3/): no model download, no labels, no API call."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

F3 = Path(__file__).resolve().parents[1] / "scripts" / "f3"
sys.path.insert(0, str(F3))
pytest.importorskip("sklearn")
G = pytest.importorskip("f3common")
import cross_scores as X  # noqa: E402
import label_plan as LP  # noqa: E402
import llm_judge as J  # noqa: E402
import pair_features as P  # noqa: E402


def test_refusal_and_deferral_cues():
    f = P.pair_features("How much did pricing contribute? And what's the margin?",
                        "We don't disclose that and we'll follow up offline.")
    assert f["a_refuse"] >= 1 and f["a_defer"] >= 1
    assert f["q_number"] == 1 and f["num_q_no_num"] == 1 and f["q_qmarks"] == 2
    g = P.pair_features("How much did pricing contribute?", "Pricing added about 3% or $40 million in Q2.")
    assert g["a_refuse"] == 0 and g["a_any_number"] == 1 and g["a_spec_p100"] > f["a_spec_p100"]


def test_feature_names_stable_and_frame():
    df = pd.DataFrame({"q_anon": ["Is it up?", ""], "a_anon": ["Yes, up 5%.", ""]})
    out = P.frame(df)
    assert list(out.columns) == P.RICH and len(out) == 2
    assert out.loc[0, "a_direct"] == 1 and np.isnan(out.loc[1, "q_cover"])


def test_folds_keep_calls_together():
    g = np.repeat(np.arange(20), 3)
    for tr, te in G.folds(g):
        assert not set(g[tr]) & set(g[te])


def test_oof_and_bootstrap_on_signal():
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 2, n)
    X1 = np.c_[y + rng.normal(0, 1, n), rng.normal(0, 1, n)]
    g = np.arange(n)
    oof, chosen = G.oof_model(X1, y, g)
    r = G.auc_ci(y, oof, g, n_boot=200)
    assert len(chosen) == G.N_SPLITS and not np.isnan(oof).any()
    assert 0.7 < r["auc"] < 0.9 and r["auc_lo"] < r["auc"] < r["auc_hi"]
    noise = G.auc_ci(y, rng.normal(size=n), g, n_boot=200)
    assert noise["auc_lo"] < 0.5 < noise["auc_hi"]


def test_windows():
    assert X.windows("", 5) == [""]
    w = X.windows(" ".join(map(str, range(12))), 5)
    assert len(w) == 3 and w[-1] == "10 11"


def test_label_plan_monotone():
    assert LP.hanley_se(0.7, 2000, 0.14) < LP.hanley_se(0.7, 400, 0.14)
    t = LP.table({"evasive": 0.15}, {"evasive": 0.038})
    assert (t["n_total_hanley"] > 414).all()


def test_llm_judge_estimate_and_no_key(tmp_path, monkeypatch):
    f = tmp_path / "p.csv"
    pd.DataFrame({"q_words": [50, 70], "a_words": [200, 100]}).to_csv(f, index=False)
    t, mean_in = J.estimate(f)
    assert set(t["model"]) == set(J.PRICES) and mean_in > J.SYSTEM_TOKENS
    assert (t["cost_usd_batch"] == t["cost_usd"] / 2).all()
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    with pytest.raises(SystemExit):
        J.run()
    assert J._parse('x {"p_evasive": 0.2, "p_non_answer": 0.9, "reason": "r"} y')[:2] == (0.2, 0.9)


def test_llm_judge_load_keeps_last_row(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(J.G, "CACHE", tmp_path)
    rows = [dict(pair_id="a", p_evasive=float("nan"), p_non_answer=float("nan")),
            dict(pair_id="a", p_evasive=0.3, p_non_answer=0.1), dict(pair_id="b", p_evasive=0.9, p_non_answer=0.8)]
    (tmp_path / "llm_judge_m.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    df = J.load("m").set_index("pair_id")
    assert len(df) == 2 and df.loc["a", "p_evasive"] == 0.3


def test_score_human_check_skips_blank_rows():
    import score_human_check as SH
    m = pd.DataFrame({"check_reason": ["random"] * 4 + ["disagreement"] * 2,
                      "evasive_a": [1, 0, 0, 1, 0, 1], "evasive_b": [1, 0, 1, 1, 1, 0],
                      "judge_evasive": [1, 0, 0, 0, 0, 1], "p_evasive": [.9, .1, .2, .6, .3, .8],
                      "evasive_human": [1, 0, 0, 1, None, 1],
                      "non_answer_a": [0] * 6, "non_answer_b": [0] * 6, "judge_non_answer": [0] * 6,
                      "p_non_answer": [.1] * 6, "non_answer_human": [None] * 6})
    r = SH.score(m)
    allA = r[(r.target == "evasive") & (r.rows == "all") & (r.rater == "A")].iloc[0]
    assert allA.n == 5 and allA.agree == 5
    j = r[(r.target == "evasive") & (r.rows == "all") & (r.rater == "judge")].iloc[0]
    assert j.false_neg == 1 and j.false_pos == 0
    assert (r.target == "non_answer").sum() == 0


def test_review_xlsx_roundtrip(tmp_path):
    import make_review_xlsx as MX
    import score_human_check as SH
    from openpyxl import load_workbook
    n = 12
    key = pd.DataFrame({"pair_id": [f"{i}_001" for i in range(n)],
                        "check_reason": ["disagreement"] * 4 + ["random"] * 8,
                        "call_date": "2020-01-01", "gsector": 10, "question": "q?", "answer": "a.",
                        "evasive_human": None, "non_answer_human": None, "notes_human": None})
    out = tmp_path / "r.xlsx"
    parts = MX.build(key, out, k=4, seed=0, overlap=2)
    asg = MX.assignment(parts)
    asg.to_csv(tmp_path / "r_assignment.csv", index=False)
    assert (asg.role == "primary").sum() == n and asg[asg.role == "primary"].pair_id.is_unique
    ov = asg[asg.role == "overlap"]
    assert len(ov) == 8 and ov.pair_id.is_unique
    prim_of = asg[asg.role == "primary"].set_index("pair_id")["reviewer"]
    assert (prim_of[ov.pair_id].to_numpy() != ov.reviewer.to_numpy()).all()   # never your own row twice
    wb = load_workbook(out)
    assert wb.sheetnames == ["Column guide"] + [f"Reviewer {i}" for i in range(1, 5)]
    assert "role" not in [c.value for c in wb["Reviewer 1"][1]]               # blind: role not shown
    # label one overlapped pair on both sheets (agree on evasive, disagree on non_answer)
    pid, rev_o = ov.pair_id.iloc[0], ov.reviewer.iloc[0]
    for rev, (e, na) in ((prim_of[pid], (1, 1)), (rev_o, (1, 0))):
        ws = wb[rev]
        r = next(c.row for c in ws["A"] if c.value == pid)
        ws[f"F{r}"], ws[f"G{r}"] = e, na
    wb.save(out)
    m = SH.from_xlsx(key, out)
    got = m.set_index("pair_id").loc[pid]
    assert got.reviewer == prim_of[pid] and got.non_answer_human == 1         # primary label wins
    ag = SH.agreement(SH.read_sheets(out)).set_index("target")
    assert ag.loc["evasive", "agree"] == 1 and ag.loc["non_answer", "agree"] == 0
    cols = set(pd.read_excel(out, sheet_name="Reviewer 1").columns)
    assert not {"evasive_a", "evasive_b", "check_reason", "role"} & cols
