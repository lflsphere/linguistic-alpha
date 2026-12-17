"""Build the F3 labelling sample (labeller A), per docs/labeling_handoff.md, Step 1.

Reads data/interim/{qa_pairs,transcript_calls}.parquet (built by `la transcripts`) and the raw
link tables; writes data/qa_label_sample_full.csv and outputs/validation/label_sample_full_log.md.

Never samples calls after split.build_end (2023-12-31). Run from the repo root:
    .venv/bin/python scripts/labeling/build_label_sample_full.py
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "configs/default.yaml").read_text())
RAW = ROOT / CFG["paths"]["raw"]
INTERIM = ROOT / CFG["paths"]["interim"]
OUT_CSV = ROOT / "data/qa_label_sample_full.csv"
OUT_LOG = ROOT / "outputs/validation/label_sample_full_log.md"

START = pd.Timestamp("2011-01-01")
END = pd.Timestamp(CFG["split"]["build_end"])  # 2023-12-31, never the holdout
SEED = 42
PER_CELL = 3
MAX_PAIRS_PER_CALL = 2

log: list[str] = []


def step(name: str, before: pd.DataFrame, after: pd.DataFrame, key: str = "keydevid") -> None:
    nb, na = before[key].nunique(), after[key].nunique()
    log.append(f"| {name} | {nb:,} | {na:,} | {nb - na:,} |")


def to_date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s.astype("string"), errors="coerce")


def valid_on(df: pd.DataFrame, d: str, lo: str, hi: str) -> pd.Series:
    lo_ok = df[lo].isna() | (df[lo] <= df[d])
    hi_ok = df[hi].isna() | (df[d] <= df[hi])
    return lo_ok & hi_ok


def md(df: pd.DataFrame, index: bool = True) -> str:
    """Markdown table without the optional tabulate dependency."""
    d = df.reset_index() if index else df
    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "|" + "---|" * len(d.columns)
    rows = ["| " + " | ".join(map(str, r)) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def main() -> None:
    calls = pd.read_parquet(INTERIM / "transcript_calls.parquet")
    pairs = pd.read_parquet(INTERIM / "qa_pairs.parquet")
    calls["call_date"] = to_date(calls["mostimportantdateutc"]).dt.normalize()

    c0 = calls.copy()
    c1 = c0[c0["keydeveventtypename"].astype("string").str.lower().str.contains("earnings call")]
    step("Earnings calls (event type)", c0, c1)
    c2 = c1[(c1["call_date"] >= START) & (c1["call_date"] <= END)]
    step("Call date 2011-01-01 to 2023-12-31", c1, c2)
    assert c2["call_date"].max() <= END

    # companyid -> gvkey, date-valid; prefer primaryflag 1
    g = pd.read_parquet(RAW / "ciq_wrds_gvkey.parquet")
    g["startdate"], g["enddate"] = to_date(g["startdate"]), to_date(g["enddate"])
    m = c2[["keydevid", "companyid", "call_date"]].merge(g, on="companyid", how="inner")
    m = m[valid_on(m, "call_date", "startdate", "enddate")]
    m = m.sort_values(["keydevid", "primaryflag"], ascending=[True, False])
    m = m.drop_duplicates("keydevid")[["keydevid", "gvkey", "call_date"]]
    c3 = c2.merge(m[["keydevid", "gvkey"]], on="keydevid", how="inner")
    step("CIQ companyid -> gvkey (date-valid)", c2, c3)

    # gvkey -> permno: LU/LC, date-valid
    ccm = pd.read_parquet(RAW / "crsp_ccmxpf_lnkhist.parquet")
    ccm = ccm[ccm["linktype"].isin(["LU", "LC"])].copy()
    ccm["linkdt"], ccm["linkenddt"] = to_date(ccm["linkdt"]), to_date(ccm["linkenddt"])
    lk = c3[["keydevid", "gvkey", "call_date"]].merge(ccm, on="gvkey", how="inner")
    lk = lk[valid_on(lk, "call_date", "linkdt", "linkenddt")].copy()
    lk["permno"] = lk["permno"].astype("Int64")
    c4 = c3[c3["keydevid"].isin(lk["keydevid"])]
    step("gvkey -> permno (CCM LU/LC, date-valid)", c3, c4)

    # permno an S&P 500 member on the call date
    sp = pd.read_parquet(RAW / "crsp_msp500list_v2.parquet")
    sp["mbrstartdt"], sp["mbrenddt"] = to_date(sp["mbrstartdt"]), to_date(sp["mbrenddt"])
    mm = lk.merge(sp[["permno", "mbrstartdt", "mbrenddt"]], on="permno", how="inner")
    mm = mm[valid_on(mm, "call_date", "mbrstartdt", "mbrenddt")]
    cand = mm.drop_duplicates(["keydevid", "permno"])[["keydevid", "permno", "linkprim", "call_date"]]
    c5 = c4[c4["keydevid"].isin(cand["keydevid"])]
    step("S&P 500 member on call date", c4, c5)

    # one permno per call: CCM linkprim P, else largest market cap on the session before the call
    n_multi = int((cand.groupby("keydevid")["permno"].nunique() > 1).sum())
    prim = cand[cand["linkprim"] == "P"].drop_duplicates("keydevid")
    rest = cand[~cand["keydevid"].isin(prim["keydevid"])]
    n_cap = rest["keydevid"].nunique()
    if len(rest):
        years = sorted(set(rest["call_date"].dt.year) | set(rest["call_date"].dt.year - 1))
        dsf = pd.concat([pd.read_parquet(f, columns=["permno", "dlycaldt", "dlycap"])
                         for y in years for f in glob.glob(str(RAW / f"crsp_dsf_v2_{y}.parquet"))])
        dsf["dlycaldt"] = to_date(dsf["dlycaldt"])
        dsf = dsf[dsf["permno"].isin(rest["permno"])]
        r = rest.merge(dsf, on="permno")
        r = r[r["dlycaldt"] < r["call_date"]].sort_values("dlycaldt").groupby(
            ["keydevid", "permno"]).tail(1)
        r = r.sort_values("dlycap", ascending=False).drop_duplicates("keydevid")
        rest = r[["keydevid", "permno"]]
    one = pd.concat([prim[["keydevid", "permno"]], rest[["keydevid", "permno"]]])
    c6 = c5.merge(one, on="keydevid", how="inner")
    step("One permno per call (share_class_rule)", c5, c6)

    # GICS sector valid on the call date
    h = pd.read_parquet(RAW / "comp_co_hgic.parquet")
    h["indfrom"], h["indthru"] = to_date(h["indfrom"]), to_date(h["indthru"])
    s = c6[["keydevid", "gvkey", "call_date"]].merge(h[["gvkey", "gsector", "indfrom", "indthru"]],
                                                     on="gvkey")
    s = s[valid_on(s, "call_date", "indfrom", "indthru")].sort_values("indfrom").drop_duplicates(
        "keydevid", keep="last")
    c7 = c6.merge(s[["keydevid", "gsector"]], on="keydevid", how="inner")
    step("GICS sector valid on call date", c6, c7)

    p = pairs.merge(c7[["transcriptid", "keydevid", "gvkey", "gsector", "call_date"]],
                    on="transcriptid", how="inner")
    c8 = c7[c7["transcriptid"].isin(p["transcriptid"])]
    step("Has at least one parsed Q&A pair", c7, c8)
    p_ne = p[p["n_answer_turns"] > 0]
    c9 = c8[c8["transcriptid"].isin(p_ne["transcriptid"])]
    step("Has a pair with a non-empty answer", c8, c9)
    log.append("")
    log.append(f"Calls with more than one member permno: {n_multi}. Calls with no CCM linkprim P "
               f"link among their member permnos, so the market-cap rule applies (most have a "
               f"single permno): {n_cap}.")
    log.append(f"Pairs before / after dropping empty answers: {len(p):,} / {len(p_ne):,}.")
    log.append("")

    # stratified draw: year x sector, ~3 pairs per cell, <=1 call per firm-year, <=2 pairs/call
    rng = np.random.default_rng(SEED)
    p_ne = p_ne.assign(year=p_ne["call_date"].dt.year)
    callt = p_ne.drop_duplicates("transcriptid")[["transcriptid", "gvkey", "gsector", "year"]]
    callt = callt.sort_values("transcriptid").reset_index(drop=True)
    years = range(START.year, END.year + 1)
    sectors = sorted(callt["gsector"].unique())
    picked, used_firm_year, cells = [], set(), []
    for y in years:
        for sec in sectors:
            cc = callt[(callt["year"] == y) & (callt["gsector"] == sec)]
            cc = cc.iloc[rng.permutation(len(cc))]
            chosen = []
            for _, row in cc.iterrows():
                if len(chosen) == PER_CELL:
                    break
                if (row["gvkey"], y) in used_firm_year:
                    continue
                chosen.append(row["transcriptid"])
                used_firm_year.add((row["gvkey"], y))
            # one pair per call; a second pair from the same calls only if the cell is short
            got = []
            for tid in chosen:
                pp = p_ne[p_ne["transcriptid"] == tid].sort_values("pair_id")
                idx = rng.permutation(len(pp))[:MAX_PAIRS_PER_CALL]
                got.append(pp.iloc[idx])
            take = [gg.iloc[:1] for gg in got]
            short = PER_CELL - len(take)
            for gg in got:
                if short <= 0:
                    break
                if len(gg) > 1:
                    take.append(gg.iloc[1:2])
                    short -= 1
            n = sum(len(t) for t in take)
            cells.append((y, sec, len(cc), len(chosen), n))
            picked.extend(take)

    out = pd.concat(picked, ignore_index=True)
    assert out["call_date"].max() <= END
    assert out.groupby("transcriptid").size().max() <= MAX_PAIRS_PER_CALL
    assert out.drop_duplicates("transcriptid").groupby(["gvkey", "year"]).size().max() == 1
    out["pair_id"] = (out["transcriptid"].astype("int64").astype(str) + "_"
                      + out["pair_id"].astype("int64").astype(str).str.zfill(3))
    out["transcriptid"] = out["transcriptid"].astype("int64")
    out["keydevid"] = out["keydevid"].astype("int64")
    out["call_date"] = out["call_date"].dt.strftime("%Y-%m-%d")
    for c in ["evasive", "non_answer", "notes"]:
        out[c] = pd.NA
    cols = ["pair_id", "transcriptid", "keydevid", "gvkey", "gsector", "call_date", "question",
            "answer", "evasive", "non_answer", "notes"]
    out = out[cols].sort_values("pair_id").reset_index(drop=True)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_CSV, index=False)

    ct = pd.DataFrame(cells, columns=["year", "gsector", "eligible_calls", "calls_drawn", "pairs"])
    tab = ct.pivot(index="year", columns="gsector", values="pairs").fillna(0).astype(int)
    tab["total"] = tab.sum(axis=1)
    short_cells = ct[ct["pairs"] < PER_CELL]
    text = [
        "# F3 label sample (full history): sampling log",
        "",
        "Built by `scripts/labeling/build_label_sample_full.py` from `data/interim` "
        "(`la transcripts`, version rule `latest_before_day0_close`). Seed 42.",
        "",
        "## Call attrition",
        "",
        "| Step | Calls before | Calls after | Dropped |",
        "|---|---|---|---|",
        *log,
        "## Draw",
        "",
        f"Year x GICS sector cells, {PER_CELL} pairs per cell, at most 1 call per firm per year, "
        f"at most {MAX_PAIRS_PER_CALL} pairs per call (a second pair from a call only when the "
        "cell has fewer eligible calls than needed). Sector is the GICS history valid on the call "
        "date.",
        "",
        f"Total pairs: **{len(out)}** from **{out['transcriptid'].nunique()}** calls, "
        f"{out['gvkey'].nunique()} firms; call dates {out['call_date'].min()} to "
        f"{out['call_date'].max()}.",
        "",
        "### Pairs by year x sector",
        "",
        md(tab),
        "",
        "### Cells below target",
        "",
        md(short_cells, index=False) if len(short_cells) else "None.",
        "",
    ]
    OUT_LOG.write_text("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
