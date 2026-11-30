"""FinBERT sentence tone per call section (method 2): ``finbert_tone_prepared`` and
``finbert_tone_answers``, keyed by transcriptid (``la finbert``).

Text: the selected version's sections from ``interim/call_sections`` (the version ``la events``
picked, so ``processed/events.transcriptid``), cleaned exactly as the dictionary measures in
``scripts/01_build_features.py`` / ``scripts/full_source.py``: bracketed notes removed,
prepared-remarks paragraphs with safe-harbor / webcast boilerplate dropped, then the call's own
firm name and calendar years masked (docs/pipeline.md, text cleaning step 4: anonymise before
any pre-trained model). Answers are every answer turn of the Q&A.

Scoring: sentences split on ``.!?`` with at least ``min_words`` words; each sentence through the
pinned checkpoint (``features.finbert.model`` at ``revision``), truncated at ``max_length``
tokens; tone = mean over sentences of P(positive) - P(negative), in [-1, 1]. Also kept: the
sentence count and the shares of sentences whose top class is positive / negative. A section
with no sentence is NaN. Sentences are batched by length (less padding); the result does not
depend on the batching.

Results are cached in ``interim/finbert_cache`` (parquet shards + a manifest pinning the model,
revision, anonymisation and settings), so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ANON_VERSION = "own-firm-name+year-v1"          # same as scripts/full_source.py
BOILER_RE = re.compile(
    r"forward-looking statements?|safe harbor|prior written consent|reproduced or transcribed|webcast|"
    r"\breplay\b|reconciliation of (?:these|the|our) non-gaap|subject to (?:a number of )?(?:significant )?"
    r"risks and uncertainties|most recent (?:annual report on )?form 10-k", re.I)
NOISE_RE = re.compile(r"\[[^\]]{0,40}\]")
SENT_RE = re.compile(r"(?<=[.!?])\s+")
CORP_SUFFIX = re.compile(
    r"[,.]?\s+(?:inc|incorporated|corp|corporation|co|company|companies|ltd|limited|plc|llc|lp|l\.p|"
    r"n\.v|nv|s\.a|sa|ag|se|holdings?|group|the)\.?$", re.I)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
DEFAULTS = {"model": "ProsusAI/finbert", "revision": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031",
            "max_length": 128, "min_words": 4, "batch_size": 64, "device": "auto",
            "dtype": "float16", "calls_per_shard": 250}


def settings(cfg: dict) -> dict:
    return {**DEFAULTS, **((cfg.get("features") or {}).get("finbert") or {})}


# ----------------------------------------------------------------------------- text
def norm(t: str) -> str:
    return NOISE_RE.sub(" ", str(t).replace("’", "'").replace("‘", "'"))


def clean_prepared(text: str) -> str:
    paras = [p.strip() for p in norm(text).split("\n") if p.strip()]
    return "\n".join(p for p in paras if not BOILER_RE.search(p))


def anonymizer(companyname):
    """Mask the call's own firm name (full and without corporate suffixes) and calendar years."""
    name = str(companyname or "").strip()
    variants, short = {name}, name
    for _ in range(3):
        short = CORP_SUFFIX.sub("", short).strip(" ,.")
        variants.add(short)
    variants = sorted((v for v in variants if len(v) >= 3), key=len, reverse=True)
    rx = (re.compile(r"(?<!\w)(?:" + "|".join(re.escape(v) for v in variants) + r")(?!\w)", re.I)
          if variants else None)

    def f(t: str) -> str:
        if rx is not None:
            t = rx.sub("the company", t)
        return YEAR_RE.sub("YEAR", t)
    return f


def sentences(text: str, min_words: int = 4) -> list[str]:
    return [s for s in (x.strip() for x in SENT_RE.split(text.replace("\n", " ")))
            if len(s.split()) >= min_words]


def call_sentences(companyname, prepared: str, answers: str, min_words: int = 4
                   ) -> dict[str, list[str]]:
    anon = anonymizer(companyname)
    return {"prepared": sentences(anon(clean_prepared(prepared or "")), min_words),
            "answers": sentences(anon(norm(answers or "")), min_words)}


# ----------------------------------------------------------------------------- model
class Scorer:
    """Pinned FinBERT checkpoint; ``probs(sentences)`` -> (n, 3) array [positive, negative,
    neutral] in the input order."""

    def __init__(self, s: dict):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        dev = s["device"]
        if dev == "auto":
            dev = ("mps" if torch.backends.mps.is_available() else
                   "cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        self.tok = AutoTokenizer.from_pretrained(s["model"], revision=s["revision"])
        dtype = getattr(torch, s["dtype"])
        self.mdl = AutoModelForSequenceClassification.from_pretrained(
            s["model"], revision=s["revision"], dtype=dtype).to(dev).eval()
        lab = {v.lower(): int(k) for k, v in self.mdl.config.id2label.items()}
        self.order = [lab["positive"], lab["negative"], lab["neutral"]]
        self.max_length, self.batch = int(s["max_length"]), int(s["batch_size"])

    def probs(self, sents: list[str]) -> np.ndarray:
        if not sents:
            return np.zeros((0, 3))
        order = np.argsort([len(x) for x in sents])          # length-sorted batches
        parts = []
        with self.torch.inference_mode():
            for i in range(0, len(sents), self.batch):
                idx = order[i:i + self.batch]
                enc = self.tok([sents[j] for j in idx], padding=True, truncation=True,
                               max_length=self.max_length, return_tensors="pt").to(self.device)
                parts.append(self.torch.softmax(self.mdl(**enc).logits.float(), -1))
            p = self.torch.cat(parts).cpu().numpy()        # one device sync per call
        out = np.empty((len(sents), 3), dtype=np.float64)
        out[order] = p[:, self.order]
        return out


def section_stats(p: np.ndarray, prefix: str) -> dict:
    if len(p) == 0:
        return {f"finbert_tone_{prefix}": np.nan, f"finbert_pos_{prefix}": np.nan,
                f"finbert_neg_{prefix}": np.nan, f"finbert_nsent_{prefix}": 0}
    top = p.argmax(axis=1)
    return {f"finbert_tone_{prefix}": float((p[:, 0] - p[:, 1]).mean()),
            f"finbert_pos_{prefix}": float((top == 0).mean()),
            f"finbert_neg_{prefix}": float((top == 1).mean()),
            f"finbert_nsent_{prefix}": int(len(p))}


# ----------------------------------------------------------------------------- cache + run
class Cache:
    def __init__(self, folder: Path, s: dict):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        want = {"model": s["model"], "revision": s["revision"], "anonymization": ANON_VERSION,
                "max_length": s["max_length"], "min_words": s["min_words"], "dtype": s["dtype"],
                "tone": "mean P(positive) - P(negative) over sentences"}
        man = self.folder / "manifest.json"
        if man.exists():
            have = json.loads(man.read_text())
            if have != want:
                raise RuntimeError(f"FinBERT cache {folder} was built with {have}, not {want}")
        else:
            man.write_text(json.dumps(want, indent=2))

    def shards(self) -> list[Path]:
        return sorted(self.folder.glob("part_*.parquet"))

    def load(self) -> pd.DataFrame:
        parts = [pd.read_parquet(f) for f in self.shards()]
        return (pd.concat(parts, ignore_index=True).drop_duplicates("transcriptid", keep="last")
                if parts else pd.DataFrame(columns=["transcriptid"]))

    def write(self, rows: list[dict]) -> None:
        n = len(self.shards())
        f = self.folder / f"part_{n:05d}.parquet"
        tmp = self.folder / f".part_{n:05d}.tmp"
        pd.DataFrame(rows).to_parquet(tmp, index=False)
        tmp.rename(f)                                        # never a half-written shard


@dataclass
class FinbertRun:
    table: pd.DataFrame
    n_scored: int
    seconds: float
    sentences: int


def score_calls(calls: pd.DataFrame, s: dict, cache_dir: Path, scorer=None, log=print
                ) -> FinbertRun:
    """``calls``: transcriptid, companyname, prepared_text, answer_text (one row per call)."""
    cache = Cache(cache_dir, s)
    have = set(cache.load()["transcriptid"].astype("int64"))
    todo = calls[~calls["transcriptid"].astype("int64").isin(have)]
    log(f"FinBERT: {len(calls) - len(todo):,} calls cached, {len(todo):,} to score")
    t0, n_sent = time.time(), 0
    if len(todo):
        scorer = scorer or Scorer(s)
        step = int(s["calls_per_shard"])
        for start in range(0, len(todo), step):
            chunk = todo.iloc[start:start + step]
            # every sentence of the chunk in one length-sorted pass: much less padding
            secs, flat, bounds = [], [], []
            for r in chunk.itertuples(index=False):
                sec = call_sentences(r.companyname, r.prepared_text, r.answer_text, s["min_words"])
                a = len(flat)
                flat += sec["prepared"]
                b = len(flat)
                flat += sec["answers"]
                bounds.append((int(r.transcriptid), a, b, len(flat)))
            P = scorer.probs(flat)
            rows = [{"transcriptid": t, **section_stats(P[a:b], "prepared"),
                     **section_stats(P[b:c], "answers")} for t, a, b, c in bounds]
            cache.write(rows)
            n_sent += len(flat)
            k = start + len(chunk)
            el = time.time() - t0
            log(f"FinBERT: {k:,}/{len(todo):,} calls, {n_sent / max(el, 1e-9):,.0f} sent/s, "
                f"ETA {(len(todo) - k) * el / k / 60:,.0f} min")
    table = cache.load()
    table = table[table["transcriptid"].astype("int64").isin(calls["transcriptid"].astype("int64"))]
    return FinbertRun(table.reset_index(drop=True), len(todo), time.time() - t0, n_sent)


def report(table: pd.DataFrame, events: pd.DataFrame, text: pd.DataFrame | None, s: dict,
           run: FinbertRun) -> str:
    """Coverage, distribution by year and correlation with dictionary tone."""
    d = events[["transcriptid", "day0"]].merge(table, on="transcriptid", how="left")
    d["year"] = pd.to_datetime(d["day0"]).dt.year
    lines = ["# la finbert log", "",
             f"Checkpoint `{s['model']}` at `{s['revision']}`, {s['dtype']}, max {s['max_length']} "
             f"tokens, sentences of >= {s['min_words']} words; text anonymised "
             f"({ANON_VERSION}). Tone = mean P(positive) − P(negative) per section.", "",
             f"Events: {len(d):,}; with FinBERT prepared tone {d['finbert_tone_prepared'].notna().mean():.2%}, "
             f"answers tone {d['finbert_tone_answers'].notna().mean():.2%}. This run scored "
             f"{run.n_scored:,} calls ({run.sentences:,} sentences) in {run.seconds / 60:,.1f} min.",
             "", "| year | events | tone prepared | tone answers | sentences prepared | "
             "sentences answers |", "|---|---|---|---|---|---|"]
    for y, g in d.groupby("year"):
        lines.append(f"| {y} | {len(g):,} | {g['finbert_tone_prepared'].mean():.3f} | "
                     f"{g['finbert_tone_answers'].mean():.3f} | "
                     f"{g['finbert_nsent_prepared'].median():.0f} | "
                     f"{g['finbert_nsent_answers'].median():.0f} |")
    if text is not None:
        x = d.merge(text, on="transcriptid", how="inner")
        pairs = [("finbert_tone_prepared", "TONE_P"), ("finbert_tone_answers", "TONE_Q")]
        rho = [f"{a} vs {b}: {x[a].corr(x[b], method='spearman'):.2f}" for a, b in pairs
               if a in x and b in x]
        lines += ["", "Spearman with dictionary tone (same call): " + "; ".join(rho) + "."]
    return "\n".join(lines) + "\n"
