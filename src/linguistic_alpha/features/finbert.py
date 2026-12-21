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

Results are cached per checkpoint in ``interim/finbert_cache_<name>`` (parquet shards + a manifest pinning the model,
revision, anonymisation and settings), so an interrupted run resumes where it stopped.

On a GPU elsewhere (Colab): ``export_colab`` zips the calls' raw sections, this very module and
a runner (``RUNNER``); the runner scores into a cache folder on Google Drive (resumable across
disconnects) with the same manifest; ``import_cache`` checks that manifest against the local
settings and installs the shards as ``interim/finbert_cache_<name>``. Several checkpoints
(``features.finbert.checkpoints``) give several FinBERT legs.
"""

from __future__ import annotations

import json
import re
import shutil
import time
import zipfile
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
CHECKPOINTS = {
    "prosus": {"model": "ProsusAI/finbert",
               "revision": "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"},
    "tone": {"model": "yiyanghkust/finbert-tone",
             "revision": "4921590d3c0c3832c0efea24c8381ce0bda7844b",
             "arch": "bert"},           # its config.json has no model_type: Auto* cannot load it
}
DEFAULTS = {"name": "tone", "model": CHECKPOINTS["tone"]["model"],
            "revision": CHECKPOINTS["tone"]["revision"],        # no arch: per checkpoint only
            "max_length": 128, "min_words": 4, "batch_size": 64, "device": "auto",
            "dtype": "float16", "calls_per_shard": 250}


def checkpoints(cfg: dict) -> dict[str, dict]:
    """{name: {model, revision}}: every FinBERT leg (``features.finbert.checkpoints``)."""
    f = (cfg.get("features") or {}).get("finbert") or {}
    return dict(f.get("checkpoints") or CHECKPOINTS)


def settings(cfg: dict, name: str | None = None) -> dict:
    """Flat settings for one checkpoint (default: the first listed)."""
    f = {k: v for k, v in ((cfg.get("features") or {}).get("finbert") or {}).items()
         if k != "checkpoints"}
    cps = checkpoints(cfg)
    name = name or next(iter(cps))
    if name not in cps:
        raise KeyError(f"unknown FinBERT checkpoint {name!r}; known: {', '.join(cps)}")
    return {**DEFAULTS, **f, **cps[name], "name": name}


def checkpoint_of(manifest_: dict, cfg: dict) -> str:
    """The configured checkpoint whose model and revision a cache manifest names."""
    for name, cp in checkpoints(cfg).items():
        if cp["model"] == manifest_.get("model") and cp["revision"] == manifest_.get("revision"):
            return name
    raise KeyError(f"no configured checkpoint matches {manifest_.get('model')} @ "
                   f"{manifest_.get('revision')}")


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
        tok_cls, mdl_cls = AutoTokenizer, AutoModelForSequenceClassification
        if s.get("arch") == "bert":            # checkpoint without model_type / tokenizer config
            from transformers import BertForSequenceClassification, BertTokenizerFast
            tok_cls, mdl_cls = BertTokenizerFast, BertForSequenceClassification
        elif s.get("arch"):
            raise ValueError(f"unknown FinBERT arch {s['arch']!r}")
        self.tok = tok_cls.from_pretrained(s["model"], revision=s["revision"])
        dtype = getattr(torch, s["dtype"])
        try:                                   # transformers >= 4.56 calls it dtype
            mdl = mdl_cls.from_pretrained(s["model"], revision=s["revision"], dtype=dtype)
        except TypeError:
            mdl = mdl_cls.from_pretrained(s["model"], revision=s["revision"], torch_dtype=dtype)
        self.mdl = mdl.to(dev).eval()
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
def manifest(s: dict) -> dict:
    """What a cache must have been built with (device and batch size do not change results)."""
    return {"model": s["model"], "revision": s["revision"], "anonymization": ANON_VERSION,
            "max_length": s["max_length"], "min_words": s["min_words"], "dtype": s["dtype"],
            "tone": "mean P(positive) - P(negative) over sentences"}


class Cache:
    def __init__(self, folder: Path, s: dict):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        want = manifest(s)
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
           run: FinbertRun, meta: dict | None = None) -> str:
    """Coverage, distribution by year and correlation with dictionary tone."""
    d = events[["transcriptid", "day0"]].merge(table, on="transcriptid", how="left")
    d["year"] = pd.to_datetime(d["day0"]).dt.year
    lines = [f"# la finbert log: checkpoint `{s.get('name', '')}`", "",
             f"Checkpoint `{s['model']}` at `{s['revision']}`, {s['dtype']}, max {s['max_length']} "
             f"tokens, sentences of >= {s['min_words']} words; text anonymised "
             f"({ANON_VERSION}). Tone = mean P(positive) − P(negative) per section.", "",
             f"Events: {len(d):,}; with FinBERT prepared tone {d['finbert_tone_prepared'].notna().mean():.2%}, "
             f"answers tone {d['finbert_tone_answers'].notna().mean():.2%}. This run scored "
             f"{run.n_scored:,} calls ({run.sentences:,} sentences) in {run.seconds / 60:,.1f} min."
             + (f" Cache scored on {meta.get('device')} (torch {meta.get('torch')}, transformers "
                f"{meta.get('transformers')}), finished {meta.get('finished_utc')}."
                if meta else ""),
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


# ----------------------------------------------------------------------------- Colab
RUNNER = """\
\"\"\"Score FinBERT tone on a GPU (Colab). Same code as la finbert (finbert.py, copied in).
python run_finbert.py --calls calls.parquet --settings settings_<checkpoint>.json --cache <folder on Drive>
Resumable: rerun the same command after a disconnect.\"\"\"
import argparse, json, platform, time
from pathlib import Path

import pandas as pd
import torch
import transformers

import finbert

ap = argparse.ArgumentParser()
ap.add_argument("--calls", required=True)
ap.add_argument("--settings", required=True)
ap.add_argument("--cache", required=True)
a = ap.parse_args()
s = json.loads(Path(a.settings).read_text())
calls = pd.read_parquet(a.calls)
run = finbert.score_calls(calls, s, Path(a.cache), log=lambda m: print(m, flush=True))
dev = (torch.cuda.get_device_name(0) if torch.cuda.is_available() else
       "mps" if torch.backends.mps.is_available() else platform.processor())
meta = {"device": dev, "torch": torch.__version__, "transformers": transformers.__version__,
        "calls": int(len(calls)), "scored_this_run": run.n_scored,
        "sentences_this_run": run.sentences, "seconds_this_run": round(run.seconds),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
(Path(a.cache) / "run_meta.json").write_text(json.dumps(meta, indent=2))
print("done:", len(run.table), "calls in the cache;", meta)
"""


def export_colab(calls: pd.DataFrame, s: dict | list[dict], out_zip: Path,
                 batch_size: int = 256) -> dict:
    """Zip calls.parquet (transcriptid, companyname, prepared_text, answer_text), one
    settings_<checkpoint>.json and manifest_<checkpoint>.json per checkpoint, this module as
    finbert.py and run_finbert.py."""
    ss = s if isinstance(s, list) else [s]
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    cols = ["transcriptid", "companyname", "prepared_text", "answer_text"]
    tmp = out_zip.with_suffix(".calls.parquet")
    calls[cols].to_parquet(tmp, index=False)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(tmp, "finbert_colab/calls.parquet")
        for x in ss:
            settings_ = {**x, "device": "auto", "batch_size": batch_size}
            z.writestr(f"finbert_colab/settings_{x['name']}.json", json.dumps(settings_, indent=2))
            z.writestr(f"finbert_colab/manifest_{x['name']}.json",
                       json.dumps(manifest(x), indent=2))
        z.write(Path(__file__), "finbert_colab/finbert.py")
        z.writestr("finbert_colab/run_finbert.py", RUNNER)
    tmp.unlink()
    return {"zip": str(out_zip), "calls": int(len(calls)),
            "mb": round(out_zip.stat().st_size / 1e6, 1)}


def peek_manifest(src: Path) -> dict:
    """The manifest.json of a cache folder or zip, without installing it."""
    src = Path(src)
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            names = [n for n in z.namelist() if n.endswith("manifest.json")]
            if len(names) != 1:
                raise RuntimeError(f"{src}: expected one manifest.json, found {len(names)}")
            return json.loads(z.read(names[0]))
    return json.loads((src / "manifest.json").read_text())


def import_cache(src: Path, s: dict, cache_dir: Path) -> dict:
    """Install a cache scored elsewhere (a folder or a .zip holding manifest.json + part_*.parquet)
    as ``cache_dir``, after checking its manifest against the local settings. An existing local
    cache is moved aside to ``<cache_dir>_replaced_<time>``."""
    src = Path(src)
    staging = Path(str(cache_dir) + "_import")
    if staging.exists():
        shutil.rmtree(staging)
    if src.suffix == ".zip":
        with zipfile.ZipFile(src) as z:
            z.extractall(staging)
        mans = list(staging.rglob("manifest.json"))
        if len(mans) != 1:
            raise RuntimeError(f"{src}: expected one manifest.json, found {len(mans)}")
        root = mans[0].parent
    else:
        root = src
    have = json.loads((root / "manifest.json").read_text())
    if have != manifest(s):
        raise RuntimeError(f"imported cache was built with {have}, not {manifest(s)}")
    parts = sorted(root.glob("part_*.parquet"))
    if not parts:
        raise RuntimeError(f"{root}: no part_*.parquet shards")
    cache_dir = Path(cache_dir)
    moved = None
    if cache_dir.exists():
        moved = Path(f"{cache_dir}_replaced_{time.strftime('%Y%m%d_%H%M%S')}")
        cache_dir.rename(moved)
    cache_dir.mkdir(parents=True)
    shutil.copy2(root / "manifest.json", cache_dir / "manifest.json")
    for f in parts:
        shutil.copy2(f, cache_dir / f.name)
    meta = root / "run_meta.json"
    if meta.exists():
        shutil.copy2(meta, cache_dir / "run_meta.json")
    if staging.exists():
        shutil.rmtree(staging)
    return {"shards": len(parts), "replaced": str(moved) if moved else None,
            "meta": json.loads(meta.read_text()) if meta.exists() else None}
