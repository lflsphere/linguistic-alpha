"""la finbert: text cleaning and anonymisation, section tone, resumable cache (no model needed)."""

import numpy as np
import pandas as pd
import pytest

from linguistic_alpha.features.finbert import (DEFAULTS, anonymizer, call_sentences,
                                               score_calls, section_stats, sentences)


class FakeScorer:
    """Positive iff the sentence contains 'good', negative iff 'bad'."""

    def __init__(self):
        self.calls = 0

    def probs(self, sents):
        self.calls += 1
        out = np.full((len(sents), 3), [0.1, 0.1, 0.8])
        for i, s in enumerate(sents):
            if "good" in s:
                out[i] = [0.9, 0.05, 0.05]
            elif "bad" in s:
                out[i] = [0.05, 0.9, 0.05]
        return out


def test_anonymise_and_clean():
    f = anonymizer("Acme Widgets, Inc.")
    # same masking as scripts/full_source.py (kept identical so both methods see the same text)
    assert f("Acme Widgets beat in 2019. Acme Widgets, Inc. grew.") == \
        "the company beat in YEAR. the company grew."
    sec = call_sentences("Acme Widgets, Inc.",
                         "Welcome to Acme Widgets. [Operator Instructions]\n"
                         "This call contains forward-looking statements and risks.\n"
                         "Revenue was good this quarter overall.",
                         "We think margins were bad in 2020 frankly. Yes.")
    assert not any("forward-looking" in s for s in sec["prepared"])
    assert not any("Operator" in s for s in sec["prepared"])
    assert sec["answers"] == ["We think margins were bad in YEAR frankly."]   # "Yes." too short
    assert sentences("One two three. Four five six seven.", 4) == ["Four five six seven."]


def test_section_stats():
    p = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.1, 0.1, 0.8]])
    s = section_stats(p, "answers")
    assert s["finbert_tone_answers"] == pytest.approx((0.85 - 0.85 + 0) / 3)
    assert s["finbert_pos_answers"] == pytest.approx(1 / 3) and s["finbert_nsent_answers"] == 3
    assert np.isnan(section_stats(np.zeros((0, 3)), "prepared")["finbert_tone_prepared"])


def test_score_calls_and_resume(tmp_path):
    calls = pd.DataFrame({"transcriptid": [1, 2, 3], "companyname": ["A Co", "B Co", "C Co"],
                          "prepared_text": ["Results were good across segments.", "", None],
                          "answer_text": ["Demand looked bad in many regions.",
                                          "It was a good and steady quarter.", ""]})
    s = {**DEFAULTS, "calls_per_shard": 2}
    fake = FakeScorer()
    run = score_calls(calls, s, tmp_path, scorer=fake, log=lambda m: None)
    t = run.table.set_index("transcriptid")
    assert t.loc[1, "finbert_tone_prepared"] == pytest.approx(0.85)
    assert t.loc[1, "finbert_tone_answers"] == pytest.approx(-0.85)
    assert np.isnan(t.loc[2, "finbert_tone_prepared"]) and t.loc[2, "finbert_nsent_prepared"] == 0
    assert len(list(tmp_path.glob("part_*.parquet"))) == 2
    # resume: nothing left to score, no model call
    again = FakeScorer()
    run2 = score_calls(calls, s, tmp_path, scorer=again, log=lambda m: None)
    assert run2.n_scored == 0 and again.calls == 0 and len(run2.table) == 3
    # a cache built with other settings is refused
    with pytest.raises(RuntimeError):
        score_calls(calls, {**s, "max_length": 64}, tmp_path, scorer=again, log=lambda m: None)


def test_batch_order_does_not_change_results():
    """Scorer.probs sorts by length; results must come back in input order (checked with the
    same bookkeeping as Scorer.probs)."""
    sents = ["bbbb", "a", "ccc", "dd"]
    order = np.argsort([len(x) for x in sents])
    p = np.arange(12, dtype=float).reshape(4, 3)            # rows in sorted order
    out = np.empty_like(p)
    out[order] = p
    assert [sents[i] for i in order] == ["a", "dd", "ccc", "bbbb"]
    assert out[1].tolist() == p[0].tolist()                  # "a" is input row 1


def test_colab_export_and_import_round_trip(tmp_path):
    import json
    import shutil
    import sys
    import zipfile

    from linguistic_alpha.features.finbert import export_colab, import_cache

    calls = pd.DataFrame({"transcriptid": [1, 2], "companyname": ["A Co", "B Co"],
                          "prepared_text": ["Results were good across segments.", "x"],
                          "answer_text": ["Demand looked bad in many regions.", "y"],
                          "extra": [0, 0]})
    s = {**DEFAULTS, "calls_per_shard": 1}
    info = export_colab(calls, s, tmp_path / "in.zip")
    with zipfile.ZipFile(info["zip"]) as z:
        names = set(z.namelist())
        z.extractall(tmp_path / "x")
    assert {"finbert_colab/calls.parquet", "finbert_colab/settings_tone.json",
            "finbert_colab/finbert.py", "finbert_colab/run_finbert.py",
            "finbert_colab/manifest_tone.json"} <= names
    w = tmp_path / "x" / "finbert_colab"
    assert list(pd.read_parquet(w / "calls.parquet").columns) == [
        "transcriptid", "companyname", "prepared_text", "answer_text"]
    sent = json.loads((w / "settings_tone.json").read_text())
    assert sent["device"] == "auto" and sent["revision"] == s["revision"]
    # the bundled module stands alone (no linguistic_alpha import) and builds the same cache
    sys.path.insert(0, str(w))
    try:
        import finbert as standalone
        remote = tmp_path / "drive_cache"
        standalone.score_calls(pd.read_parquet(w / "calls.parquet"), sent, remote,
                               scorer=FakeScorer(), log=lambda m: None)
    finally:
        sys.path.remove(str(w))
        sys.modules.pop("finbert", None)
    out = shutil.make_archive(str(tmp_path / "out"), "zip", remote)
    local = tmp_path / "interim" / "finbert_cache"
    local.mkdir(parents=True)
    (local / "old.txt").write_text("partial local run")
    got = import_cache(out, s, local)
    assert got["shards"] == 2 and got["replaced"] and (tmp_path / "interim").exists()
    assert not (local / "old.txt").exists()
    again = FakeScorer()
    run = score_calls(calls, s, local, scorer=again, log=lambda m: None)
    assert run.n_scored == 0 and again.calls == 0
    assert run.table.set_index("transcriptid").loc[1, "finbert_tone_prepared"] == pytest.approx(0.85)
    with pytest.raises(RuntimeError):                    # other settings: refused
        import_cache(out, {**s, "dtype": "float32"}, tmp_path / "other")


def test_checkpoints_settings_and_detection():
    from linguistic_alpha.features.finbert import checkpoint_of, checkpoints, manifest, settings

    cfg = {"features": {"finbert": {"batch_size": 32}}}
    assert list(checkpoints(cfg)) == ["prosus", "tone"]
    sp, st = settings(cfg, "prosus"), settings(cfg, "tone")
    assert sp["model"] == "ProsusAI/finbert" and st["model"] == "yiyanghkust/finbert-tone"
    assert sp["batch_size"] == 32 and sp["name"] == "prosus"
    assert checkpoint_of(manifest(st), cfg) == "tone"
    with pytest.raises(KeyError):
        settings(cfg, "nope")
    with pytest.raises(KeyError):
        checkpoint_of({**manifest(st), "revision": "other"}, cfg)


def test_tone_checkpoint_loads_as_bert():
    """finbert-tone's config.json has no model_type, so Auto* cannot load it: the checkpoint
    carries arch: bert (built-in default and configs/default.yaml). The arch does not enter the
    cache manifest (it does not change the scores)."""
    from linguistic_alpha.config import load_config
    from linguistic_alpha.features.finbert import manifest, settings

    for cfg in ({}, load_config().raw):
        assert settings(cfg, "tone")["arch"] == "bert"
        assert "arch" not in settings(cfg, "prosus")
        assert "arch" not in manifest(settings(cfg, "tone"))
