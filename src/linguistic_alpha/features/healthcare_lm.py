"""Versioned Healthcare LM inputs for frozen replay and future research."""

from collections import Counter
from pathlib import Path
import re

import pandas as pd


LEGACY_LM8 = (
    "tone_prepared", "tone_answers", "hedging_prepared", "uncertainty_answers",
    "tone_gap", "tone_prepared_chg", "tone_answers_chg", "hedging_answers_chg",
)
CORRECTED_LM9 = (*LEGACY_LM8[:3], "hedging_answers", *LEGACY_LM8[3:])
CHANGED_FIELDS = ("hedging_answers", "hedging_answers_chg")
EVENT_KEYS = ("keydevid", "transcriptid", "companyid", "gvkey", "permno", "call_date")
WORD = re.compile(r"[A-Za-z]+")


def lm_features(version: str) -> tuple[str, ...]:
    """Select features explicitly. Existing frozen experiments retain their own LM8 list."""
    return {"legacy_lm8": LEGACY_LM8, "corrected_lm9": CORRECTED_LM9}[version]


def integer_key(values: pd.Series) -> pd.Series:
    """Match integer-valued vendor IDs without a lossy conversion through float."""
    value = values.astype("string")
    if not value.str.fullmatch(r"[0-9]+(?:\.0+)?").fillna(False).all():
        raise ValueError(f"Missing or nonintegral event identifier: {values.name}")
    return value.str.replace(r"\.0+$", "", regex=True).str.lstrip("0").replace("", "0")


def event_identity(frame: pd.DataFrame) -> pd.DataFrame:
    keys = frame[list(EVENT_KEYS)].copy()
    for name in EVENT_KEYS[:-1]:
        keys[name] = integer_key(keys[name])
    keys["call_date"] = pd.to_datetime(keys.call_date, errors="raise").astype("datetime64[ns]")
    if keys.call_date.isna().any() or not keys.transcriptid.is_unique or not keys.keydevid.is_unique:
        raise ValueError("Missing date or duplicate Healthcare event identity")
    return keys.set_index("transcriptid")


def load_answer_vocabularies(path: Path) -> tuple[frozenset[str], frozenset[str]]:
    """Read the same nonzero flags and uppercase vocabulary as the archived producer."""
    dictionary = pd.read_csv(path, usecols=["Word", "Uncertainty", "Weak_Modal"])
    words = dictionary.Word.astype(str).str.upper()
    flags = dictionary[["Uncertainty", "Weak_Modal"]]
    if flags.isna().any(axis=None) or (dictionary.Word.isna() & flags.ne(0).any(axis=1)).any():
        raise ValueError("Missing LM category flags or an unreadable active word")
    return frozenset(words[flags.Uncertainty.ne(0)]), frozenset(words[flags.Weak_Modal.ne(0)])


def score_answers(components: pd.DataFrame, uncertainty: frozenset[str],
                  weak_modal: frozenset[str]) -> dict[str, int | float]:
    """Use the archived CIQ answer section with complete components and no role filter."""
    answers = components.loc[components.transcriptcomponenttypeid.eq(4), "componenttext"]
    counts = Counter(token.upper() for text in answers.fillna("") for token in WORD.findall(text))
    n = counts.total()
    u = sum(counts[word] for word in uncertainty)
    w = sum(counts[word] for word in weak_modal)
    return {
        "words_answers": n, "uncertainty_count": u, "weak_modal_count": w,
        "uncertainty_answers": 1000 * u / n if n else float("nan"),
        "hedging_answers": 1000 * w / n if n else float("nan"),
    }


def prior_four_change(events: pd.DataFrame, levels: pd.Series) -> pd.Series:
    """Apply the producer's PERMNO, archived call_date and four prior call positions."""
    ordered = events[["permno", "call_date"]].assign(level=levels).sort_values(["permno", "call_date"])
    prior = ordered.groupby("permno")["level"].transform(
        lambda call: call.shift(1).rolling(4, min_periods=1).mean()
    )
    return (ordered["level"] - prior).reindex(events.index)


def apply_corrected_lm9(frame: pd.DataFrame, correction: pd.DataFrame) -> pd.DataFrame:
    """Attach the corrected fields to a full or subset model frame, preserving its order."""
    keys = event_identity(frame)
    source_keys = event_identity(correction)
    if not keys.index.isin(source_keys.index).all() or not keys.equals(source_keys.loc[keys.index]):
        raise ValueError("Corrected LM9 event identity does not match the research frame")
    source = correction.set_index(source_keys.index).loc[keys.index]
    common = [c for c in CORRECTED_LM9 if c not in CHANGED_FIELDS]
    pd.testing.assert_frame_equal(frame[common].reset_index(drop=True),
                                  source[common].reset_index(drop=True),
                                  check_dtype=False, check_exact=False, atol=1e-12, rtol=0)
    result = frame.copy()
    for name in CHANGED_FIELDS:
        result[name] = source[name].to_numpy()
    return result
