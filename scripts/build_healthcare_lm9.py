"""Rebuild only Healthcare answer hedging and its change from local CIQ components."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from healthcare_research import fresh_directory
from linguistic_alpha.features.healthcare_lm import (
    CHANGED_FIELDS, EVENT_KEYS, apply_corrected_lm9, event_identity, integer_key,
    lm_features, load_answer_vocabularies, prior_four_change, score_answers,
)


OUTPUTS = ROOT / "outputs/healthcare_pit_gics"
DESTINATION = OUTPUTS / "corrected_lm9"
ARCHIVE = ROOT / "model_table_with_linguistic.csv"
EXTENSION = ROOT / "outputs/sp500_financial_extension/sp500_model_extended.csv"
PIT = OUTPUTS / "phase1_pit/event_audit_local.parquet"
DICTIONARY = ROOT / "data/MasterDictionary.csv"
RAW = ROOT / "data/raw"
WINDOW = ROOT / "outputs/healthcare_window_horizon_comparison"
UNIFIED = ROOT / "outputs/healthcare_unified_research"
TOL = 1e-12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_archive(path, columns):
    return pd.read_csv(path, usecols=columns, dtype={key: "string" for key in EVENT_KEYS},
                       float_precision="round_trip")


def validate_pit(health):
    audit = pd.read_parquet(PIT, columns=[*EVENT_KEYS, "static_healthcare", "pit_healthcare"])
    prepared = event_identity(health)
    identity = event_identity(audit)
    static = audit.set_index(identity.index).static_healthcare
    require(set(static.index[static]) == set(prepared.index), "Static Healthcare keys differ from Phase 1")
    pd.testing.assert_frame_equal(prepared, identity.loc[prepared.index])
    pit = audit.set_index(identity.index).pit_healthcare
    require(pit.sum() == 3492 and pit.index[pit].isin(prepared.index).all(), "Phase 1 PIT cohort differs")
    return pd.Series(pit.loc[prepared.index].to_numpy(), index=health.index, name="pit_healthcare")


def score_raw(events, uncertainty, weak_modal):
    normalized = integer_key(events.transcriptid).astype("int64")
    years = pd.to_datetime(events.call_date, errors="raise").dt.year
    sources, counts = [], {}
    for year, ids in normalized.groupby(years):
        path = RAW / f"ciq_transcript_component_{year}.parquet"
        columns = ["transcriptid", "componentorder", "transcriptcomponenttypeid", "componenttext"]
        raw = pq.read_table(path, columns=columns, filters=[("transcriptid", "in", ids.tolist())]).to_pandas()
        require(set(raw.transcriptid) == set(ids), f"Missing raw transcript components for {year}")
        require(not raw.duplicated(["transcriptid", "componentorder"]).any(),
                f"Duplicate or conflicting transcript components for {year}")
        for tid, components in raw.groupby("transcriptid", sort=False):
            counts[tid] = score_answers(components, uncertainty, weak_modal)
        sources.append((path.relative_to(ROOT).as_posix(), len(ids), len(raw)))
        print(f"{year}: matched {len(ids)} raw transcripts", flush=True)
    scores = pd.DataFrame.from_dict(counts, orient="index").loc[normalized]
    scores.index = events.index
    return scores, sources


def comparable(label, left, right):
    require(left.isna().equals(right.isna()), f"Missing-value patterns differ: {label}")
    np.testing.assert_allclose(left, right, atol=TOL, rtol=0, equal_nan=True, err_msg=label)


def compare(cohort, name, left, right):
    both = left.notna() & right.notna()
    neither = left.isna() & right.isna()
    exact = (both & left.eq(right)).sum()
    near = (both & np.isclose(left, right, atol=TOL, rtol=0)).sum()
    mismatch = (left.isna() ^ right.isna()).sum()
    out = dict(cohort=cohort, comparison=name, events=len(left), left_nonmissing=left.count(),
               right_nonmissing=right.count(), jointly_missing=neither.sum(), missing_differences=mismatch,
               left_missing_right_observed=(left.isna() & right.notna()).sum(),
               left_observed_right_missing=(left.notna() & right.isna()).sum(),
               equal_exactly_nonmissing=exact, unchanged_exactly=exact + neither.sum(),
               changed_exactly=len(left) - exact - neither.sum(),
               unchanged_at_tolerance=near + neither.sum(), changed_at_tolerance=len(left) - near - neither.sum(),
               max_absolute_paired_difference=(left[both] - right[both]).abs().max(),
               pearson=left[both].corr(right[both]), spearman=left[both].rank().corr(right[both].rank()))
    for label, values in (("left", left), ("right", right)):
        out.update({f"{label}_{key}": getattr(values, key)() for key in ("min", "median", "mean", "max")})
    return out


def summarize_features(legacy, result, features):
    rows, summary = [], []
    for cohort, mask in (("static_healthcare", pd.Series(True, index=result.index)),
                         ("historical_pit_healthcare", result.pit_healthcare)):
        old, new = legacy.loc[mask], result.loc[mask]
        for name in features:
            rows.append(compare(cohort, f"legacy_vs_corrected:{name}", old[name], new[name]))
            for version, values in (("historical_archive", old[name]), ("corrected_lm9", new[name])):
                summary.append(dict(cohort=cohort, version=version, feature=name, events=len(values),
                                    nonmissing=values.count(), missing=values.isna().sum(),
                                    distinct_nonmissing=values.nunique(), zero=values.eq(0).sum(),
                                    **{key: getattr(values, key)() for key in ("min", "median", "mean", "max")}))
        rows.append(compare(cohort, "corrected_hedging_vs_unchanged_uncertainty",
                            new.hedging_answers, new.uncertainty_answers))
        for i, left in enumerate(features):
            for right in features[i + 1:]:
                require(not np.allclose(new[left], new[right], atol=TOL, rtol=0, equal_nan=True),
                        f"Duplicate corrected LM9 columns: {cohort}, {left}, {right}")
    return pd.DataFrame(rows), pd.DataFrame(summary)


def build():
    legacy, features = lm_features("legacy_lm8"), lm_features("corrected_lm9")
    frozen = json.loads((WINDOW / "frozen_research_spec.json").read_text(encoding="utf-8"))
    unified = json.loads((UNIFIED / "frozen_unified_spec.json").read_text(encoding="utf-8"))
    require(tuple(frozen["lm"]) == tuple(unified["existing_protocol"]["lm"]) == legacy and len(set(features)) == 9,
            "Versioned feature configuration does not match the frozen Healthcare LM8 manifest")
    uncertainty, weak_modal = load_answer_vocabularies(DICTIONARY)
    require((len(uncertainty), len(weak_modal), len(weak_modal & uncertainty)) == (297, 27, 27),
            "Expected archived project vocabulary is unavailable")
    cols = [*EVENT_KEYS, "sector", "words_answers", *features]
    panel = read_archive(ARCHIVE, cols)
    extension = read_archive(EXTENSION, cols)
    pd.testing.assert_frame_equal(panel, extension, check_exact=True)
    hc = panel.sector.eq("Health Care")
    archived = panel.loc[hc].copy()
    require(len(panel) == 29698 and len(archived) == 3551, "Unexpected archive cohort size")
    pit = validate_pit(archived)
    require(archived.hedging_answers.equals(archived.uncertainty_answers)
            and archived.hedging_answers.isna().sum() == 7, "Frozen hedge/uncertainty duplication does not match")
    comparable("archived prior-four history", panel.hedging_answers_chg,
               prior_four_change(panel, panel.hedging_answers))

    # Determine history dependencies before restricting to Healthcare. Missing rows
    # consume one of the four archived call positions just like observed rows do.
    ordered = panel.sort_values(["permno", "call_date"])
    current = ordered.sector.eq("Health Care")
    required = current.copy()
    for lag in range(1, 5):
        required |= current.groupby(ordered.permno).shift(-lag, fill_value=False)
    history = ordered.loc[required]
    require(not history.duplicated(["permno", "call_date"]).any(), "Indeterminate call-date order in required history")
    scores, sources = score_raw(history, uncertainty, weak_modal)
    require(history.words_answers.eq(scores.words_answers).all(), "Raw answer token denominators differ from archive")
    comparable("raw uncertainty levels", history.uncertainty_answers, scores.uncertainty_answers)
    comparable("raw union levels when W is contained in U", history.hedging_answers, scores.uncertainty_answers)
    require(scores.weak_modal_count.le(scores.uncertainty_count).all(), "Weak Modal counts exceed the subset bound")
    corrected = archived[[*EVENT_KEYS, *features]].assign(pit_healthcare=pit)
    corrected["hedging_answers"] = scores.hedging_answers.reindex(archived.index)
    corrected["hedging_answers_chg"] = prior_four_change(
        panel, scores.hedging_answers.reindex(panel.index)
    ).loc[archived.index]

    # Independent replay uses explicit relative row positions rather than pandas rolling.
    expected = {}
    for _, group in history.groupby("permno", sort=False):
        levels = scores.loc[group.index, "hedging_answers"].to_numpy()
        for i, idx in enumerate(group.index):
            if hc.at[idx]:
                prior = levels[max(i - 4, 0):i]
                prior = prior[np.isfinite(prior)]
                expected[idx] = levels[i] - prior.mean() if prior.size else np.nan
    comparable("independent corrected prior-four change", corrected.hedging_answers_chg,
               pd.Series(expected).loc[archived.index])
    for key in (*EVENT_KEYS, *(f for f in features if f not in CHANGED_FIELDS)):
        pd.testing.assert_series_equal(archived[key], corrected[key], check_exact=True)
    require(all(archived[c].isna().equals(corrected[c].isna()) for c in CHANGED_FIELDS),
            "The correction changed the archived missingness convention")
    pd.testing.assert_frame_equal(apply_corrected_lm9(archived, corrected)[list(features)],
                                  corrected[list(features)], check_exact=True)
    comparison, summary = summarize_features(archived, corrected, features)
    max_u_error = (history.uncertainty_answers - scores.uncertainty_answers).abs().max()
    return corrected, comparison, summary, sources, len(history), max_u_error


def report(comparison, sources, history_size, uncertainty_error):
    active = comparison.loc[comparison.comparison.isin([
        f"legacy_vs_corrected:{c}" for c in CHANGED_FIELDS] + ["corrected_hedging_vs_unchanged_uncertainty"])]
    rows = [f"| {r.cohort} | {r.comparison} | {r.left_nonmissing} → {r.right_nonmissing} | "
            f"{r.changed_exactly} | {r.unchanged_exactly} | {r.equal_exactly_nonmissing} | "
            f"{r.jointly_missing} | {r.missing_differences} | {r.pearson:.6f} | {r.spearman:.6f} |"
            for r in active.itertuples(index=False)]
    provenance = [f"| {path} | {calls} | {components} |" for path, calls, components in sources]
    return f"""# Healthcare LM9 feature validation

## Source and correction

The archived producer is `6065508:sp500_pipeline.py`. `WORD` and section routing are at lines 452–470, dictionary loading and the union at 473–483, token counting and per-1,000 normalization at 486–502, answer extraction and feature assignment at 529–545, and the change calculation at 565–569. The production role field only supplies `share_answers_by_execs`. Answers are the complete Capital IQ answer components (type 4). Prepared remarks, questions and operator components are excluded here. No additional role filter or paragraph truncation is applied. The raw component replay matched all {history_size:,} answer word denominators. The maximum absolute error replaying the archived Uncertainty values was {uncertainty_error:.3g}.

Use the tracked project Loughran–McDonald `data/MasterDictionary.csv` (Git introduction `3bd623f`, SHA-256 `{sha256(DICTIONARY)}`). Its file name and header do not identify an official edition. The relevant columns are `Word`, `Uncertainty` and `Weak_Modal`. Uppercase dictionary words with nonzero category flags. There are 297 Uncertainty words and 27 Weak Modal words, all 27 in their intersection. The union therefore reproduced Uncertainty both logically and on the archived answer data. Match uppercase `[A-Za-z]+` tokens with repetition. Divide each category count by the count of all answer tokens and multiply by 1,000. Use missing when there are no answer tokens. `uncertainty_answers` retains the archived value. Corrected `hedging_answers` counts Weak Modal words only. `hedging_prepared` retains its original union vocabulary.

For `hedging_answers_chg`, sort the entire archive by `permno` and archived `call_date`, subtract the observed mean of the four immediately preceding call positions for the same PERMNO, and leave missing if the current rate or the entire prior window is missing. Missing rates consume a call position and are omitted from the mean. There is no further scaling or normalization. No call-date ties entered the required history. The independent positional replay of the change agreed within {TOL:g}. The other seven fields retained their exact values and missing patterns.

## Reconciliation

| Cohort | Comparison | Observed left → right | Different | Equal including joint missing | Equal observed | Joint missing | Missing changes | Pearson | Spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
{chr(10).join(rows)}

The comparison CSV also includes exact and tolerance-based row counts, minimum, median, mean, maximum and maximum paired change. No pair of the nine corrected columns is a duplicate at an absolute tolerance of {TOL:g} in either cohort. The distribution CSV covers every archived and corrected field separately. The feature CSV has 3,551 rows in exact archive order with original event-key strings, nine LM fields and the existing Phase 1 `pit_healthcare` flag (3,492 true). It retains events with missing values.

## Version selection

`linguistic_alpha.features.healthcare_lm.lm_features` requires either `legacy_lm8` or `corrected_lm9` explicitly. The legacy columns match the existing window/horizon and unified specifications. Future Model B may select from `corrected_lm9` and Model B* may use all nine. `apply_corrected_lm9` verifies event identity and the seven unchanged fields before inserting the two corrections. Use corrected fields only with the corrected feature version. A, C and C* retain their prior definitions. Existing model-input manifests, selection code, controls, FinBERT features and predicted results stay frozen.

Run `python scripts/build_healthcare_lm9.py` from the repository root. The destination must be fresh. The event-level output is local and Git-ignored. This workflow does not fit models or access the network.

## Validated local inputs

- Archive `{ARCHIVE.relative_to(ROOT).as_posix()}` SHA-256 `{sha256(ARCHIVE)}`. All used values and row keys agree exactly with the financial-extension copy.
- Historical GICS cohort `{PIT.relative_to(ROOT).as_posix()}` SHA-256 `{sha256(PIT)}`. The indicators are read from Phase 1.

| Capital IQ component shard | Transcripts matched | Component rows |
| --- | ---: | ---: |
{chr(10).join(provenance)}
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DESTINATION, help="Fresh local destination")
    arguments = parser.parse_args()
    out = arguments.out.resolve()
    require(not out.exists(), f"Output already exists: {out}")
    corrected, comparison, summary, sources, n, uncertainty_error = build()
    notes = report(comparison, sources, n, uncertainty_error)
    fresh_directory(out)
    tables = {"corrected_lm9_features.csv": corrected,
              "lm9_vs_legacy_comparison.csv": comparison, "lm9_feature_summary.csv": summary}
    for filename, table in tables.items():
        table.to_csv(out / filename, index=False, mode="x", encoding="utf-8")
        reloaded = pd.read_csv(out / filename, dtype={c: "string" for c in EVENT_KEYS if c in table},
                               float_precision="round_trip")
        pd.testing.assert_frame_equal(table.reset_index(drop=True), reloaded, check_exact=True)
    with (out / "lm9_validation_report.md").open("x", encoding="utf-8") as file:
        file.write(notes)
    print(f"Corrected {len(corrected):,} Healthcare events ({corrected.pit_healthcare.sum():,} PIT) in {out}")


if __name__ == "__main__":
    main()
