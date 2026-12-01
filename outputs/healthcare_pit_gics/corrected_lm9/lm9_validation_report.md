# Healthcare LM9 feature validation

## Source and correction

The archived producer is `6065508:sp500_pipeline.py`. `WORD` and section routing are at lines 452–470, dictionary loading and the union at 473–483, token counting and per-1,000 normalization at 486–502, answer extraction and feature assignment at 529–545, and the change calculation at 565–569. The production role field only supplies `share_answers_by_execs`. Answers are the complete Capital IQ answer components (type 4). Prepared remarks, questions and operator components are excluded here. No additional role filter or paragraph truncation is applied. The raw component replay matched all 3,551 answer word denominators. The maximum absolute error replaying the archived Uncertainty values was 0.

Use the tracked project Loughran–McDonald `data/MasterDictionary.csv` (Git introduction `3bd623f`, SHA-256 `e2d1328682bab7d2187684fb9f5420bb730401c9eefc00daf835edd203f4859d`). Its file name and header do not identify an official edition. The relevant columns are `Word`, `Uncertainty` and `Weak_Modal`. Uppercase dictionary words with nonzero category flags. There are 297 Uncertainty words and 27 Weak Modal words, all 27 in their intersection. The union therefore reproduced Uncertainty both logically and on the archived answer data. Match uppercase `[A-Za-z]+` tokens with repetition. Divide each category count by the count of all answer tokens and multiply by 1,000. Use missing when there are no answer tokens. `uncertainty_answers` retains the archived value. Corrected `hedging_answers` counts Weak Modal words only. `hedging_prepared` retains its original union vocabulary.

For `hedging_answers_chg`, sort the entire archive by `permno` and archived `call_date`, subtract the observed mean of the four immediately preceding call positions for the same PERMNO, and leave missing if the current rate or the entire prior window is missing. Missing rates consume a call position and are omitted from the mean. There is no further scaling or normalization. No call-date ties entered the required history. The independent positional replay of the change agreed within 1e-12. The other seven fields retained their exact values and missing patterns.

## Reconciliation

| Cohort | Comparison | Observed left → right | Different | Equal including joint missing | Equal observed | Joint missing | Missing changes | Pearson | Spearman |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| static_healthcare | legacy_vs_corrected:hedging_answers | 3544 → 3544 | 3544 | 7 | 0 | 7 | 0 | 0.685402 | 0.673754 |
| static_healthcare | legacy_vs_corrected:hedging_answers_chg | 3448 → 3448 | 3448 | 103 | 0 | 103 | 0 | 0.629112 | 0.612328 |
| static_healthcare | corrected_hedging_vs_unchanged_uncertainty | 3544 → 3544 | 3544 | 7 | 0 | 7 | 0 | 0.685402 | 0.673754 |
| historical_pit_healthcare | legacy_vs_corrected:hedging_answers | 3485 → 3485 | 3485 | 7 | 0 | 7 | 0 | 0.684857 | 0.673767 |
| historical_pit_healthcare | legacy_vs_corrected:hedging_answers_chg | 3392 → 3392 | 3392 | 100 | 0 | 100 | 0 | 0.629702 | 0.613185 |
| historical_pit_healthcare | corrected_hedging_vs_unchanged_uncertainty | 3485 → 3485 | 3485 | 7 | 0 | 7 | 0 | 0.684857 | 0.673767 |

The comparison CSV also includes exact and tolerance-based row counts, minimum, median, mean, maximum and maximum paired change. No pair of the nine corrected columns is a duplicate at an absolute tolerance of 1e-12 in either cohort. The distribution CSV covers every archived and corrected field separately. The feature CSV has 3,551 rows in exact archive order with original event-key strings, nine LM fields and the existing Phase 1 `pit_healthcare` flag (3,492 true). It retains events with missing values.

## Version selection

`linguistic_alpha.features.healthcare_lm.lm_features` requires either `legacy_lm8` or `corrected_lm9` explicitly. The legacy columns match the existing window/horizon and unified specifications. Future Model B may select from `corrected_lm9` and Model B* may use all nine. `apply_corrected_lm9` verifies event identity and the seven unchanged fields before inserting the two corrections. Use corrected fields only with the corrected feature version. A, C and C* retain their prior definitions. Existing model-input manifests, selection code, controls, FinBERT features and predicted results stay frozen.

Run `python scripts/build_healthcare_lm9.py` from the repository root. The destination must be fresh. The event-level output is local and Git-ignored. This workflow does not fit models or access the network.

## Validated local inputs

- Archive `model_table_with_linguistic.csv` SHA-256 `833d76f72ed6ce22674ea551ff60e135360d62d76806a0dfbc7f7681eb7c3ffb`. All used values and row keys agree exactly with the financial-extension copy.
- Historical GICS cohort `outputs/healthcare_pit_gics/phase1_pit/event_audit_local.parquet` SHA-256 `1dd31384d038800ad64ddf74e0dd2685ea58ca6ba95940868fb04cb014b7aba2`. The indicators are read from Phase 1.

| Capital IQ component shard | Transcripts matched | Component rows |
| --- | ---: | ---: |
| data/raw/ciq_transcript_component_2010.parquet | 198 | 16603 |
| data/raw/ciq_transcript_component_2011.parquet | 197 | 17501 |
| data/raw/ciq_transcript_component_2012.parquet | 200 | 16780 |
| data/raw/ciq_transcript_component_2013.parquet | 200 | 16104 |
| data/raw/ciq_transcript_component_2014.parquet | 197 | 14856 |
| data/raw/ciq_transcript_component_2015.parquet | 201 | 14480 |
| data/raw/ciq_transcript_component_2016.parquet | 216 | 15865 |
| data/raw/ciq_transcript_component_2017.parquet | 218 | 15378 |
| data/raw/ciq_transcript_component_2018.parquet | 216 | 15015 |
| data/raw/ciq_transcript_component_2019.parquet | 223 | 14784 |
| data/raw/ciq_transcript_component_2020.parquet | 229 | 14331 |
| data/raw/ciq_transcript_component_2021.parquet | 230 | 13381 |
| data/raw/ciq_transcript_component_2022.parquet | 206 | 11889 |
| data/raw/ciq_transcript_component_2023.parquet | 208 | 11937 |
| data/raw/ciq_transcript_component_2024.parquet | 205 | 11898 |
| data/raw/ciq_transcript_component_2025.parquet | 214 | 12061 |
| data/raw/ciq_transcript_component_2026.parquet | 193 | 10329 |
