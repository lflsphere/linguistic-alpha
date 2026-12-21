# la features log

29,799 events, 63 quarters (2011Q1 to 2026Q3). Standardised within the calendar quarter of Day 0; winsor 1%/99%; tone flags use the bottom / top 33% of the quarter.

- Text version matches the event's transcript: 29,758 (99.86%); the other 41 events have no text measures.
- FinBERT legs: `prosus`, `tone` (one `features_finbert_<name>` table each; C and C_alone run per leg).
- `tone_resid` / `finbert_tone_resid`: model stage (fitted inside each training window).

## Columns

| table | column | scheme | missing % | mean | sd | min | max |
|---|---|---|---|---|---|---|---|
| features_communication_state | tone_prepared | winsor_z | 0.2% | 0.000 | 0.999 | -5.448 | 2.144 |
| features_communication_state | tone_answers | winsor_z | 0.7% | 0.000 | 0.999 | -3.403 | 2.281 |
| features_communication_state | tone_gap | winsor_z | 0.8% | 0.000 | 0.999 | -3.106 | 5.388 |
| features_communication_state | tone_call | winsor_z | 0.1% | -0.000 | 0.999 | -3.213 | 2.164 |
| features_communication_state | uncertainty | log_z | 0.1% | 0.000 | 0.999 | -5.640 | 4.992 |
| features_communication_state | hedging | log_z | 0.1% | -0.000 | 0.999 | -6.063 | 3.834 |
| features_communication_state | text_match | flag | 0.0% | 0.999 | 0.037 | 0.000 | 1.000 |
| features_interaction_quality | qa_relevance | z | 1.0% | 0.000 | 0.999 | -4.872 | 6.767 |
| features_interaction_quality | evasiveness | rank01 | 1.0% | 0.500 | 0.289 | 0.000 | 1.000 |
| features_interaction_quality | non_answer_rate | rank01 | 1.0% | 0.500 | 0.279 | 0.150 | 1.000 |
| features_interaction_quality | has_qa | flag | 0.0% | 0.990 | 0.098 | 0.000 | 1.000 |
| features_consistency | d_tone | winsor_z | 6.1% | -0.000 | 0.999 | -3.378 | 2.751 |
| features_consistency | d_uncertainty | winsor_z | 6.1% | -0.000 | 0.999 | -2.741 | 3.300 |
| features_consistency | d_evasiveness | winsor_z | 8.2% | 0.000 | 0.999 | -2.760 | 2.824 |
| features_consistency | novelty | z | 1.3% | 0.000 | 0.999 | -1.761 | 15.882 |
| features_consistency | div_qa_prepared | winsor_z | 0.1% | -0.000 | 0.999 | -1.610 | 6.825 |
| features_consistency | has_history | flag | 0.0% | 0.939 | 0.240 | 0.000 | 1.000 |
| features_interactions | beat_neg_tone | interaction | 0.6% | 0.220 | 0.414 | 0.000 | 1.000 |
| features_interactions | miss_pos_tone | interaction | 0.6% | 0.049 | 0.216 | 0.000 | 1.000 |
| features_interactions | sue_x_tone_prepared | interaction | 0.7% | 0.014 | 0.084 | -0.249 | 0.249 |
| features_interactions | sue_x_tone_answers | interaction | 1.2% | 0.010 | 0.084 | -0.250 | 0.249 |
| features_interactions | sue_x_tone_gap | interaction | 1.2% | -0.004 | 0.084 | -0.248 | 0.245 |
| features_interactions | guidance_change_x_tone_gap | interaction | 0.8% | -0.005 | 0.110 | -0.500 | 0.500 |
| features_interactions | guidance_width_x_uncertainty | interaction | 0.1% | 0.004 | 0.057 | -0.249 | 0.250 |
| controls_std | sue_ts | winsor_rank01 | 0.5% | 0.500 | 0.289 | 0.004 | 0.996 |
| controls_std | rev_sue | winsor_rank01 | 0.0% | 0.500 | 0.289 | 0.004 | 0.996 |
| controls_std | size | winsor_z | 0.0% | -0.000 | 0.999 | -2.026 | 3.396 |
| controls_std | bm | winsor_z | 4.1% | 0.000 | 0.999 | -1.384 | 4.306 |
| controls_std | mom | winsor_z | 0.3% | -0.000 | 0.999 | -2.744 | 5.946 |
| controls_std | vol_pre | winsor_z | 0.0% | 0.000 | 0.999 | -1.587 | 4.801 |
| controls_std | n_analysts | log_winsor_z | 0.1% | 0.000 | 0.999 | -3.337 | 2.371 |
| controls_std | dispersion | log_winsor_z | 0.3% | -0.000 | 0.999 | -0.805 | 7.022 |
| controls_std | net_revisions | winsor_z | 0.0% | -0.000 | 0.999 | -4.244 | 3.707 |
| controls_std | forecast_range | winsor_z | 0.0% | -0.000 | 0.999 | -0.923 | 6.624 |
| controls_std | guidance_vs_consensus | winsor_scale_reported | 0.0% | -0.070 | 0.721 | -7.323 | 5.513 |
| controls_std | guidance_width | winsor_scale_reported | 0.0% | 0.427 | 0.831 | 0.000 | 6.683 |
| controls_std | car_m1_1 | winsor | 0.0% | -0.001 | 0.059 | -0.258 | 0.260 |
| controls_std | car_0_1 | winsor | 0.0% | -0.001 | 0.057 | -0.247 | 0.263 |
| controls_std | guidance_given | none | 0.0% | 0.782 | 0.413 | 0.000 | 1.000 |
| controls_std | guidance_change | none | 0.0% | 0.056 | 0.375 | -1.000 | 1.000 |
| controls_std | version_final | none | 0.0% | 0.869 | 0.337 | 0.000 | 1.000 |
| controls_std | rev_sue_missing | flag | 0.0% | 0.002 | 0.050 | 0.000 | 1.000 |
| controls_std | guidance_vs_consensus_missing | flag | 0.0% | 0.496 | 0.500 | 0.000 | 1.000 |
| controls_std | guidance_width_missing | flag | 0.0% | 0.481 | 0.500 | 0.000 | 1.000 |
| controls_std | guidance_change_missing | flag | 0.0% | 0.759 | 0.428 | 0.000 | 1.000 |
| controls_std | net_revisions_missing | flag | 0.0% | 0.001 | 0.028 | 0.000 | 1.000 |
| controls_std | forecast_range_missing | flag | 0.0% | 0.001 | 0.028 | 0.000 | 1.000 |
| features_finbert_prosus | finbert_tone_prepared | winsor_z | 0.1% | -0.000 | 0.999 | -3.402 | 2.340 |
| features_finbert_prosus | finbert_tone_answers | winsor_z | 0.7% | 0.000 | 0.999 | -2.533 | 2.949 |
| features_finbert_prosus | finbert_tone_gap | winsor_z | 0.7% | 0.000 | 0.999 | -2.363 | 3.676 |
| features_finbert_prosus | beat_neg_finbert | interaction | 1.2% | 0.214 | 0.410 | 0.000 | 1.000 |
| features_finbert_prosus | miss_pos_finbert | interaction | 1.2% | 0.043 | 0.203 | 0.000 | 1.000 |
| features_finbert_prosus | sue_x_finbert_prepared | interaction | 0.6% | 0.017 | 0.083 | -0.246 | 0.249 |
| features_finbert_prosus | sue_x_finbert_answers | interaction | 1.2% | 0.012 | 0.083 | -0.249 | 0.247 |
| features_finbert_prosus | sue_x_finbert_gap | interaction | 1.2% | -0.011 | 0.084 | -0.248 | 0.247 |
| features_finbert_prosus | guidance_change_x_finbert_gap | interaction | 0.7% | -0.010 | 0.110 | -0.500 | 0.500 |
| features_finbert_tone | finbert_tone_prepared | winsor_z | 0.1% | -0.000 | 0.999 | -3.498 | 2.294 |
| features_finbert_tone | finbert_tone_answers | winsor_z | 0.7% | 0.000 | 0.999 | -2.496 | 2.748 |
| features_finbert_tone | finbert_tone_gap | winsor_z | 0.7% | 0.000 | 0.999 | -2.439 | 3.689 |
| features_finbert_tone | beat_neg_finbert | interaction | 1.2% | 0.209 | 0.407 | 0.000 | 1.000 |
| features_finbert_tone | miss_pos_finbert | interaction | 1.2% | 0.041 | 0.197 | 0.000 | 1.000 |
| features_finbert_tone | sue_x_finbert_prepared | interaction | 0.6% | 0.019 | 0.083 | -0.246 | 0.249 |
| features_finbert_tone | sue_x_finbert_answers | interaction | 1.2% | 0.014 | 0.083 | -0.248 | 0.249 |
| features_finbert_tone | sue_x_finbert_gap | interaction | 1.2% | -0.010 | 0.084 | -0.249 | 0.249 |
| features_finbert_tone | guidance_change_x_finbert_gap | interaction | 0.7% | -0.009 | 0.110 | -0.500 | 0.500 |

## Missing text measures by year (%)

| year | tone_prepared | qa_relevance | d_tone | novelty |
|---|---|---|---|---|
| 2011 | 0.2 | 1.6 | 36.1 | 4.3 |
| 2012 | 0.2 | 1.0 | 6.6 | 1.5 |
| 2013 | 0.2 | 1.4 | 5.1 | 1.1 |
| 2014 | 0.3 | 1.9 | 4.2 | 1.2 |
| 2015 | 0.2 | 1.4 | 4.3 | 1.2 |
| 2016 | 0.3 | 1.3 | 5.8 | 1.7 |
| 2017 | 0.2 | 1.2 | 6.0 | 1.7 |
| 2018 | 0.2 | 1.0 | 4.6 | 1.1 |
| 2019 | 0.1 | 0.6 | 4.4 | 0.8 |
| 2020 | 0.2 | 0.6 | 3.8 | 1.0 |
| 2021 | 0.1 | 0.4 | 3.4 | 0.8 |
| 2022 | 0.2 | 0.5 | 3.1 | 0.8 |
| 2023 | 0.4 | 0.6 | 2.8 | 0.9 |
| 2024 | 0.2 | 0.8 | 3.1 | 0.7 |
| 2025 | 0.3 | 0.6 | 3.0 | 0.8 |
| 2026 | 0.4 | 0.7 | 3.8 | 1.0 |
