# la model log

Build period only, 22 rolling windows (2011Q1 to 2023Q4); targets car_2_20; legs main, comparison; estimators ols, lasso, ridge, enet; language from `la select` on. Gross predictions only: evaluation is `la evaluate`.

Skipped / notes: C: FinBERT columns not available; C_alone: FinBERT columns not available.

| target | leg | model | estimator | windows | test rows | missing pred | language cols (mean) | non-zero (mean) | all-zero windows | largest penalty | smallest penalty |
|---|---|---|---|---|---|---|---|---|---|---|---|
| car_2_20 | main | A | ols | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | main | A | lasso | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | main | A | ridge | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | main | A | enet | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | main | B | ols | 22 | 20,957 | 0.00% | 4.9 | – | – | – | – |
| car_2_20 | main | B | lasso | 22 | 20,957 | 0.00% | 4.9 | 2.8 | 7 | 8 | 5 |
| car_2_20 | main | B | ridge | 22 | 20,957 | 0.00% | 4.9 | 4.9 | – | 4 | 2 |
| car_2_20 | main | B | enet | 22 | 20,957 | 0.00% | 4.9 | 2.7 | 8 | 8 | 5 |
| car_2_20 | comparison | A | ols | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | comparison | A | lasso | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | comparison | A | ridge | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | comparison | A | enet | 22 | 20,957 | 0.00% | 0.0 | – | – | – | – |
| car_2_20 | comparison | B | ols | 22 | 20,957 | 0.00% | 4.9 | – | – | – | – |
| car_2_20 | comparison | B | lasso | 22 | 20,957 | 0.00% | 4.9 | 2.8 | 6 | 9 | 5 |
| car_2_20 | comparison | B | ridge | 22 | 20,957 | 0.00% | 4.9 | 4.9 | – | 4 | 2 |
| car_2_20 | comparison | B | enet | 22 | 20,957 | 0.00% | 4.9 | 2.8 | 7 | 9 | 5 |

Largest / smallest penalty: windows whose validated penalty sits at the top of the grid (lasso / enet: every language coefficient 0, i.e. Model A) or at its bottom (1e-4 of the top: close to OLS).

## Elastic net, Model B, leg `main`: language kept per window

| window | test | language in | non-zero | alpha | l1_ratio |
|---|---|---|---|---|---|
| 0 | 2013Q1–2013Q2 | 5 | – | 1.37e-02 | 0.1 |
| 1 | 2013Q3–2013Q4 | 5 | – | 1.37e-02 | 0.1 |
| 2 | 2014Q1–2014Q2 | 5 | d_tone, sue_x_tone_answers | 6.44e-04 | 0.9 |
| 3 | 2014Q3–2014Q4 | 4 | uncertainty, non_answer_rate, d_tone, tone_resid | 1.85e-06 | 0.1 |
| 4 | 2015Q1–2015Q2 | 5 | d_tone, d_uncertainty | 9.12e-03 | 0.1 |
| 5 | 2015Q3–2015Q4 | 5 | non_answer_rate, d_tone, d_uncertainty, tone_resid | 1.64e-03 | 0.1 |
| 6 | 2016Q1–2016Q2 | 4 | – | 1.11e-02 | 0.1 |
| 7 | 2016Q3–2016Q4 | 4 | tone_gap, uncertainty, d_tone, tone_resid | 6.43e-04 | 0.1 |
| 8 | 2017Q1–2017Q2 | 5 | – | 2.48e-02 | 0.1 |
| 9 | 2017Q3–2017Q4 | 3 | – | 1.82e-02 | 0.1 |
| 10 | 2018Q1–2018Q2 | 2 | sue_x_tone_gap | 5.42e-03 | 0.1 |
| 11 | 2018Q3–2018Q4 | 2 | guidance_width_x_uncertainty | 4.02e-04 | 0.9 |
| 12 | 2019Q1–2019Q2 | 1 | – | 4.57e-03 | 0.1 |
| 13 | 2019Q3–2019Q4 | 4 | tone_prepared, tone_resid, sue_x_tone_gap | 2.33e-04 | 0.9 |
| 14 | 2020Q1–2020Q2 | 6 | – | 1.41e-02 | 0.1 |
| 15 | 2020Q3–2020Q4 | 7 | tone_prepared, tone_gap, non_answer_rate, d_uncertainty, tone_resid, miss_pos_tone, guidance_width_x_uncertainty | 3.21e-06 | 0.1 |
| 16 | 2021Q1–2021Q2 | 8 | tone_prepared, tone_answers, hedging, d_tone, d_uncertainty, tone_resid, miss_pos_tone, sue_x_tone_prepared | 4.33e-07 | 0.9 |
| 17 | 2021Q3–2021Q4 | 9 | tone_gap, uncertainty, hedging, d_tone, d_uncertainty, tone_resid, miss_pos_tone, sue_x_tone_prepared, guidance_change_x_tone_gap | 4.75e-07 | 0.9 |
| 18 | 2022Q1–2022Q2 | 9 | hedging, non_answer_rate, d_uncertainty, beat_neg_tone, miss_pos_tone, sue_x_tone_prepared | 9.68e-03 | 0.1 |
| 19 | 2022Q3–2022Q4 | 5 | – | 2.02e-02 | 0.1 |
| 20 | 2023Q1–2023Q2 | 5 | tone_prepared, tone_answers, d_uncertainty, tone_resid, beat_neg_tone | 7.83e-05 | 0.1 |
| 21 | 2023Q3–2023Q4 | 4 | tone_answers, hedging, tone_resid, guidance_width_x_uncertainty | 2.21e-07 | 0.9 |
