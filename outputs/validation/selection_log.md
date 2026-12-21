# la select log

Target `car_2_20`, leg `main` (Model A residual), 22 rolling windows (2011Q1 to 2023Q4, build period only). Filters: missing <= 10%, top value <= 95%, |Spearman| <= 0.8, partial IC |t| >= 1.0 or q <= 0.2, sign share >= 0.625, VIF < 5.0.

## Selection frequency across windows

| group | feature | kept | coverage | redundant | partial_ic | sign_stability | vif | mean IC | mean t | other |
|---|---|---|---|---|---|---|---|---|---|---|
| dictionary | tone_prepared | 12/22 | 0 | 0 | 8 | 2 | 0 | 0.0037 | 0.39 |  |
| dictionary | tone_answers | 4/22 | 0 | 0 | 18 | 0 | 0 | -0.0010 | 0.01 |  |
| dictionary | tone_gap | 7/22 | 0 | 0 | 15 | 0 | 0 | -0.0026 | -0.11 |  |
| dictionary | uncertainty | 7/22 | 0 | 0 | 14 | 1 | 0 | 0.0004 | 0.06 |  |
| dictionary | hedging | 6/22 | 0 | 0 | 15 | 1 | 0 | 0.0141 | 0.69 |  |
| dictionary | non_answer_rate | 7/22 | 0 | 0 | 15 | 0 | 0 | -0.0029 | -0.12 |  |
| dictionary | d_tone | 7/22 | 0 | 0 | 15 | 0 | 0 | 0.0114 | 0.55 |  |
| dictionary | d_uncertainty | 9/22 | 0 | 0 | 12 | 1 | 0 | -0.0086 | -0.60 |  |
| dictionary | tone_resid | –/22 | 0 | 0 | 0 | 0 | 0 | – | – | model_stage |
| dictionary | beat_neg_tone | 6/22 | 0 | 0 | 16 | 0 | 0 | 0.0065 | 0.24 |  |
| dictionary | miss_pos_tone | 5/22 | 10 | 0 | 7 | 0 | 0 | -0.0107 | -0.65 |  |
| dictionary | sue_x_tone_prepared | 3/22 | 0 | 0 | 18 | 1 | 0 | 0.0044 | 0.27 |  |
| dictionary | sue_x_tone_answers | 2/22 | 0 | 0 | 20 | 0 | 0 | 0.0062 | 0.32 |  |
| dictionary | sue_x_tone_gap | 4/22 | 0 | 0 | 18 | 0 | 0 | -0.0015 | -0.09 |  |
| dictionary | guidance_change_x_tone_gap | 1/22 | 0 | 0 | 21 | 0 | 0 | 0.0052 | 0.12 |  |
| dictionary | guidance_width_x_uncertainty | 5/22 | 0 | 0 | 16 | 1 | 0 | 0.0071 | 0.42 |  |
| later | qa_relevance | 7/22 | 0 | 0 | 15 | 0 | 0 | -0.0028 | -0.33 |  |
| later | evasiveness | 11/22 | 0 | 0 | 11 | 0 | 0 | -0.0112 | -0.67 |  |
| later | d_evasiveness | 8/22 | 0 | 0 | 13 | 1 | 0 | -0.0024 | -0.14 |  |
| later | novelty | 6/22 | 0 | 0 | 15 | 1 | 0 | -0.0030 | -0.10 |  |
| later | div_qa_prepared | 6/22 | 0 | 0 | 16 | 0 | 0 | 0.0090 | 0.53 |  |
| finbert@prosus | finbert_tone_prepared | 9/22 | 0 | 0 | 12 | 1 | 0 | 0.0004 | -0.09 |  |
| finbert@prosus | finbert_tone_answers | 6/22 | 0 | 0 | 16 | 0 | 0 | 0.0080 | 0.40 |  |
| finbert@prosus | finbert_tone_gap | 7/22 | 0 | 10 | 5 | 0 | 0 | 0.0068 | 0.34 |  |
| finbert@prosus | finbert_tone_resid | –/22 | 0 | 0 | 0 | 0 | 0 | – | – | model_stage |
| finbert@prosus | beat_neg_finbert | 8/22 | 0 | 0 | 14 | 0 | 0 | 0.0091 | 0.39 |  |
| finbert@prosus | miss_pos_finbert | 0/22 | 15 | 0 | 7 | 0 | 0 | -0.0027 | -0.20 |  |
| finbert@prosus | sue_x_finbert_prepared | 4/22 | 0 | 0 | 17 | 1 | 0 | -0.0024 | -0.19 |  |
| finbert@prosus | sue_x_finbert_answers | 3/22 | 0 | 0 | 19 | 0 | 0 | 0.0116 | 0.67 |  |
| finbert@prosus | sue_x_finbert_gap | 4/22 | 0 | 0 | 18 | 0 | 0 | 0.0071 | 0.40 |  |
| finbert@prosus | guidance_change_x_finbert_gap | 2/22 | 0 | 0 | 20 | 0 | 0 | 0.0062 | 0.16 |  |
| finbert@tone | finbert_tone_prepared | 10/22 | 0 | 0 | 11 | 1 | 0 | 0.0067 | 0.27 |  |
| finbert@tone | finbert_tone_answers | 11/22 | 0 | 0 | 10 | 1 | 0 | 0.0153 | 0.98 |  |
| finbert@tone | finbert_tone_gap | 10/22 | 0 | 0 | 12 | 0 | 0 | 0.0051 | 0.20 |  |
| finbert@tone | finbert_tone_resid | –/22 | 0 | 0 | 0 | 0 | 0 | – | – | model_stage |
| finbert@tone | beat_neg_finbert | 7/22 | 0 | 0 | 15 | 0 | 0 | 0.0028 | 0.12 |  |
| finbert@tone | miss_pos_finbert | 0/22 | 16 | 0 | 6 | 0 | 0 | -0.0004 | -0.06 |  |
| finbert@tone | sue_x_finbert_prepared | 1/22 | 0 | 0 | 20 | 1 | 0 | -0.0012 | -0.07 |  |
| finbert@tone | sue_x_finbert_answers | 4/22 | 0 | 0 | 17 | 1 | 0 | 0.0076 | 0.47 |  |
| finbert@tone | sue_x_finbert_gap | 2/22 | 0 | 0 | 19 | 1 | 0 | 0.0043 | 0.25 |  |
| finbert@tone | guidance_change_x_finbert_gap | 3/22 | 0 | 0 | 19 | 0 | 0 | 0.0063 | 0.23 |  |

Redundant pairs: finbert_tone_gap ~ finbert_tone_prepared (10×).

## Kept dictionary set per window

| window | train | test | n_train | B |
|---|---|---|---|---|
| 0 | 2011Q1–2012Q4 | 2013Q1–2013Q2 | 3,559 | tone_prepared, tone_gap, tone_resid, beat_neg_tone, guidance_width_x_uncertainty |
| 1 | 2011Q3–2013Q2 | 2013Q3–2013Q4 | 3,629 | tone_prepared, uncertainty, non_answer_rate, tone_resid, beat_neg_tone |
| 2 | 2012Q1–2013Q4 | 2014Q1–2014Q2 | 3,700 | tone_prepared, d_tone, tone_resid, sue_x_tone_answers, guidance_width_x_uncertainty |
| 3 | 2012Q3–2014Q2 | 2014Q3–2014Q4 | 3,735 | uncertainty, non_answer_rate, d_tone, tone_resid |
| 4 | 2013Q1–2014Q4 | 2015Q1–2015Q2 | 3,771 | tone_prepared, non_answer_rate, d_tone, d_uncertainty, tone_resid |
| 5 | 2013Q3–2015Q2 | 2015Q3–2015Q4 | 3,747 | uncertainty, non_answer_rate, d_tone, d_uncertainty, tone_resid |
| 6 | 2014Q1–2015Q4 | 2016Q1–2016Q2 | 3,721 | uncertainty, d_uncertainty, tone_resid, miss_pos_tone |
| 7 | 2014Q3–2016Q2 | 2016Q3–2016Q4 | 3,687 | tone_gap, uncertainty, d_tone, tone_resid |
| 8 | 2015Q1–2016Q4 | 2017Q1–2017Q2 | 3,708 | tone_prepared, tone_answers, tone_resid, beat_neg_tone, sue_x_tone_answers |
| 9 | 2015Q3–2017Q2 | 2017Q3–2017Q4 | 3,734 | tone_prepared, tone_resid, sue_x_tone_gap |
| 10 | 2016Q1–2017Q4 | 2018Q1–2018Q2 | 3,775 | tone_resid, sue_x_tone_gap |
| 11 | 2016Q3–2018Q2 | 2018Q3–2018Q4 | 3,811 | tone_resid, guidance_width_x_uncertainty |
| 12 | 2017Q1–2018Q4 | 2019Q1–2019Q2 | 3,808 | tone_resid |
| 13 | 2017Q3–2019Q2 | 2019Q3–2019Q4 | 3,823 | tone_prepared, tone_gap, tone_resid, sue_x_tone_gap |
| 14 | 2018Q1–2019Q4 | 2020Q1–2020Q2 | 3,819 | tone_prepared, hedging, non_answer_rate, d_uncertainty, tone_resid, sue_x_tone_gap |
| 15 | 2018Q3–2020Q2 | 2020Q3–2020Q4 | 3,816 | tone_prepared, tone_gap, non_answer_rate, d_uncertainty, tone_resid, miss_pos_tone, guidance_width_x_uncertainty |
| 16 | 2019Q1–2020Q4 | 2021Q1–2021Q2 | 3,809 | tone_prepared, tone_answers, hedging, d_tone, d_uncertainty, tone_resid, miss_pos_tone, sue_x_tone_prepared |
| 17 | 2019Q3–2021Q2 | 2021Q3–2021Q4 | 3,793 | tone_gap, uncertainty, hedging, d_tone, d_uncertainty, tone_resid, miss_pos_tone, sue_x_tone_prepared, guidance_change_x_tone_gap |
| 18 | 2020Q1–2021Q4 | 2022Q1–2022Q2 | 3,805 | tone_gap, uncertainty, hedging, non_answer_rate, d_uncertainty, tone_resid, beat_neg_tone, miss_pos_tone, sue_x_tone_prepared |
| 19 | 2020Q3–2022Q2 | 2022Q3–2022Q4 | 3,801 | tone_prepared, tone_gap, hedging, tone_resid, beat_neg_tone |
| 20 | 2021Q1–2022Q4 | 2023Q1–2023Q2 | 3,819 | tone_prepared, tone_answers, d_uncertainty, tone_resid, beat_neg_tone |
| 21 | 2021Q3–2023Q2 | 2023Q3–2023Q4 | 3,844 | tone_answers, hedging, tone_resid, guidance_width_x_uncertainty |

## Freeze-time sign stability (whole build period, >= 9 years; report only, not used above)

| group | feature | years | same sign | mean IC | stable |
|---|---|---|---|---|---|
| dictionary | tone_prepared | 13 | 8 | 0.0076 | no |
| dictionary | tone_answers | 13 | 7 | -0.0033 | no |
| dictionary | tone_gap | 13 | 8 | -0.0089 | no |
| dictionary | uncertainty | 13 | 6 | 0.0019 | no |
| dictionary | hedging | 13 | 10 | 0.0124 | yes |
| dictionary | non_answer_rate | 13 | 9 | -0.0051 | yes |
| dictionary | d_tone | 13 | 7 | 0.0080 | no |
| dictionary | d_uncertainty | 13 | 8 | -0.0069 | no |
| dictionary | beat_neg_tone | 13 | 7 | 0.0053 | no |
| dictionary | miss_pos_tone | 13 | 8 | -0.0083 | no |
| dictionary | sue_x_tone_prepared | 13 | 7 | 0.0085 | no |
| dictionary | sue_x_tone_answers | 13 | 7 | 0.0043 | no |
| dictionary | sue_x_tone_gap | 13 | 8 | -0.0085 | no |
| dictionary | guidance_change_x_tone_gap | 13 | 8 | 0.0023 | no |
| dictionary | guidance_width_x_uncertainty | 13 | 10 | 0.0079 | yes |
| later | qa_relevance | 13 | 8 | -0.0043 | no |
| later | evasiveness | 13 | 9 | -0.0053 | yes |
| later | d_evasiveness | 13 | 7 | -0.0023 | no |
| later | novelty | 13 | 8 | -0.0058 | no |
| later | div_qa_prepared | 13 | 9 | 0.0073 | yes |
