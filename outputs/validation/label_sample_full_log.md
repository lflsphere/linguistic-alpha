# F3 label sample (full history): sampling log

Built by `scripts/labeling/build_label_sample_full.py` from `data/interim` (`la transcripts`, version rule `latest_before_day0_close`). Seed 42.

## Call attrition

| Step | Calls before | Calls after | Dropped |
|---|---|---|---|
| Earnings calls (event type) | 44,107 | 44,107 | 0 |
| Call date 2011-01-01 to 2023-12-31 | 44,107 | 34,427 | 9,680 |
| CIQ companyid -> gvkey (date-valid) | 34,427 | 34,392 | 35 |
| gvkey -> permno (CCM LU/LC, date-valid) | 34,392 | 33,746 | 646 |
| S&P 500 member on call date | 33,746 | 24,740 | 9,006 |
| One permno per call (share_class_rule) | 24,740 | 24,740 | 0 |
| GICS sector valid on call date | 24,740 | 24,717 | 23 |
| Has at least one parsed Q&A pair | 24,717 | 24,432 | 285 |
| Has a pair with a non-empty answer | 24,432 | 24,431 | 1 |

Calls with more than one member permno: 157. Calls with no CCM linkprim P link among their member permnos, so the market-cap rule applies (most have a single permno): 722.
Pairs before / after dropping empty answers: 570,351 / 564,152.

## Draw

Year x GICS sector cells, 3 pairs per cell, at most 1 call per firm per year, at most 2 pairs per call (a second pair from a call only when the cell has fewer eligible calls than needed). Sector is the GICS history valid on the call date.

Total pairs: **414** from **414** calls, 299 firms; call dates 2011-01-06 to 2023-11-09.

### Pairs by year x sector

| year | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 | 60 | total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2011 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 30 |
| 2012 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 30 |
| 2013 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 30 |
| 2014 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 30 |
| 2015 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 0 | 30 |
| 2016 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |
| 2017 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |
| 2018 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |
| 2019 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |
| 2020 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |
| 2021 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |
| 2022 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |
| 2023 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 33 |

### Cells below target

| year | gsector | eligible_calls | calls_drawn | pairs |
|---|---|---|---|---|
| 2011 | 60 | 0 | 0 | 0 |
| 2012 | 60 | 0 | 0 | 0 |
| 2013 | 60 | 0 | 0 | 0 |
| 2014 | 60 | 0 | 0 | 0 |
| 2015 | 60 | 0 | 0 | 0 |
