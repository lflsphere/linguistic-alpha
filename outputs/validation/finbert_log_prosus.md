# la finbert log: checkpoint `prosus`

Checkpoint `ProsusAI/finbert` at `0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031`, float16, max 128 tokens, sentences of >= 4 words; text anonymised (own-firm-name+year-v1). Tone = mean P(positive) − P(negative) per section.

Events: 29,799; with FinBERT prepared tone 99.94%, answers tone 99.33%. This run scored 0 calls (0 sentences) in 0.0 min. Cache scored on Tesla T4 (torch 2.14.1+cu130, transformers 5.22.1), finished 2026-11-30T22:28:24Z.

| year | events | tone prepared | tone answers | sentences prepared | sentences answers |
|---|---|---|---|---|---|
| 2011 | 1,761 | 0.344 | 0.186 | 152 | 186 |
| 2012 | 1,823 | 0.318 | 0.182 | 154 | 190 |
| 2013 | 1,897 | 0.328 | 0.192 | 150 | 191 |
| 2014 | 1,892 | 0.357 | 0.202 | 149 | 194 |
| 2015 | 1,847 | 0.337 | 0.199 | 151 | 197 |
| 2016 | 1,883 | 0.334 | 0.198 | 149 | 198 |
| 2017 | 1,913 | 0.367 | 0.209 | 144 | 197 |
| 2018 | 1,919 | 0.392 | 0.219 | 149 | 197 |
| 2019 | 1,925 | 0.369 | 0.213 | 144 | 198 |
| 2020 | 1,899 | 0.308 | 0.186 | 157 | 209 |
| 2021 | 1,925 | 0.407 | 0.228 | 148 | 209 |
| 2022 | 1,915 | 0.388 | 0.211 | 145 | 208 |
| 2023 | 1,942 | 0.377 | 0.216 | 140 | 200 |
| 2024 | 1,926 | 0.400 | 0.228 | 138 | 202 |
| 2025 | 1,928 | 0.425 | 0.232 | 137 | 206 |
| 2026 | 1,404 | 0.457 | 0.247 | 136 | 209 |

Spearman with dictionary tone (same call): finbert_tone_prepared vs TONE_P: 0.72; finbert_tone_answers vs TONE_Q: 0.67.
