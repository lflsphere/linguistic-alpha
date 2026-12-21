# la finbert log: checkpoint `tone`

Checkpoint `yiyanghkust/finbert-tone` at `4921590d3c0c3832c0efea24c8381ce0bda7844b`, float16, max 128 tokens, sentences of >= 4 words; text anonymised (own-firm-name+year-v1). Tone = mean P(positive) − P(negative) per section.

Events: 29,799; with FinBERT prepared tone 99.94%, answers tone 99.33%. This run scored 969 calls (340,424 sentences) in 12.8 min.

| year | events | tone prepared | tone answers | sentences prepared | sentences answers |
|---|---|---|---|---|---|
| 2011 | 1,761 | 0.344 | 0.172 | 152 | 186 |
| 2012 | 1,823 | 0.315 | 0.170 | 154 | 190 |
| 2013 | 1,897 | 0.330 | 0.184 | 150 | 191 |
| 2014 | 1,892 | 0.359 | 0.199 | 149 | 194 |
| 2015 | 1,847 | 0.340 | 0.199 | 151 | 197 |
| 2016 | 1,883 | 0.339 | 0.199 | 149 | 198 |
| 2017 | 1,913 | 0.374 | 0.215 | 144 | 197 |
| 2018 | 1,919 | 0.400 | 0.229 | 149 | 197 |
| 2019 | 1,925 | 0.375 | 0.222 | 144 | 198 |
| 2020 | 1,899 | 0.313 | 0.190 | 157 | 209 |
| 2021 | 1,925 | 0.421 | 0.240 | 148 | 209 |
| 2022 | 1,915 | 0.392 | 0.214 | 145 | 208 |
| 2023 | 1,942 | 0.387 | 0.224 | 140 | 200 |
| 2024 | 1,926 | 0.414 | 0.245 | 138 | 202 |
| 2025 | 1,928 | 0.438 | 0.252 | 137 | 206 |
| 2026 | 1,404 | 0.483 | 0.279 | 136 | 209 |

Spearman with dictionary tone (same call): finbert_tone_prepared vs TONE_P: 0.74; finbert_tone_answers vs TONE_Q: 0.73.
