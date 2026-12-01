# Classifier v1 on the test pools

v1 fails the bar: real-test share error (10 labels); synthetic-test platform gap (10 labels, 6 pairs); intent kappa, real-test; intent kappa, synthetic-test.

Model file `v1-potion-base-8M.bin`: base minishlab/potion-base-8M, 8,471,168 bytes, sha256 8e41bf5da1098dbd6680ed5eabf4feed79857a9a6e394e711772536043726c66. Reference labels: each item's first label. Intervals: the 5th to 95th percentile of 2,000 bootstrap resamples (seed 0); real-test resamples its 1,779 users and synthetic-test its 1,000 cells, each with all its evaluated items. Shares and share errors are in percentage points.

## The bar

| Rule | Needs | Found | Holds |
|---|---|---|---|
| real-test share error (10 labels) | each 90% interval within ±3 points | 6 of 10 outside; worst end +10.1 points (topic group writing) | no |
| synthetic-test platform gap (10 labels, 6 pairs) | each 90% interval within ±5 points | 10 of 60 outside; worst end +10.9 points (topic group practical_guidance, chatgpt - ai_mode) | no |
| intent kappa, real-test | at least 0.60 | 0.535 | no |
| intent kappa, synthetic-test | at least 0.60 | 0.567 | no |
| topic group kappa, real-test | at least 0.47 | 0.481 | yes |
| topic group kappa, synthetic-test | at least 0.47 | 0.518 | yes |
| model file size | at most 10,000,000 bytes | 8,471,168 bytes | yes |

A model with no bias, at the measured disagreement rates, was simulated in 200 runs of 500 resamples each, to show whether the test sets are large enough for such a model to pass; the verdict above is the model's alone. A cell's platform versions draw the simulated errors either independently or together, which bound what a real model's errors do:

| A cell's versions draw their errors | Real-test share errors | Platform gaps | Both | Both in at least 80% | Mean gap interval width |
|---|---|---|---|---|---|
| independently (lower bound) | 81.5% | 2.5% | 1.5% | no | 4.2 points |
| together (upper bound) | 81.5% | 98.5% | 80.5% | yes | 2.4 points |

The model's own 60 platform-gap intervals are 4.0 points wide on average.

## Items

| Pool | Items | Labelled and evaluated | Set aside | Unlabelled |
|---|---|---|---|---|
| real-test | 4,000 | 2,500 | 1 | 1,499 |
| synthetic-test | 3,998 | 3,992 | 6 | 0 |

- real-test: label-test stops at 2,500 first labels (train/config/phases.json), so its 1,499 unlabelled items were never sent, by design.

## Intent

| Scope | Items | Accuracy | Kappa | Labeller test-retest kappa (pairs) |
|---|---|---|---|---|
| real-test | 2,500 | 75.5% | 0.535 | 0.736 (119) |
| synthetic-test | 3,992 | 78.6% | 0.567 | 0.807 (200) |
| synthetic-test chatgpt | 998 | 77.7% | 0.564 | 0.779 (52) |
| synthetic-test gemini | 999 | 78.7% | 0.578 | 0.841 (50) |
| synthetic-test claude | 999 | 78.4% | 0.582 | 0.858 (51) |
| synthetic-test ai_mode | 996 | 79.7% | 0.502 | 0.682 (47) |

The platform columns below are synthetic-test's platforms.

Reference share / model share:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| asking | 41.3 / 45.6 | 58.2 / 63.7 | 54.5 / 59.5 | 56.3 / 61.2 | 53.1 / 58.3 | 69.2 / 75.9 |
| doing | 53.9 / 52.5 | 38.1 / 35.4 | 40.8 / 39.8 | 39.8 / 37.7 | 42.8 / 40.4 | 28.7 / 23.5 |
| expressing | 4.8 / 1.9 | 3.7 / 0.9 | 4.7 / 0.7 | 3.9 / 1.1 | 4.1 / 1.3 | 2.1 / 0.6 |

Share error with its 90% interval:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| asking | +4.4 [+2.6, +6.0] | +5.5 [+4.1, +6.9] | +5.0 [+2.6, +7.3] | +4.9 [+2.8, +7.2] | +5.2 [+3.0, +7.5] | +6.7 [+4.4, +9.0] |
| doing | -1.4 [-3.1, +0.2] | -2.7 [-4.1, -1.3] | -1.0 [-3.3, +1.4] | -2.1 [-4.3, +0.0] | -2.4 [-4.6, -0.2] | -5.2 [-7.4, -3.0] |
| expressing | -2.9 [-3.6, -2.3] | -2.8 [-3.5, -2.1] | -4.0 [-5.0, -3.0] | -2.8 [-3.7, -1.9] | -2.8 [-3.8, -1.8] | -1.5 [-2.2, -0.8] |

Precision / recall:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| asking | 0.70 / 0.77 | 0.80 / 0.87 | 0.78 / 0.85 | 0.79 / 0.86 | 0.78 / 0.85 | 0.82 / 0.90 |
| doing | 0.80 / 0.78 | 0.77 / 0.72 | 0.77 / 0.75 | 0.78 / 0.74 | 0.79 / 0.75 | 0.72 / 0.59 |
| expressing | 0.87 / 0.34 | 0.70 / 0.18 | 0.86 / 0.13 | 0.64 / 0.18 | 0.69 / 0.22 | 0.67 / 0.19 |

Platform gaps on synthetic-test (share error on the first platform minus on the second) with their 90% intervals; * marks an interval outside ±5 points, judged before rounding:

| Label | chatgpt - gemini | chatgpt - claude | chatgpt - ai_mode | gemini - claude | gemini - ai_mode | claude - ai_mode |
|---|---|---|---|---|---|---|
| asking | +0.1 [-2.7, +3.0] | -0.2 [-3.2, +2.7] | -1.7 [-4.9, +1.5] | -0.3 [-3.2, +2.5] | -1.8 [-4.9, +1.1] | -1.5 [-4.5, +1.4] |
| doing | +1.1 [-1.9, +3.9] | +1.4 [-1.4, +4.1] | +4.2 [+1.1, +7.3] * | +0.3 [-2.5, +3.1] | +3.1 [+0.3, +6.0] * | +2.8 [+0.0, +5.7] * |
| expressing | -1.2 [-2.0, -0.5] | -1.2 [-2.1, -0.3] | -2.5 [-3.5, -1.5] | +0.0 [-0.8, +0.9] | -1.3 [-2.2, -0.4] | -1.3 [-2.3, -0.4] |

Confusion matrix, real-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | asking | doing | expressing |
|---|---|---|---|
| asking | 793 | 235 | 4 |
| doing | 293 | 1053 | 2 |
| expressing | 55 | 24 | 41 |

Confusion matrix, synthetic-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | asking | doing | expressing |
|---|---|---|---|
| asking | 2024 | 294 | 7 |
| doing | 427 | 1088 | 4 |
| expressing | 92 | 30 | 26 |

## Topic group

| Scope | Items | Accuracy | Kappa | Labeller test-retest kappa (pairs) |
|---|---|---|---|---|
| real-test | 2,500 | 60.1% | 0.481 | 0.822 (119) |
| synthetic-test | 3,992 | 63.7% | 0.518 | 0.812 (200) |
| synthetic-test chatgpt | 998 | 64.9% | 0.532 | 0.757 (52) |
| synthetic-test gemini | 999 | 62.1% | 0.496 | 0.834 (50) |
| synthetic-test claude | 999 | 64.5% | 0.525 | 0.774 (51) |
| synthetic-test ai_mode | 996 | 63.5% | 0.511 | 0.884 (47) |

The platform columns below are synthetic-test's platforms.

Reference share / model share:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| writing | 33.9 / 42.3 | 27.8 / 30.6 | 29.6 / 31.7 | 28.3 / 31.7 | 29.8 / 32.8 | 23.3 / 26.0 |
| practical_guidance | 19.1 / 17.0 | 31.5 / 36.3 | 31.4 / 39.0 | 30.9 / 37.5 | 31.6 / 36.6 | 32.2 / 32.1 |
| technical_help | 17.2 / 18.4 | 3.9 / 4.4 | 3.7 / 4.0 | 3.8 / 4.8 | 4.0 / 3.8 | 4.1 / 5.0 |
| multimedia | 2.4 / 1.6 | 5.2 / 3.0 | 5.8 / 3.2 | 5.5 / 2.4 | 5.4 / 3.4 | 4.1 / 3.1 |
| seeking_information | 14.0 / 13.1 | 22.2 / 17.6 | 19.4 / 12.5 | 21.4 / 14.7 | 19.4 / 14.3 | 28.5 / 28.9 |
| self_expression | 6.3 / 5.0 | 7.2 / 7.3 | 8.4 / 9.0 | 7.7 / 8.3 | 8.1 / 8.3 | 4.5 / 3.5 |
| other_unknown | 7.1 / 2.5 | 2.2 / 0.8 | 1.7 / 0.6 | 2.3 / 0.5 | 1.6 / 0.7 | 3.2 / 1.3 |

Share error with its 90% interval:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| writing | +8.4 [+6.8, +10.1] | +2.8 [+1.5, +4.0] | +2.1 [+0.1, +4.2] | +3.4 [+1.4, +5.4] | +3.0 [+1.1, +4.9] | +2.7 [+0.8, +4.7] |
| practical_guidance | -2.0 [-3.7, -0.5] | +4.8 [+3.1, +6.5] | +7.6 [+5.0, +10.2] | +6.6 [+4.1, +9.2] | +5.0 [+2.4, +7.6] | -0.1 [-2.5, +2.5] |
| technical_help | +1.2 [+0.2, +2.3] | +0.5 [-0.0, +1.0] | +0.3 [-0.5, +1.1] | +1.0 [+0.1, +1.9] | -0.2 [-1.1, +0.6] | +0.9 [+0.1, +1.7] |
| multimedia | -0.8 [-1.3, -0.3] | -2.2 [-2.9, -1.6] | -2.6 [-3.6, -1.7] | -3.1 [-4.2, -2.0] | -2.0 [-2.9, -1.1] | -1.0 [-1.9, -0.1] |
| seeking_information | -0.9 [-2.2, +0.3] | -4.6 [-6.0, -3.2] | -6.9 [-8.9, -5.0] | -6.7 [-8.9, -4.6] | -5.1 [-7.0, -3.2] | +0.4 [-1.9, +2.8] |
| self_expression | -1.2 [-2.0, -0.5] | +0.1 [-0.8, +1.0] | +0.6 [-0.9, +2.1] | +0.6 [-0.9, +2.1] | +0.2 [-1.2, +1.6] | -1.0 [-2.1, +0.2] |
| other_unknown | -4.6 [-5.6, -3.7] | -1.4 [-1.9, -1.0] | -1.1 [-1.9, -0.4] | -1.8 [-2.7, -0.9] | -0.9 [-1.7, -0.2] | -1.9 [-2.8, -1.0] |

Precision / recall:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| writing | 0.65 / 0.81 | 0.71 / 0.78 | 0.72 / 0.78 | 0.70 / 0.78 | 0.73 / 0.81 | 0.66 / 0.74 |
| practical_guidance | 0.43 / 0.38 | 0.59 / 0.68 | 0.59 / 0.73 | 0.57 / 0.70 | 0.57 / 0.66 | 0.62 / 0.62 |
| technical_help | 0.72 / 0.77 | 0.64 / 0.72 | 0.62 / 0.68 | 0.58 / 0.74 | 0.66 / 0.62 | 0.68 / 0.83 |
| multimedia | 0.57 / 0.39 | 0.79 / 0.46 | 0.91 / 0.50 | 0.79 / 0.35 | 0.82 / 0.52 | 0.65 / 0.49 |
| seeking_information | 0.53 / 0.49 | 0.66 / 0.52 | 0.70 / 0.45 | 0.65 / 0.45 | 0.66 / 0.48 | 0.64 / 0.65 |
| self_expression | 0.62 / 0.50 | 0.52 / 0.52 | 0.53 / 0.57 | 0.49 / 0.53 | 0.54 / 0.56 | 0.46 / 0.36 |
| other_unknown | 0.48 / 0.17 | 0.29 / 0.10 | 0.17 / 0.06 | 0.00 / 0.00 | 0.29 / 0.12 | 0.46 / 0.19 |

Platform gaps on synthetic-test (share error on the first platform minus on the second) with their 90% intervals; * marks an interval outside ±5 points, judged before rounding:

| Label | chatgpt - gemini | chatgpt - claude | chatgpt - ai_mode | gemini - claude | gemini - ai_mode | claude - ai_mode |
|---|---|---|---|---|---|---|
| writing | -1.3 [-3.7, +1.1] | -0.9 [-3.4, +1.7] | -0.6 [-3.1, +1.8] | +0.4 [-2.0, +2.8] | +0.7 [-1.8, +3.2] | +0.3 [-2.2, +2.7] |
| practical_guidance | +1.0 [-2.1, +3.9] | +2.6 [-0.6, +5.8] * | +7.7 [+4.6, +10.9] * | +1.6 [-1.4, +4.7] | +6.7 [+3.6, +9.9] * | +5.1 [+2.0, +8.5] * |
| technical_help | -0.7 [-1.9, +0.5] | +0.5 [-0.6, +1.6] | -0.6 [-1.6, +0.4] | +1.2 [+0.1, +2.3] | +0.1 [-1.0, +1.2] | -1.1 [-2.2, -0.1] |
| multimedia | +0.5 [-0.6, +1.6] | -0.6 [-1.7, +0.5] | -1.6 [-2.8, -0.4] | -1.1 [-2.3, +0.1] | -2.1 [-3.4, -0.9] | -1.0 [-2.2, +0.2] |
| seeking_information | -0.2 [-2.6, +2.2] | -1.8 [-4.1, +0.4] | -7.3 [-9.9, -4.6] * | -1.6 [-3.9, +0.7] | -7.1 [-9.9, -4.3] * | -5.5 [-8.3, -2.8] * |
| self_expression | +0.0 [-1.8, +1.7] | +0.4 [-1.3, +2.1] | +1.6 [+0.0, +3.2] | +0.4 [-1.4, +2.2] | +1.6 [+0.1, +3.2] | +1.2 [-0.4, +2.8] |
| other_unknown | +0.7 [-0.3, +1.7] | -0.2 [-1.1, +0.7] | +0.8 [-0.5, +2.0] | -0.9 [-1.9, +0.1] | +0.1 [-1.2, +1.3] | +1.0 [-0.1, +2.1] |

Confusion matrix, real-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| writing | 685 | 78 | 23 | 2 | 36 | 19 | 5 |
| practical_guidance | 143 | 183 | 57 | 10 | 67 | 9 | 8 |
| technical_help | 38 | 35 | 331 | 3 | 16 | 1 | 7 |
| multimedia | 23 | 7 | 0 | 23 | 4 | 1 | 1 |
| seeking_information | 81 | 60 | 23 | 0 | 172 | 6 | 8 |
| self_expression | 36 | 21 | 5 | 0 | 14 | 78 | 3 |
| other_unknown | 52 | 42 | 22 | 2 | 18 | 12 | 30 |

Confusion matrix, synthetic-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| writing | 862 | 138 | 13 | 5 | 34 | 53 | 3 |
| practical_guidance | 170 | 852 | 20 | 12 | 150 | 48 | 7 |
| technical_help | 8 | 19 | 112 | 1 | 14 | 2 | 0 |
| multimedia | 38 | 49 | 1 | 96 | 17 | 5 | 2 |
| seeking_information | 84 | 275 | 24 | 7 | 463 | 25 | 8 |
| self_expression | 40 | 84 | 1 | 0 | 10 | 150 | 2 |
| other_unknown | 18 | 33 | 5 | 0 | 15 | 8 | 9 |

## Topic group by intent

Reference share / model share of each intent and topic group together. Reported, not gated; per platform and with intervals in metrics.json.

real-test:

| Intent | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| asking | 1.5 / 5.4 | 13.0 / 12.5 | 8.0 / 10.4 | 0.4 / 0.6 | 13.4 / 12.2 | 0.9 / 2.5 | 4.1 / 2.0 |
| doing | 32.2 / 36.9 | 6.1 / 4.5 | 9.2 / 8.1 | 2.0 / 0.9 | 0.5 / 0.9 | 1.9 / 0.8 | 2.0 / 0.4 |
| expressing | 0.2 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.1 / 0.0 | 3.5 / 1.8 | 1.0 / 0.0 |

synthetic-test:

| Intent | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| asking | 2.1 / 5.8 | 25.5 / 30.2 | 2.8 / 3.7 | 1.7 / 1.3 | 21.1 / 17.1 | 3.3 / 4.9 | 1.7 / 0.7 |
| doing | 25.6 / 24.6 | 5.9 / 6.0 | 1.2 / 0.8 | 3.5 / 1.7 | 1.0 / 0.5 | 0.6 / 1.6 | 0.3 / 0.1 |
| expressing | 0.0 / 0.1 | 0.1 / 0.1 | 0.0 / 0.0 | 0.0 / 0.0 | 0.1 / 0.0 | 3.3 / 0.8 | 0.2 / 0.0 |
