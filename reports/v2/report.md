# Classifier v2 on the test pools

v2 fails the bar: real-test share error (10 labels); synthetic-test platform gap (10 labels, 6 pairs); intent kappa, real-test; intent kappa, synthetic-test.

Model file `v2-potion-base-8M.bin`: base minishlab/potion-base-8M, 8,471,168 bytes, sha256 93b77d9cf3f1daf36190b808db874009d1b2f4ab96586ba3f678761cef8d7185. Reference labels: each item's first label. Intervals: the 5th to 95th percentile of 2,000 bootstrap resamples (seed 0); real-test resamples its 1,779 users and synthetic-test its 1,000 cells, each with all its evaluated items. Shares and share errors are in percentage points.

## The bar

| Rule | Needs | Found | Holds |
|---|---|---|---|
| real-test share error (10 labels) | each 90% interval within ±3 points | 1 of 10 outside; worst end -3.6 points (topic group practical_guidance) | no |
| synthetic-test platform gap (10 labels, 6 pairs) | each 90% interval within ±5 points | 17 of 60 outside; worst end +11.2 points (intent doing, chatgpt - ai_mode) | no |
| intent kappa, real-test | at least 0.60 | 0.554 | no |
| intent kappa, synthetic-test | at least 0.60 | 0.529 | no |
| topic group kappa, real-test | at least 0.47 | 0.506 | yes |
| topic group kappa, synthetic-test | at least 0.47 | 0.511 | yes |
| model file size | at most 10,000,000 bytes | 8,471,168 bytes | yes |

A model with no bias, at the measured disagreement rates, was simulated in 200 runs of 500 resamples each, to show whether the test sets are large enough for such a model to pass; the verdict above is the model's alone. A cell's platform versions draw the simulated errors either independently or together, which bound what a real model's errors do:

| A cell's versions draw their errors | Real-test share errors | Platform gaps | Both | Both in at least 80% | Mean gap interval width |
|---|---|---|---|---|---|
| independently (lower bound) | 82.0% | 0.5% | 0.5% | no | 4.4 points |
| together (upper bound) | 82.0% | 91.5% | 74.5% | no | 2.5 points |

The model's own 60 platform-gap intervals are 4.3 points wide on average.

## Items

| Pool | Items | Labelled and evaluated | Set aside | Unlabelled |
|---|---|---|---|---|
| real-test | 4,000 | 2,500 | 1 | 1,499 |
| synthetic-test | 3,998 | 3,992 | 6 | 0 |

- real-test: label-test stops at 2,500 first labels (train/config/phases.json), so its 1,499 unlabelled items were never sent, by design.

## Intent

| Scope | Items | Accuracy | Kappa | Labeller test-retest kappa (pairs) |
|---|---|---|---|---|
| real-test | 2,500 | 76.0% | 0.554 | 0.736 (119) |
| synthetic-test | 3,992 | 74.8% | 0.529 | 0.807 (200) |
| synthetic-test chatgpt | 998 | 73.5% | 0.522 | 0.779 (52) |
| synthetic-test gemini | 999 | 75.5% | 0.552 | 0.841 (50) |
| synthetic-test claude | 999 | 75.3% | 0.556 | 0.858 (51) |
| synthetic-test ai_mode | 996 | 75.1% | 0.434 | 0.682 (47) |

The platform columns below are synthetic-test's platforms.

Reference share / model share:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| asking | 41.3 / 41.3 | 58.2 / 57.7 | 54.5 / 51.8 | 56.3 / 54.3 | 53.1 / 52.2 | 69.2 / 72.8 |
| doing | 53.9 / 53.3 | 38.1 / 33.1 | 40.8 / 39.2 | 39.8 / 36.1 | 42.8 / 37.9 | 28.7 / 19.1 |
| expressing | 4.8 / 5.4 | 3.7 / 9.2 | 4.7 / 9.0 | 3.9 / 9.6 | 4.1 / 9.9 | 2.1 / 8.1 |

Share error with its 90% interval:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| asking | +0.0 [-1.7, +1.6] | -0.5 [-2.0, +1.0] | -2.7 [-5.2, -0.2] | -2.0 [-4.2, +0.3] | -0.9 [-3.1, +1.5] | +3.6 [+1.2, +6.0] |
| doing | -0.6 [-2.1, +1.1] | -5.0 [-6.5, -3.5] | -1.6 [-4.0, +0.9] | -3.7 [-6.1, -1.5] | -4.9 [-7.4, -2.7] | -9.6 [-12.1, -7.3] |
| expressing | +0.6 [-0.2, +1.3] | +5.5 [+4.6, +6.3] | +4.3 [+3.0, +5.6] | +5.7 [+4.3, +7.1] | +5.8 [+4.4, +7.3] | +6.0 [+4.6, +7.5] |

Precision / recall:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| asking | 0.73 / 0.74 | 0.82 / 0.81 | 0.80 / 0.76 | 0.83 / 0.80 | 0.81 / 0.79 | 0.83 / 0.88 |
| doing | 0.81 / 0.80 | 0.75 / 0.65 | 0.73 / 0.70 | 0.77 / 0.70 | 0.79 / 0.70 | 0.69 / 0.46 |
| expressing | 0.46 / 0.52 | 0.29 / 0.71 | 0.36 / 0.68 | 0.29 / 0.72 | 0.31 / 0.76 | 0.17 / 0.67 |

Platform gaps on synthetic-test (share error on the first platform minus on the second) with their 90% intervals; * marks an interval outside ±5 points, judged before rounding:

| Label | chatgpt - gemini | chatgpt - claude | chatgpt - ai_mode | gemini - claude | gemini - ai_mode | claude - ai_mode |
|---|---|---|---|---|---|---|
| asking | -0.7 [-3.6, +2.3] | -1.8 [-4.7, +1.1] | -6.3 [-9.6, -3.1] * | -1.1 [-4.2, +1.7] | -5.6 [-8.8, -2.6] * | -4.5 [-7.4, -1.5] * |
| doing | +2.1 [-1.0, +5.1] * | +3.3 [+0.4, +6.4] * | +8.0 [+4.9, +11.2] * | +1.2 [-1.7, +4.3] | +5.9 [+2.9, +9.0] * | +4.7 [+1.9, +7.6] * |
| expressing | -1.4 [-3.1, +0.3] | -1.5 [-3.3, +0.3] | -1.7 [-3.5, +0.1] | -0.1 [-1.8, +1.6] | -0.3 [-2.1, +1.5] | -0.2 [-2.1, +1.6] |

Confusion matrix, real-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | asking | doing | expressing |
|---|---|---|---|
| asking | 759 | 231 | 42 |
| doing | 240 | 1078 | 30 |
| expressing | 34 | 24 | 62 |

Confusion matrix, synthetic-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | asking | doing | expressing |
|---|---|---|---|
| asking | 1889 | 315 | 121 |
| doing | 385 | 994 | 140 |
| expressing | 31 | 12 | 105 |

## Topic group

| Scope | Items | Accuracy | Kappa | Labeller test-retest kappa (pairs) |
|---|---|---|---|---|
| real-test | 2,500 | 60.9% | 0.506 | 0.822 (119) |
| synthetic-test | 3,992 | 62.6% | 0.511 | 0.812 (200) |
| synthetic-test chatgpt | 998 | 63.4% | 0.519 | 0.757 (52) |
| synthetic-test gemini | 999 | 62.3% | 0.508 | 0.834 (50) |
| synthetic-test claude | 999 | 63.0% | 0.514 | 0.774 (51) |
| synthetic-test ai_mode | 996 | 61.7% | 0.494 | 0.884 (47) |

The platform columns below are synthetic-test's platforms.

Reference share / model share:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| writing | 33.9 / 34.1 | 27.8 / 24.5 | 29.6 / 26.9 | 28.3 / 25.6 | 29.8 / 25.9 | 23.3 / 19.6 |
| practical_guidance | 19.1 / 17.1 | 31.5 / 37.6 | 31.4 / 39.1 | 30.9 / 38.2 | 31.6 / 38.8 | 32.2 / 34.0 |
| technical_help | 17.2 / 18.0 | 3.9 / 4.3 | 3.7 / 4.3 | 3.8 / 4.6 | 4.0 / 3.9 | 4.1 / 4.5 |
| multimedia | 2.4 / 2.1 | 5.2 / 4.0 | 5.8 / 4.3 | 5.5 / 3.5 | 5.4 / 4.2 | 4.1 / 4.0 |
| seeking_information | 14.0 / 14.0 | 22.2 / 16.6 | 19.4 / 11.4 | 21.4 / 13.6 | 19.4 / 12.6 | 28.5 / 28.9 |
| self_expression | 6.3 / 7.8 | 7.2 / 10.2 | 8.4 / 12.5 | 7.7 / 12.2 | 8.1 / 12.0 | 4.5 / 4.1 |
| other_unknown | 7.1 / 6.9 | 2.2 / 2.8 | 1.7 / 1.5 | 2.3 / 2.2 | 1.6 / 2.5 | 3.2 / 4.8 |

Share error with its 90% interval:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| writing | +0.2 [-1.2, +1.7] | -3.3 [-4.6, -2.0] | -2.7 [-4.6, -0.7] | -2.7 [-4.7, -0.8] | -3.9 [-5.8, -1.9] | -3.7 [-5.6, -1.8] |
| practical_guidance | -2.0 [-3.6, -0.4] | +6.0 [+4.4, +7.7] | +7.7 [+5.2, +10.2] | +7.3 [+4.9, +10.0] | +7.2 [+4.6, +9.8] | +1.8 [-0.7, +4.4] |
| technical_help | +0.7 [-0.3, +1.7] | +0.4 [-0.1, +1.0] | +0.6 [-0.3, +1.6] | +0.8 [+0.0, +1.7] | -0.1 [-1.0, +0.7] | +0.4 [-0.4, +1.2] |
| multimedia | -0.2 [-0.8, +0.2] | -1.2 [-1.9, -0.6] | -1.5 [-2.4, -0.6] | -2.0 [-3.1, -1.0] | -1.2 [-2.1, -0.3] | -0.1 [-1.1, +0.9] |
| seeking_information | +0.0 [-1.2, +1.3] | -5.6 [-6.9, -4.2] | -8.0 [-10.1, -6.1] | -7.8 [-9.8, -5.9] | -6.8 [-8.7, -5.0] | +0.4 [-2.0, +2.8] |
| self_expression | +1.5 [+0.7, +2.3] | +3.0 [+2.0, +4.0] | +4.1 [+2.5, +5.8] | +4.5 [+2.8, +6.1] | +3.9 [+2.3, +5.4] | -0.4 [-1.7, +0.8] |
| other_unknown | -0.2 [-1.2, +0.8] | +0.6 [-0.0, +1.2] | -0.2 [-1.1, +0.7] | -0.1 [-1.1, +0.9] | +0.9 [+0.0, +1.8] | +1.6 [+0.3, +2.9] |

Precision / recall:

| Label | real-test | synthetic-test | chatgpt | gemini | claude | ai_mode |
|---|---|---|---|---|---|---|
| writing | 0.73 / 0.73 | 0.77 / 0.68 | 0.78 / 0.71 | 0.77 / 0.69 | 0.80 / 0.69 | 0.75 / 0.63 |
| practical_guidance | 0.46 / 0.42 | 0.59 / 0.70 | 0.58 / 0.73 | 0.59 / 0.72 | 0.57 / 0.70 | 0.61 / 0.64 |
| technical_help | 0.74 / 0.77 | 0.63 / 0.70 | 0.53 / 0.62 | 0.63 / 0.76 | 0.67 / 0.65 | 0.69 / 0.76 |
| multimedia | 0.57 / 0.51 | 0.71 / 0.55 | 0.81 / 0.60 | 0.71 / 0.45 | 0.76 / 0.59 | 0.55 / 0.54 |
| seeking_information | 0.50 / 0.50 | 0.68 / 0.51 | 0.71 / 0.42 | 0.72 / 0.46 | 0.68 / 0.44 | 0.64 / 0.65 |
| self_expression | 0.52 / 0.64 | 0.42 / 0.60 | 0.43 / 0.64 | 0.39 / 0.62 | 0.44 / 0.65 | 0.41 / 0.38 |
| other_unknown | 0.37 / 0.36 | 0.17 / 0.22 | 0.20 / 0.18 | 0.09 / 0.09 | 0.20 / 0.31 | 0.19 / 0.28 |

Platform gaps on synthetic-test (share error on the first platform minus on the second) with their 90% intervals; * marks an interval outside ±5 points, judged before rounding:

| Label | chatgpt - gemini | chatgpt - claude | chatgpt - ai_mode | gemini - claude | gemini - ai_mode | claude - ai_mode |
|---|---|---|---|---|---|---|
| writing | -0.0 [-2.1, +2.3] | +1.2 [-1.2, +3.7] | +1.0 [-1.4, +3.4] | +1.2 [-1.1, +3.6] | +1.0 [-1.4, +3.3] | -0.2 [-2.5, +2.2] |
| practical_guidance | +0.4 [-2.6, +3.4] | +0.5 [-2.6, +3.6] | +5.9 [+2.6, +9.0] * | +0.1 [-2.8, +3.2] | +5.5 [+2.3, +8.8] * | +5.4 [+2.0, +8.7] * |
| technical_help | -0.2 [-1.4, +1.1] | +0.7 [-0.4, +1.8] | +0.2 [-0.9, +1.4] | +0.9 [-0.2, +2.1] | +0.4 [-0.6, +1.6] | -0.5 [-1.5, +0.4] |
| multimedia | +0.5 [-0.6, +1.6] | -0.3 [-1.5, +0.8] | -1.4 [-2.6, -0.2] | -0.8 [-2.1, +0.5] | -1.9 [-3.2, -0.6] | -1.1 [-2.4, +0.3] |
| seeking_information | -0.2 [-2.6, +2.2] | -1.2 [-3.6, +1.1] | -8.4 [-11.2, -5.7] * | -1.0 [-3.2, +1.2] | -8.2 [-10.9, -5.5] * | -7.2 [-9.8, -4.5] * |
| self_expression | -0.4 [-2.3, +1.4] | +0.2 [-1.8, +2.3] | +4.5 [+2.6, +6.5] * | +0.6 [-1.3, +2.5] | +4.9 [+3.0, +6.9] * | +4.3 [+2.4, +6.1] * |
| other_unknown | -0.1 [-1.3, +1.1] | -1.1 [-2.2, +0.0] | -1.8 [-3.4, -0.2] | -1.0 [-2.4, +0.4] | -1.7 [-3.2, -0.2] | -0.7 [-2.2, +0.8] |

Confusion matrix, real-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| writing | 623 | 83 | 23 | 3 | 53 | 41 | 22 |
| practical_guidance | 89 | 198 | 55 | 13 | 67 | 20 | 35 |
| technical_help | 27 | 35 | 332 | 2 | 21 | 1 | 13 |
| multimedia | 10 | 10 | 0 | 30 | 4 | 0 | 5 |
| seeking_information | 54 | 61 | 20 | 1 | 175 | 13 | 26 |
| self_expression | 19 | 11 | 3 | 2 | 14 | 101 | 7 |
| other_unknown | 31 | 30 | 16 | 2 | 16 | 19 | 64 |

Confusion matrix, synthetic-test (rows: reference label; columns: model label; per platform in confusion.json):

| Reference | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| writing | 757 | 167 | 15 | 13 | 38 | 93 | 25 |
| practical_guidance | 109 | 879 | 17 | 17 | 128 | 90 | 19 |
| technical_help | 5 | 22 | 109 | 1 | 11 | 4 | 4 |
| multimedia | 24 | 39 | 2 | 114 | 9 | 9 | 11 |
| seeking_information | 46 | 294 | 24 | 15 | 449 | 31 | 27 |
| self_expression | 28 | 68 | 1 | 0 | 13 | 172 | 5 |
| other_unknown | 9 | 30 | 5 | 0 | 16 | 9 | 19 |

## Topic group by intent

Reference share / model share of each intent and topic group together. Reported, not gated; per platform and with intervals in metrics.json.

real-test:

| Intent | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| asking | 1.5 / 3.1 | 13.0 / 10.0 | 8.0 / 8.9 | 0.4 / 0.6 | 13.4 / 12.3 | 0.9 / 2.1 | 4.1 / 4.2 |
| doing | 32.2 / 30.5 | 6.1 / 6.8 | 9.2 / 8.9 | 2.0 / 1.4 | 0.5 / 1.5 | 1.9 / 2.0 | 2.0 / 2.2 |
| expressing | 0.2 / 0.5 | 0.0 / 0.3 | 0.0 / 0.1 | 0.0 / 0.1 | 0.1 / 0.2 | 3.5 / 3.7 | 1.0 / 0.5 |

synthetic-test:

| Intent | writing | practical_guidance | technical_help | multimedia | seeking_information | self_expression | other_unknown |
|---|---|---|---|---|---|---|---|
| asking | 2.1 / 3.1 | 25.5 / 28.6 | 2.8 / 3.6 | 1.7 / 1.5 | 21.1 / 15.8 | 3.3 / 3.1 | 1.7 / 2.2 |
| doing | 25.6 / 19.5 | 5.9 / 7.9 | 1.2 / 0.8 | 3.5 / 2.1 | 1.0 / 0.5 | 0.6 / 2.0 | 0.3 / 0.4 |
| expressing | 0.0 / 2.0 | 0.1 / 1.0 | 0.0 / 0.0 | 0.0 / 0.4 | 0.1 / 0.4 | 3.3 / 5.1 | 0.2 / 0.2 |
