# Classifier v3 on the test pools

v3 fails the bar: rule 1, main-label kappa with Opus on the test check set (954 messages).

Candidate B: `data/models/v3-candidate-B.bin`, base google/bert_uncased_L-4_H-256_A-4 at 43ca9bbcdffc, 11,734,125 bytes, sha256 d0eaa49c521a9d5ca8e93a2a918ac3f65c99cf9c28511161a951bc5e860aa3c9. The reference is each message's voted label (DeepSeek and Haiku, Sonnet where they split), the main label and the Commercial flag each its own; a message without one is left out of that head's numbers. Rule 1's yardstick is Opus's labels on the test check set (check2-opus). Intervals: the 5th to 95th percentile of 2,000 bootstrap resamples (seed 0), each test pool's units resampled within it with all their messages: WildChat users, search queries and synthetic cells. Shares and share errors are in percentage points. No message text is in this report.

## The bar

| Rule | Needs | Found | Holds |
|---|---|---|---|
| rule 1, main-label kappa with Opus on the test check set (954 messages) | at least the voted labels' 0.931 less 0.05 (0.881) | 0.861 | no |
| rule 2, v3-wildchat-test share errors (5 main labels) | each 90% interval within ±3 points | worst end +1.8 points (make_change) | yes |

A model with no bias, simulated on 4,935 messages at the model's disagreement on WildChat (d = 0.167), passes rule 2 in 100.0% of 200 runs of 500 resamples; its intervals are 1.1 points wide on average, the model's 1.1 points. This says whether the WildChat test pool is large enough for such a model to pass; the verdict is the model's alone.

## Messages

A message is scored on a head when it has a voted label there. Undecided: DeepSeek and Haiku differ, or one of them gave no vote, and Sonnet gave none. Units: what a resample draws, among the scored messages.

| Pool | Messages | Units | Main label scored | Main label undecided | Flag scored | Flag undecided | No vote | Opus labels | Opus and a voted main label |
|---|---|---|---|---|---|---|---|---|---|
| v3-wildchat-test | 5,000 | 3,604 | 4,935 | 65 | 4,977 | 23 | 0 | 288 | 284 |
| v3-search-test | 2,031 | 2,026 | 2,007 | 24 | 2,019 | 12 | 0 | 95 | 94 |
| v3-synthetic-test | 3,775 | 944 | 3,741 | 34 | 3,756 | 19 | 0 | 577 | 576 |

Opus was asked about 1,000 test messages (check2-opus) and labelled 960; 954 of them have a voted main label, rule 1's messages.

## Main label

| Scope | Messages | Accuracy | Kappa with the voted labels | Check-set messages | Model's kappa with Opus | Voted labels' kappa with Opus |
|---|---|---|---|---|---|---|
| overall | 10,683 | 85.9% | 0.813 | 954 | 0.861 | 0.931 |
| wildchat | 4,935 | 83.3% | 0.704 | 284 | 0.700 | 0.855 |
| nq | 619 | 97.7% | 0.291 | 32 | -0.024 | 0.000 |
| msmarco | 578 | 88.2% | 0.655 | 31 | 0.670 | 0.773 |
| orcas | 810 | 72.6% | 0.454 | 31 | 0.313 | 0.418 |
| synthetic-chatgpt | 934 | 90.6% | 0.882 | 141 | 0.919 | 0.946 |
| synthetic-gemini | 939 | 90.8% | 0.885 | 143 | 0.912 | 0.982 |
| synthetic-claude | 933 | 90.5% | 0.880 | 145 | 0.931 | 0.983 |
| synthetic-ai_mode | 935 | 87.8% | 0.847 | 147 | 0.898 | 0.966 |

Voted share / model share:

| Label | overall | wildchat | nq | msmarco | orcas | synthetic-chatgpt | synthetic-gemini | synthetic-claude | synthetic-ai_mode |
|---|---|---|---|---|---|---|---|---|---|
| social_other | 8.8 / 8.4 | 4.8 / 4.3 | 0.0 / 0.0 | 0.3 / 0.0 | 0.9 / 1.7 | 18.1 / 18.1 | 19.3 / 18.7 | 18.5 / 18.4 | 18.4 / 16.8 |
| make_change | 35.2 / 35.7 | 60.1 / 61.1 | 0.2 / 0.3 | 0.7 / 0.3 | 1.0 / 2.2 | 21.4 / 21.8 | 21.1 / 21.1 | 21.0 / 20.8 | 19.8 / 19.9 |
| navigational | 12.1 / 12.1 | 0.5 / 0.6 | 0.0 / 0.2 | 0.7 / 0.7 | 65.7 / 69.0 | 19.3 / 17.8 | 19.7 / 18.5 | 19.5 / 18.9 | 19.7 / 20.0 |
| fact_lookup | 22.7 / 22.5 | 11.3 / 11.6 | 98.5 / 98.2 | 77.0 / 80.4 | 14.6 / 12.1 | 17.8 / 17.2 | 18.7 / 17.9 | 18.6 / 16.2 | 19.4 / 19.3 |
| explanation_advice | 21.2 / 21.2 | 23.3 / 22.4 | 1.3 / 1.3 | 21.3 / 18.5 | 17.9 / 14.9 | 23.4 / 25.1 | 21.2 / 23.7 | 22.3 / 25.7 | 22.8 / 24.1 |

Share error (the model's share minus the voted one) with its 90% interval:

| Label | overall | wildchat | nq | msmarco | orcas | synthetic-chatgpt | synthetic-gemini | synthetic-claude | synthetic-ai_mode |
|---|---|---|---|---|---|---|---|---|---|
| social_other | -0.4 [-0.6, -0.1] | -0.5 [-0.8, -0.1] | +0.0 [+0.0, +0.0] | -0.3 [-0.8, +0.0] | +0.9 [+0.0, +1.7] | +0.0 [-0.9, +1.0] | -0.5 [-1.4, +0.4] | -0.1 [-1.1, +0.9] | -1.6 [-2.7, -0.6] |
| make_change | +0.6 [+0.2, +1.0] | +1.0 [+0.2, +1.8] | +0.2 [+0.0, +0.5] | -0.3 [-1.0, +0.3] | +1.2 [+0.5, +2.0] | +0.4 [-0.1, +1.1] | +0.0 [-1.0, +1.0] | -0.2 [-1.0, +0.6] | +0.1 [-0.6, +0.9] |
| navigational | +0.0 [-0.3, +0.3] | +0.0 [-0.1, +0.2] | +0.2 [+0.0, +0.5] | +0.0 [-0.5, +0.5] | +3.3 [+0.8, +6.0] | -1.5 [-2.4, -0.6] | -1.2 [-1.8, -0.6] | -0.6 [-1.2, -0.1] | +0.3 [-0.7, +1.4] |
| fact_lookup | -0.2 [-0.7, +0.2] | +0.3 [-0.4, +1.0] | -0.3 [-1.3, +0.6] | +3.5 [+1.2, +5.8] | -2.5 [-4.5, -0.4] | -0.5 [-1.8, +0.7] | -0.9 [-2.0, +0.3] | -2.5 [-3.7, -1.3] | -0.1 [-1.5, +1.2] |
| explanation_advice | +0.0 [-0.5, +0.5] | -0.9 [-1.7, -0.1] | +0.0 [-0.9, +0.9] | -2.8 [-5.0, -0.6] | -3.0 [-5.3, -0.6] | +1.6 [+0.1, +3.0] | +2.6 [+1.2, +3.9] | +3.4 [+1.9, +4.9] | +1.3 [-0.3, +2.9] |

Precision / recall:

| Label | overall | wildchat | nq | msmarco | orcas | synthetic-chatgpt | synthetic-gemini | synthetic-claude | synthetic-ai_mode |
|---|---|---|---|---|---|---|---|---|---|
| social_other | 0.88 / 0.85 | 0.78 / 0.70 | n/a / n/a | n/a / 0.00 | 0.07 / 0.14 | 0.92 / 0.92 | 0.94 / 0.91 | 0.92 / 0.92 | 0.94 / 0.86 |
| make_change | 0.91 / 0.92 | 0.90 / 0.92 | 0.50 / 1.00 | 0.00 / 0.00 | 0.28 / 0.62 | 0.96 / 0.98 | 0.93 / 0.93 | 0.95 / 0.94 | 0.95 / 0.95 |
| navigational | 0.89 / 0.89 | 0.34 / 0.37 | 0.00 / n/a | 0.50 / 0.50 | 0.83 / 0.87 | 0.98 / 0.90 | 0.99 / 0.94 | 0.99 / 0.96 | 0.89 / 0.90 |
| fact_lookup | 0.85 / 0.84 | 0.66 / 0.68 | 0.99 / 0.99 | 0.91 / 0.95 | 0.58 / 0.48 | 0.86 / 0.84 | 0.90 / 0.86 | 0.91 / 0.79 | 0.85 / 0.85 |
| explanation_advice | 0.76 / 0.76 | 0.76 / 0.73 | 0.25 / 0.25 | 0.79 / 0.69 | 0.51 / 0.43 | 0.82 / 0.88 | 0.80 / 0.90 | 0.78 / 0.90 | 0.79 / 0.84 |

Platform gaps on the synthetic test (the share error on the first platform minus on the second) with their 90% intervals, the cells resampled with all their versions; reported, not gated:

| Label | chatgpt - gemini | chatgpt - claude | chatgpt - ai_mode | gemini - claude | gemini - ai_mode | claude - ai_mode |
|---|---|---|---|---|---|---|
| social_other | +0.5 [-0.7, +1.8] | +0.1 [-1.2, +1.4] | +1.6 [+0.2, +3.0] | -0.4 [-1.7, +0.9] | +1.1 [-0.2, +2.5] | +1.5 [+0.2, +2.8] |
| make_change | +0.4 [-0.5, +1.5] | +0.6 [-0.3, +1.7] | +0.3 [-0.6, +1.3] | +0.2 [-1.0, +1.4] | -0.1 [-1.2, +1.1] | -0.3 [-1.4, +0.9] |
| navigational | -0.3 [-1.3, +0.7] | -0.9 [-1.8, +0.1] | -1.8 [-3.2, -0.5] | -0.5 [-1.4, +0.2] | -1.5 [-2.7, -0.3] | -1.0 [-2.1, +0.2] |
| fact_lookup | +0.3 [-1.3, +1.8] | +1.9 [+0.4, +3.5] | -0.4 [-2.1, +1.4] | +1.6 [+0.1, +3.2] | -0.7 [-2.4, +1.0] | -2.4 [-4.1, -0.6] |
| explanation_advice | -0.9 [-2.8, +0.9] | -1.8 [-3.7, -0.1] | +0.3 [-1.8, +2.4] | -0.9 [-2.7, +1.0] | +1.3 [-0.9, +3.2] | +2.1 [+0.0, +4.2] |

Confusion matrix, every scored message (rows: the voted label; columns: the model's; by scope in confusion.json):

| Voted | social_other | make_change | navigational | fact_lookup | explanation_advice |
|---|---|---|---|---|---|
| social_other | 795 | 50 | 12 | 37 | 46 |
| make_change | 40 | 3462 | 2 | 70 | 183 |
| navigational | 9 | 15 | 1150 | 30 | 90 |
| fact_lookup | 19 | 92 | 59 | 2041 | 217 |
| explanation_advice | 38 | 200 | 73 | 225 | 1728 |

## Commercial flag

| Scope | Messages | Accuracy | Kappa with the voted labels | Check-set messages | Model's kappa with Opus | Voted labels' kappa with Opus |
|---|---|---|---|---|---|---|
| overall | 10,752 | 93.5% | 0.668 | 956 | 0.570 | 0.762 |
| wildchat | 4,977 | 96.9% | 0.560 | 287 | 0.357 | 0.602 |
| nq | 619 | 99.5% | -0.002 | 32 | n/a | n/a |
| msmarco | 584 | 94.2% | 0.454 | 31 | -0.045 | 1.000 |
| orcas | 816 | 81.5% | 0.544 | 32 | 0.357 | 0.614 |
| synthetic-chatgpt | 942 | 89.8% | 0.650 | 142 | 0.484 | 0.750 |
| synthetic-gemini | 940 | 92.0% | 0.754 | 143 | 0.672 | 0.786 |
| synthetic-claude | 934 | 89.5% | 0.660 | 142 | 0.557 | 0.812 |
| synthetic-ai_mode | 940 | 90.4% | 0.718 | 147 | 0.619 | 0.743 |

Voted share / model share:

| Label | overall | wildchat | nq | msmarco | orcas | synthetic-chatgpt | synthetic-gemini | synthetic-claude | synthetic-ai_mode |
|---|---|---|---|---|---|---|---|---|---|
| yes | 11.6 / 10.5 | 4.1 / 3.3 | 0.3 / 0.2 | 5.7 / 5.7 | 28.2 / 28.3 | 19.2 / 16.0 | 21.1 / 19.7 | 20.0 / 18.1 | 22.4 / 21.0 |

Share error (the model's share minus the voted one) with its 90% interval:

| Label | overall | wildchat | nq | msmarco | orcas | synthetic-chatgpt | synthetic-gemini | synthetic-claude | synthetic-ai_mode |
|---|---|---|---|---|---|---|---|---|---|
| yes | -1.0 [-1.5, -0.6] | -0.7 [-1.2, -0.3] | -0.2 [-0.6, +0.3] | +0.0 [-1.6, +1.7] | +0.1 [-2.3, +2.6] | -3.2 [-4.9, -1.5] | -1.4 [-3.0, +0.1] | -1.9 [-3.6, -0.2] | -1.5 [-3.1, +0.1] |

Precision / recall:

| Label | overall | wildchat | nq | msmarco | orcas | synthetic-chatgpt | synthetic-gemini | synthetic-claude | synthetic-ai_mode |
|---|---|---|---|---|---|---|---|---|---|
| yes | 0.74 / 0.67 | 0.64 / 0.52 | 0.00 / 0.00 | 0.48 / 0.48 | 0.67 / 0.67 | 0.78 / 0.65 | 0.83 / 0.78 | 0.76 / 0.69 | 0.81 / 0.75 |

Platform gaps on the synthetic test (the share error on the first platform minus on the second) with their 90% intervals, the cells resampled with all their versions; reported, not gated:

| Label | chatgpt - gemini | chatgpt - claude | chatgpt - ai_mode | gemini - claude | gemini - ai_mode | claude - ai_mode |
|---|---|---|---|---|---|---|
| yes | -1.8 [-3.7, +0.3] | -1.3 [-3.3, +0.9] | -1.7 [-3.6, +0.3] | +0.5 [-1.5, +2.6] | +0.1 [-1.6, +2.0] | -0.4 [-2.6, +1.6] |

Confusion matrix, every scored message (rows: the voted label; columns: the model's; by scope in confusion.json):

| Voted | no | yes |
|---|---|---|
| no | 9212 | 296 |
| yes | 407 | 837 |

## Synthetic test chats against the need they were written for

How often a synthetic test chat's voted label is the one its generator was asked to write: a check on the generator, not on the model.

| Platform | Chats with a voted main label | Main label as intended | Chats with a voted flag | Flag as intended |
|---|---|---|---|---|
| all | 3,741 | 96.3% | 3,756 | 83.8% |
| chatgpt | 934 | 95.3% | 942 | 82.1% |
| gemini | 939 | 97.6% | 940 | 84.4% |
| claude | 933 | 97.0% | 934 | 83.6% |
| ai_mode | 935 | 95.2% | 940 | 85.1% |

## Bench, pick and spend

Bench (reports/v3/bench.json): in Chrome 158.0.8127.91 with the CPU throttled 4 times, one thread, 160 tokens a message, 200 timed runs. Browser labels: of 50 dev messages run one per call, how many the browser labels as Python's predict does (runtime_agreement), and the largest difference between their probabilities.

| Candidate | Median ms | Mean ms | p95 ms | Load ms | Memory bytes | Meets the budgets | Browser labels as Python's | Largest probability difference |
|---|---|---|---|---|---|---|---|---|
| A | 0.51 | 0.48 | 0.96 | 426 | 37,742,701 | yes | 50 of 50 | 4.1e-07 |
| B | 90.02 | 90.84 | 96.31 | 621 | 45,183,271 | yes | 50 of 50 | 0.015 |
| C | 284.35 | 285.17 | 292.24 | 888 | 82,547,185 | no | 50 of 50 | 0.081 |

Pick (reports/v3/pick.json): B, the smallest file within 0.02 of the best dev kappa among the candidates that meet the speed budgets with the labels they were evaluated on (best: B, 0.769). Dropped: C (median 284.35 ms per message, over the 120 ms budget; memory 82,547,185 bytes, over the 60,000,000-byte budget).

| Candidate | Dev kappa | Bytes | Dropped | Within the margin | Picked |
|---|---|---|---|---|---|
| A | 0.715 | 8,470,455 | no | no | no |
| B | 0.769 | 11,734,125 | no | yes | yes |
| C | 0.797 | 23,269,339 | yes | no | no |

Spend (reports/v3/spend.json), each line's cap, spent, held and left:

| Line | Account | Job | Cap | Spent | Held | Left |
|---|---|---|---|---|---|---|
| 1 | deepseek | synthetic training chats | $5.00 | $0.9899 | $0.0000 | $4.0101 |
| 2 | deepseek | first vote on every message | $10.00 | $2.4231 | $0.0392 | $7.5769 |
| 3 | anthropic | pilot, 300 messages, three models | $5.00 | $0.2797 | $0.0000 | $4.7203 |
| 4 | anthropic | synthetic test chats (Claude Sonnet 5.5) | $5.00 | $4.6093 | $0.0000 | $0.3907 |
| 5 | anthropic | second vote on every message (Claude Haiku 5.5) | $5.00 | $1.2084 | $0.0000 | $3.7916 |
| 6 | anthropic | deciding votes (Claude Sonnet 5.5) | $10.00 | $5.3058 | $0.0000 | $4.6942 |
| 7 | anthropic | quality checks, ~500 + ~1,000 messages (Claude Opus 5.5) | $5.00 | $1.5604 | $0.0000 | $3.4396 |
| 8 | deepseek | reserve: a rerun after the pilot, or a third voter | $5.00 | $0.0043 | $0.0000 | $4.9957 |
| all lines |  |  | $50.00 | $16.3809 | $0.0392 | $33.6191 |

Held is a reserve for requests not settled yet, counted in spent: a run that collects them frees what they did not cost.

## Other candidates, after the pick, for information only

Scored after the pick (B), on the same messages and resamples, for information only. The bar is the picked model's alone, and these scores never change the pick: trying another candidate on the test pools in its place would let the test pools pick the model (design: The bar).

| Candidate | Bytes | Main kappa with the voted labels | Main kappa with Opus (the voted labels') | v3-wildchat-test share errors | Flag kappa with the voted labels |
|---|---|---|---|---|---|
| A | 8,470,455 | 0.744 | 0.787 (0.931) | worst end +2.5 points (make_change) | 0.614 |
| C | 23,269,339 | 0.841 | 0.889 (0.931) | worst end +2.3 points (explanation_advice) | 0.726 |
