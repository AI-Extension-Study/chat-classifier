# v3 pilot, round 2

Jobs: pilot2-deepseek, pilot2-haiku, pilot2-sonnet, check1r2-opus. Check 1: 500 messages from the training pools, train and dev alike; the pilot set is 300 of them. No message text is in this report.

| Labeller | Job | Asked | Labelled | Prompt sha256 |
|---|---|---|---|---|
| deepseek | pilot2-deepseek | 500 | 500 | 8047cb5bb71c |
| haiku | pilot2-haiku | 500 | 500 | 8047cb5bb71c |
| sonnet | pilot2-sonnet | 349 | 349 | 8047cb5bb71c |
| opus | check1r2-opus | 500 | 460 | 8047cb5bb71c |

## Agreement between the voters (pilot set)

| Pair | Messages | Main kappa | Main agreement | Messages, flag | Flag kappa | Flag agreement |
|---|---|---|---|---|---|---|
| deepseek-haiku | 300 | 0.798 | 84.7% | 300 | 0.591 | 89.7% |
| deepseek-sonnet | 300 | 0.751 | 81.0% | 300 | 0.682 | 91.7% |
| haiku-sonnet | 300 | 0.758 | 81.3% | 300 | 0.681 | 92.0% |

## Agreement with Opus (check 1)

| Labels | Messages | Main kappa | Main agreement | Messages, flag | Flag kappa | Flag agreement |
|---|---|---|---|---|---|---|
| deepseek | 460 | 0.776 | 82.8% | 460 | 0.724 | 92.8% |
| haiku | 460 | 0.736 | 79.8% | 460 | 0.653 | 91.1% |
| sonnet | 325 | 0.857 | 88.9% | 325 | 0.769 | 93.5% |
| voted | 460 | 0.836 | 87.4% | 460 | 0.791 | 94.6% |

## Voted main label against Opus (check 1)

Rows: Opus's label. Columns: the voted label.

| Opus | social_other | make_change | navigational | fact_lookup | explanation_advice |
|---|---|---|---|---|---|
| social_other | 33 | 2 | 3 | 2 | 11 |
| make_change | 0 | 118 | 1 | 2 | 4 |
| navigational | 2 | 0 | 42 | 0 | 1 |
| fact_lookup | 0 | 1 | 4 | 105 | 5 |
| explanation_advice | 1 | 8 | 6 | 5 | 104 |

Most confused pairs, either way round:

- social_other and explanation_advice: 12 messages (6.9% of the 175 Opus gave either label)
- make_change and explanation_advice: 12 messages (4.8% of the 249 Opus gave either label)
- fact_lookup and explanation_advice: 10 messages (4.2% of the 239 Opus gave either label)

## Splits (check 1)

A split: deepseek and haiku differ on the main label or the flag, or one gave no vote, so Sonnet decides.

| Group | Messages | Splits | Rate |
|---|---|---|---|
| all | 500 | 121 | 24.2% |
| wildchat | 200 | 38 | 19.0% |
| nq | 33 | 2 | 6.1% |
| msmarco | 33 | 5 | 15.2% |
| orcas | 34 | 17 | 50.0% |
| synthetic | 200 | 59 | 29.5% |

## Synthetic chats: voted label against the intended one (check 1)

| Scope | Chats | Got the intended label | Share |
|---|---|---|---|
| all | 200 | 150 | 75.0% |
| chatgpt | 50 | 39 | 78.0% |
| gemini | 50 | 35 | 70.0% |
| claude | 50 | 41 | 82.0% |
| ai_mode | 50 | 35 | 70.0% |
| intended social_other | 41 | 21 | 51.2% |
| intended make_change | 36 | 29 | 80.6% |
| intended navigational | 43 | 39 | 90.7% |
| intended fact_lookup | 42 | 30 | 71.4% |
| intended explanation_advice | 38 | 31 | 81.6% |

## Cost

| Labeller | Messages sent | Spent | Per message |
|---|---|---|---|
| deepseek | 500 | $0.0043 | $0.000009 |
| haiku | 500 | $0.0096 | $0.000019 |
| sonnet | 349 | $0.1321 | $0.000378 |
| opus | 500 | $0.4127 | $0.000825 |

At full size, with the 1,000-cell synthetic test, the smallest, though no size is affordable: 51,063 messages for each voter, 18,995 of them test or dev.

| Line | Projected | Left |
|---|---|---|
| 2 (deepseek, every message) | $0.4346 | $7.5769 |
| 5 (haiku, every message) | $0.9806 | $3.7916 |
| 6 (sonnet, every split) | $4.6761 | $4.6942 |
| 6 (sonnet, test and dev splits only) | $1.7395 | $4.6942 |

## Synthetic test size

Simulated with v1's unbiased model at d = 0.091 (deepseek 0.086, haiku 0.096 against the voted main label), the synthetic check-1 chats' voted shares (social_other 12%, make_change 17%, navigational 20%, fact_lookup 18%, explanation_advice 33%), and $0.000347 a cell (457 tokens in and 835 out per accepted training cell at Haiku's batch prices, times 1.5). A size is affordable when each line has 25% more left than it needs.

| Cells | Pass share | Mean gap width | Line 2 | Line 4 | Line 5 | Line 6 | Affordable |
|---|---|---|---|---|---|---|---|
| 1,000 | 99.0% | 2.7 points | $0.5433 | $0.4343 | $1.2257 | $2.1743 | no |
| 1,260 | 100.0% | 2.4 points | $0.5544 | $0.5472 | $1.2507 | $2.2934 | no |
| 1,500 | 100.0% | 2.2 points | $0.5646 | $0.6515 | $1.2737 | $2.4033 | no |
| 1,760 | 100.0% | 2.0 points | $0.5756 | $0.7644 | $1.2987 | $2.5223 | no |
| 2,000 | 100.0% | 1.9 points | $0.5858 | $0.8686 | $1.3217 | $2.6322 | no |

No synthetic test size is affordable, so none is proposed: no synthetic test size is affordable: 1,000 cells, the smallest, needs more than line 4 has left.

## WildChat test pool, the bar's share-error rule

An unbiased model at d = 0.091, on 5,000 messages of two a user with the WildChat check-1 messages' voted shares (social_other 6%, make_change 53%, navigational 0%, fact_lookup 12%, explanation_advice 28%), passes in 100.0% of runs; mean interval width 0.8 points.
