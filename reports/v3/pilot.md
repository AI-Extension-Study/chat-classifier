# v3 pilot, round 1

Jobs: pilot-deepseek, pilot-haiku, pilot-sonnet, check1-opus. Check 1: 500 messages from the training pools, train and dev alike; the pilot set is 300 of them. No message text is in this report.

| Labeller | Job | Asked | Labelled | Prompt sha256 |
|---|---|---|---|---|
| deepseek | pilot-deepseek | 500 | 500 | 601810e9fe69 |
| haiku | pilot-haiku | 500 | 500 | 601810e9fe69 |
| sonnet | pilot-sonnet | 350 | 350 | 601810e9fe69 |
| opus | check1-opus | 500 | 460 | 601810e9fe69 |

## Agreement between the voters (pilot set)

| Pair | Messages | Main kappa | Main agreement | Messages, flag | Flag kappa | Flag agreement |
|---|---|---|---|---|---|---|
| deepseek-haiku | 300 | 0.798 | 84.7% | 300 | 0.635 | 90.0% |
| deepseek-sonnet | 300 | 0.735 | 79.7% | 300 | 0.693 | 91.0% |
| haiku-sonnet | 300 | 0.676 | 75.0% | 300 | 0.713 | 92.3% |

## Agreement with Opus (check 1)

| Labels | Messages | Main kappa | Main agreement | Messages, flag | Flag kappa | Flag agreement |
|---|---|---|---|---|---|---|
| deepseek | 460 | 0.749 | 80.7% | 460 | 0.713 | 92.2% |
| haiku | 460 | 0.692 | 76.3% | 460 | 0.703 | 92.8% |
| sonnet | 326 | 0.862 | 89.3% | 326 | 0.721 | 91.4% |
| voted | 460 | 0.814 | 85.7% | 460 | 0.761 | 93.9% |

## Voted main label against Opus (check 1)

Rows: Opus's label. Columns: the voted label.

| Opus | social_other | make_change | navigational | fact_lookup | explanation_advice |
|---|---|---|---|---|---|
| social_other | 27 | 4 | 3 | 2 | 15 |
| make_change | 1 | 120 | 1 | 1 | 2 |
| navigational | 2 | 0 | 47 | 0 | 0 |
| fact_lookup | 3 | 2 | 0 | 105 | 3 |
| explanation_advice | 0 | 3 | 8 | 16 | 95 |

Most confused pairs, either way round:

- fact_lookup and explanation_advice: 19 messages (8.1% of the 235 Opus gave either label)
- social_other and explanation_advice: 15 messages (8.7% of the 173 Opus gave either label)
- navigational and explanation_advice: 8 messages (4.7% of the 171 Opus gave either label)

## Splits (check 1)

A split: deepseek and haiku differ on the main label or the flag, or one gave no vote, so Sonnet decides.

| Group | Messages | Splits | Rate |
|---|---|---|---|
| all | 500 | 120 | 24.0% |
| wildchat | 200 | 45 | 22.5% |
| nq | 33 | 0 | 0.0% |
| msmarco | 33 | 4 | 12.1% |
| orcas | 34 | 17 | 50.0% |
| synthetic | 200 | 54 | 27.0% |

## Synthetic chats: voted label against the intended one (check 1)

| Scope | Chats | Got the intended label | Share |
|---|---|---|---|
| all | 200 | 143 | 71.5% |
| chatgpt | 50 | 38 | 76.0% |
| gemini | 50 | 30 | 60.0% |
| claude | 50 | 41 | 82.0% |
| ai_mode | 50 | 34 | 68.0% |
| intended social_other | 41 | 15 | 36.6% |
| intended make_change | 36 | 29 | 80.6% |
| intended navigational | 43 | 40 | 93.0% |
| intended fact_lookup | 42 | 31 | 73.8% |
| intended explanation_advice | 38 | 28 | 73.7% |

## Cost

| Labeller | Messages sent | Spent | Per message |
|---|---|---|---|
| deepseek | 500 | $0.0184 | $0.000037 |
| haiku | 500 | $0.0094 | $0.000019 |
| sonnet | 350 | $0.1287 | $0.000368 |
| opus | 500 | $0.4025 | $0.000805 |

At full size, with the 1,000-cell synthetic test: 51,063 messages for each voter, 18,995 of them test or dev.

| Line | Projected | Left |
|---|---|---|
| 2 (deepseek, every message) | $1.8760 | $9.9816 |
| 5 (haiku, every message) | $0.9557 | $5.0000 |
| 6 (sonnet, every split) | $4.5059 | $10.0000 |
| 6 (sonnet, test and dev splits only) | $1.6762 | $10.0000 |

## Synthetic test size

Simulated with v1's unbiased model at d = 0.099 (deepseek 0.074, haiku 0.124 against the voted main label), the synthetic check-1 chats' voted shares (social_other 9%, make_change 17%, navigational 22%, fact_lookup 20%, explanation_advice 32%), and $0.000347 a cell (457 tokens in and 835 out per accepted training cell at Haiku's batch prices, times 1.5). A size is affordable when each line has 25% more left than it needs.

| Cells | Pass share | Mean gap width | Line 2 | Line 4 | Line 5 | Line 6 | Affordable |
|---|---|---|---|---|---|---|---|
| 1,000 | 98.0% | 2.8 points | $2.3450 | $0.4343 | $1.1946 | $2.0952 | yes |
| 1,260 | 100.0% | 2.5 points | $2.3928 | $0.5472 | $1.2189 | $2.2099 | yes |
| 1,500 | 100.0% | 2.3 points | $2.4369 | $0.6515 | $1.2414 | $2.3158 | yes |
| 1,760 | 100.0% | 2.1 points | $2.4846 | $0.7644 | $1.2657 | $2.4305 | yes |
| 2,000 | 100.0% | 2.0 points | $2.5287 | $0.8686 | $1.2882 | $2.5364 | yes |

Proposed: 1,000 cells. Why: 1,000 cells is the smallest size whose simulated gaps pass in at least 80% of runs (98%), and every line can afford it.

## WildChat test pool, the bar's share-error rule

An unbiased model at d = 0.099, on 5,000 messages of two a user with the WildChat check-1 messages' voted shares (social_other 8%, make_change 53%, navigational 0%, fact_lookup 13%, explanation_advice 26%), passes in 100.0% of runs; mean interval width 0.8 points.
