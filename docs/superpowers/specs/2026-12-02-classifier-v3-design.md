# Classifier v3 design: new labels and a small transformer

2026-12-02. Replaces v1 and v2's labels (intent and 7 topic groups) with the labels the team chose, and the static-embedding model with a small transformer if a bake-off shows it is worth its cost. v1 and v2 stay as they are (`reports/v1/`, `reports/v2/`).

## Why

The professor wants to know how complex people's requests are: navigational, a short factual answer, or more complex (meeting, 2026-12-01). The experiment changes which tools people can use (arms block AI Mode, block ChatGPT or Gemini, hide AI Overviews) and records where they go and whether they click, so the labels should say what would satisfy a request, which is what decides whether an AI answer replaces a click. The team chose five main labels and a Commercial flag (Slack table, 2026-12-02).

v1 and v2 are static-embedding models: they see which words a message contains, not how it is phrased. The new labels turn on phrasing ("chase login" is Navigational, "chase customer service number" is Fact lookup, "how do I dispute a charge with chase" is Explanation / advice), which a small transformer reads and a static model does not.

Two hard limits: the classifier must not slow the extension or participants' computers, and the API budget for this whole design is $50.

## The labels

Each message gets one main label and a yes/no Commercial flag. A message is labelled by the first rule that matches:

1. No request for information or output: **Social / other** ("thanks!", "hi", "lol", "you're wrong").
2. Asks for something to be written, edited, translated, summarized, coded or designed, or pastes in material to work through: **Make / change** ("write a cover letter", "fix this error [code]", "make it shorter", "10 names for my bakery", "translate this paragraph").
3. Wants to reach a specific site, page, app or account; the answer is a link: **Navigational** ("youtube", "chase login", "ups tracking").
4. One short answer would fully satisfy: a name, number, date, price, yes/no or one-line definition, live facts included: **Fact lookup** ("capital of Peru", "lakers score", "when does Costco close", "chase customer service number", "what is a roth ira", "what's 15% of 80").
5. Any other request for information or advice, where the answer takes more than a line (steps, explanation, comparison, recommendation, plan): **Explanation / advice** ("how do index funds work", "how to tie a tie", "best laptop under $800", "plan 3 days in Rome", "gift ideas for my dad").

**Commercial:** yes when the person is looking to buy, book, compare or visit a product, service, store or business ("amazon", "costco hours", "best laptop under $800", "cheap flights to NYC"); no otherwise ("history of Nike", "write a product description for my shop").

A message is read with up to 10 turns before it as context, so a follow-up ("and in France?", "make it shorter") is labelled by what it asks in that conversation.

## Scope

- Labelled: messages people send to ChatGPT, Gemini, Claude and AI Mode, which the crawlers collect. Google searches are not labelled in this version. The training data includes real search queries, so adding them later needs a test set, not a new model.
- In this design: the data, the labels, the three candidate models, the bake-off, and the speed budgets the chosen model must meet.
- Later, each with its own plan: the TypeScript version that runs in the extension, wiring it into the crawlers (through the extension's release process), and the test site (paused on branch `test-site`; it will show v3's labels).

## Approaches

Labelling, under a $50 budget:
- **Two model families vote, a stronger model breaks ties (chosen).** DeepSeek flash and Claude Haiku 5.5 label everything; Claude Sonnet 5.5 decides where they disagree. Two families keep one model's quirks from becoming the truth, the split cases are where the labels are genuinely unclear, and the vote shares become soft labels for training.
- Three frontier families plus 2,000 human-labelled messages: about $2,000. Rejected on cost (user, 2026-12-02).
- One model labels everything: v1 and v2's approach; one model's habits become the reference. Rejected.

Model, under the speed limits:
- **A bake-off of three candidates (chosen):** a fine-tuned static model (today's type, about 8 MB, well under 1 ms a message), a tiny transformer (about 11M parameters, BERT-Mini class), and a small one (about 22M, MiniLM class). The smallest within about 2 points of the best ships.
- An on-device LLM (Chrome's built-in Gemini Nano): needs a strong graphics card or a lot of memory, so not every participant has it, and it would slow machines. Rejected.

## Data

About 51,000 messages, from three sources:

| Source | Messages | Why |
|---|---|---|
| WildChat (real ChatGPT chats, already downloaded) | ~30,000 user messages, openers and follow-ups | real chat language |
| Public search queries: Natural Questions (Google) and MS MARCO (Bing) for Fact lookup; ORCAS (Bing queries with the page clicked) for Navigational | ~10,000 | Fact lookup and Navigational are rare in chats |
| Synthetic chats in each platform's style | 7,063 for training from 1,766 cells (written by DeepSeek flash); for testing, 3,775 from 944 cells, each need written in all four platforms' styles (by Claude Sonnet 5.5) | the only view of Gemini, Claude and AI Mode |

- WildChat is sampled as before (English, non-toxic, at most 2 messages per user), from users not in v1/v2's test pool.
- The synthetic chats are balanced across the five labels and the Commercial flag on each platform, with lengths from `train/config/platform_lengths.json`. The test chats come from a model family the classifier never trained on, so the test shows whether it learned the task rather than one model's writing.
- Splits: train, dev and test by user (WildChat), by query (search), and by need for synthetic chats, so each need's platform versions stay on one side. The test pools are frozen and never feed any choice.
- Natural Questions and MS MARCO hold no navigational queries (MS MARCO excluded them; Natural Questions kept only question-shaped ones). Real Navigational examples come from ORCAS if its terms allow research use; otherwise Navigational comes from synthetic chats only, and the report says so (my call). Each dataset's licence is checked before use.
- The synthetic test is matched, as in v1: each need is written once per platform, so platform gaps compare the same tasks. The number of needs is set after the pilot, by simulation from the pilot's disagreement rate, within line 4 (my call).
- Claude Haiku 5.5 refused to write the test chats twice, the second time with the study's purpose stated, so Claude Sonnet 5.5 writes them within line 4's cap. Line 4 spent $4.61 of its $5 cap, and 944 of the 1,000 cells came back whole, 3,775 chats (one AI Mode version was a SKIP line). The other 56 cells, from 9 pastes with no passing try and from P0125, which Anthropic's content filter blocked, were left out by a partial freeze of whole cells (2026-12-03, my call).
- The generator prompts are `taxonomy/v3-generate-prompt.txt` (training chats) and `taxonomy/v3-generate-prompt.test.txt` (test chats), pinned in `train/chatcls/taxonomy.py` at sha256 `9e1ed772246ed71bf7dd8ec5363ff82f5fc54aa0b177f18e25c2f200d9059616` and `39efe2995ac43e03055058692be2bfab50204728f97df640393defe788425d1d` (each kind's last message spelled out, after the first training paste ended several cells on another kind (2026-12-02); the reply format's example names the cell's own id, after the full training run lost 31 pastes to copied example ids (2026-12-02); the test prompt says what the chats are for, after Claude Haiku 5.5 refused the first test paste (2026-12-03)).

## Labelling

- One prompt, built from the labels section above (rules, order, hard cases), asking for the main label and the Commercial flag for each message in a batch.
- The prompt is `taxonomy/v3-label-prompt.txt`, pinned in `train/chatcls/taxonomy.py` at sha256 `8047cb5bb71c601ac3bf76fa83d612d2e05ebdd2c10cabf35f77435eec4d8b02` (2026-12-03).
- Pilot round 1 (2026-12-02, my call): the voters' prompt gained three hard cases, after the cheap voters labelled thank-yous after a request as advice, where Sonnet and Opus called them social_other, and list-type queries as fact_lookup and general searches for places as navigational, where Opus called both advice; the labels did not change.
- Every message: DeepSeek flash and Claude Haiku 5.5 (thinking off). Where they differ on the main label or the flag, Claude Sonnet 5.5 decides. Each message keeps its votes, so training can use the share of votes for each label.
- **Pilot first:** 300 messages, labelled by all three models, show which labels get confused. A rule is sharpened, or two labels merged, before the full run; the reserve line pays for a rerun.
- **Quality checks, two sets (my call):** before the full spend, Claude Opus 5.5 labels about 500 messages from the training and dev pools, to check the voters; after it, Opus labels about 1,000 messages from the test pools, stratified by source and platform, to score the chosen model. Agreement with Opus is the yardstick, since no paid human labels are in the budget. Optionally, the team labels about 200 hard messages as a human sanity check.

## Budget

$50 in lines of $5 and $10 (user, 2026-12-02). Each line is a hard cap on its own job; money a line does not use stays as credit.

| # | Account | Job | Estimate | Cap |
|---|---|---|---|---|
| 1 | DeepSeek | synthetic training chats | ~$3 | $5 |
| 2 | DeepSeek | first vote on every message | ~$4 to 6 | $10 |
| 3 | Anthropic | pilot, 300 messages, three models | ~$1 | $5 |
| 4 | Anthropic | synthetic test chats (Claude Sonnet 5.5) | ~$5, the whole cap | $5 |
| 5 | Anthropic | second vote on every message (Claude Haiku 5.5) | ~$2 to 3 | $5 |
| 6 | Anthropic | deciding votes (Claude Sonnet 5.5) | ~$5 | $10 |
| 7 | Anthropic | quality checks, ~500 + ~1,000 messages (Claude Opus 5.5) | ~$3 | $5 |
| 8 | DeepSeek | reserve: a rerun after the pilot, or a third voter | none | $5 |

Anthropic jobs use the Message Batches API (half price). DeepSeek jobs run off-peak where they can. Keys: in the macOS Keychain, account `chat-classifier`, services `chat-classifier-deepseek` and `chat-classifier-anthropic` (or `$DEEPSEEK_API_KEY` and `$ANTHROPIC_API_KEY`), read at run time only, never printed, logged, written to a file or committed. Only WildChat, public search queries and synthetic chats go to any API, never participant data.

## Models and the bake-off

- Candidates: (A) the static model, potion-base-8M with its vectors fine-tuned for the new labels; (B) a tiny transformer, about 11M parameters; (C) a small transformer, about 22M parameters. Each predicts the main label and the flag.
- Input: the message, the user's previous message, and the last part of the assistant's previous reply, at most 160 tokens in all. The voting models read up to 10 earlier turns; what the shorter context costs on follow-ups is measured on dev (my call).
- Training: on the training split, learning from the vote shares (soft labels); settings chosen on dev only. B and C are stored at 8 bits. No rebalancing shift: v2's single shift moved the platforms differently (my call).
- The pick, on dev only (my call): main-label kappa against the voted labels; the smallest candidate within 0.02 of the best that meets the speed budgets below.
- Scoring the chosen model, on the frozen test pools, per platform: kappa with the voted labels, kappa with Opus on the test check set, each label's share error, and the platform gaps. The other two candidates' test scores are reported after the pick, for information only.
- Speed, measured in Chrome on one thread, with Chrome's CPU throttled 4 times on the user's Mac standing in for a slow laptop: time per message at 160 tokens, load time, memory.
- One message per call (2026-12-02, my call): the extension labels each message on its own, unpadded, as evaluation does. B and C's 8-bit graphs scale their activations per run, over the whole batch and its padding, so a message labelled in a batch or padded could get another label than the one evaluated. A's labels are the same either way. The speed bench pads to 160 tokens only to time the worst case.
- Basic graph optimization (2026-12-02): Python and the extension run onnxruntime with basic graph optimization, because at full optimization Python fuses B's and C's 8-bit operations and its labels differed from onnxruntime-web's on up to 12 of 50 messages (real-size B with untrained heads); at basic the labels agree, though probabilities still differ by up to 0.008 (my call).

## The bar

v3 goes into the extension only if the chosen model passes both rules (user, 2026-12-02):

- Main label: its kappa with Opus on the test check set is at least the voted labels' kappa with Opus, less 0.05. The model must nearly match its teachers.
- Real chats: on WildChat's test pool, the 90% interval of each main label's share error (the model's share minus the voted labels' share) lies within ±3 points, as in v1.

The platform gaps and the Commercial flag are reported, not gated: at a test size this budget allows, even a model with no bias would usually fail a ±5-point gap rule (v2's simulation). If the chosen model fails, v3 stays out of the extension, and the team looks at why before deciding anything. Another candidate is not tried on the test pools instead, since that would let the test pools pick the model.

## Result (2026-12-03)

v3 fails the bar on rule 1, so it stays out of the extension until the team has looked at why. The pick, candidate B (`google/bert_uncased_L-4_H-256_A-4`, `data/models/v3-candidate-B.bin`, 11,734,125 bytes, sha256 `d0eaa49c521a9d5ca8e93a2a918ac3f65c99cf9c28511161a951bc5e860aa3c9`), has a main-label kappa with Opus of 0.861 on the test check set (954 messages). The rule needs 0.881, the voted labels' 0.931 less 0.05. Both numbers are agreement with Opus, not with people: no person labelled these messages. Rule 2 holds: on WildChat's test pool the worst end of a share error's 90% interval is +1.8 points (make_change). Against the voted labels themselves, B's main kappa on test is 0.813 overall and 0.704 on WildChat (0.769 on dev). `v3-eval` ran once, and nothing changed after the test numbers were seen. The candidates were trained twice on the same labels, a dry run and then the final files once the whole-branch review's fixes had added label fingerprints to their records; the bench and the pick ran again after the budget change. Results are in `reports/v3/`: `report.md`, `metrics.json` and `confusion.json`; `train.txt`, the training printout saved from the run; `bench.json`, `pick.json`, `speed_by_length.json` and `rule1_dev_preview.json`.

Rule 1 is lost mostly on real chats. B's kappa with Opus, less the voted labels', is -0.155 on WildChat's 284 check messages (0.700 against 0.855), -0.102 and -0.105 on the 31 MS MARCO and 31 ORCAS messages, and -0.027 to -0.070 on the four synthetic platforms (0.898 to 0.931 against 0.946 to 0.983), more than 0.05 below on Gemini, Claude and AI Mode. The candidates scored after the pick, for information only, show the same on WildChat: A 0.628 and C 0.724. C's overall 0.889 is 0.043 below the voted labels: within 0.05 on every synthetic platform, level or above on MS MARCO and ORCAS, and 0.130 below on WildChat. The plan does not switch to C on a test score. The voted labels agree with Opus more on the synthetic test chats (0.946 to 0.983) than on WildChat (0.855) or on check 1's training-pool messages (0.836 in pilot round 2). Claude Sonnet 5.5 wrote those chats and decided their splits, and Opus is the same family, so part of that agreement may be one family reading chats it wrote. The test chats may also simply be clearer: 96.3% got the main label they were written for, against 75.0% of check 1's synthetic chats in round 2. That comparison fits the same-family reading too, since Sonnet decided the splits on the chats it wrote, and the records do not separate the two.

The pick. Dev main kappa of the 8-bit files: A 0.715, B 0.769, C 0.797 (Commercial flag 0.599, 0.632, 0.705). Under the first 20 ms budget only A qualified (commit 29de2d2's `bench.json`: median A 0.47 ms per message at 160 tokens, B 92.45, C 288.03). A dev-only preview of rule 1 (`reports/v3/rule1_dev_preview.json`), on check 1's 80 dev messages with Opus's round 1 labels, put A 0.201 below the voted labels and B and C 0.033 below. The user then raised the per-message budget to 120 ms (Speed budgets, below), and under it the pick is B, with C dropped on speed and memory (the committed `bench.json`: A 0.51 ms, B 90.02, C 284.35 and 82.5 MB). The same preview with Opus's round 2 labels, run after the decision, put C level with the voted labels and B still 0.033 below; on 80 messages that is within noise.

Follow-ups whose earlier turns the model reads only in part score lowest. On dev, B scores 0.789 on the 5,306 openers, 0.775 on the 546 follow-ups whose earlier turns it reads whole, and 0.685 on the 1,988 follow-ups it reads in part.

Reported, not gated. The Commercial flag: B's kappa with the voted labels is 0.668, and with Opus 0.570 against the voted labels' 0.762 (on WildChat 0.357 against 0.602). Platform gaps on the synthetic test are within ±2.5 points at their point estimates, though 9 of the 30 intervals exclude zero; the largest is fact_lookup, Claude minus AI Mode, -2.4 points (90% interval -4.1 to -0.6).

Data and spend. ORCAS was used, as the only real source of navigational queries (65.7% of ORCAS test queries are navigational by the votes). The synthetic training chats were written under the training generator prompt at sha256 2fe4bbea (MANIFEST's `v3-synthetic-train`), before its last pin, which changed only the reply format's example id; the test chats under 39efe299. The deciding vote refused 15 pastes outright, which leaves 123 test messages (1.1%) without a voted main label, out of the main-label scores, and Opus left P0019's 40 check messages unlabelled after two refusals. Pilot round 2 (`reports/v3/pilot2.md`) puts the voted labels' kappa with Opus on check 1 at 0.836 (round 1: 0.814); its synthetic test sizing section is moot, since the test was frozen after round 1. v3's API spend was $16.38 of the $50, by line: 1 $0.99, 2 $2.42, 3 $0.28, 4 $4.61, 5 $1.21, 6 $5.31, 7 $1.56, 8 $0.00. Lines 1 and 4 ($5.60) paid for writing the synthetic chats, the rest for votes and checks. Of the total, $0.04 is held for 4 DeepSeek requests that logged no response.

Before anything ships: Natural Questions is CC BY-SA 3.0, and B trained on it; whether the share-alike reaches the weights is the user's call. C's tokenizer.json sets truncation and padding at 128, so a TypeScript port of C must ignore them; B's sets neither.

## Speed budgets for the extension

The earlier design limited the model to 10 MB added to the extension, 5 ms per message on a mid-range laptop, and no outside libraries. For v3 these are lifted (user, 2026-12-02): up to about 30 MB added, at most 20 ms per message on a slow laptop, and one library, onnxruntime-web (Microsoft's open-source runtime for models in browsers).

The candidate that ships must, on a slow laptop, label a message in at most 20 ms, load in at most 1 s, and use at most 60 MB of memory. In the extension (a later plan) it runs in its own background worker, loads only when a crawl pass has new messages, spends at most about 1 s of computing per pass, labels the first-install backlog only while the computer is idle, uses one thread on the processor, and reads at most 160 tokens per message, context included.

Changed (user, 2026-12-03): at most 120 ms per message at 160 tokens; load (1 s) and memory (60 MB) unchanged. Under 20 ms only A qualified, though B and C beat it by 0.054 and 0.082 in dev kappa; B (90.02 ms per message at 160 tokens in the bench the pick used, 92.45 in the first) meets 120 ms, and C (284.35 ms, 82.5 MB) stays out on speed and memory. The user chose this budget after the pick and before any test pool was scored, so the test pools still feed no choice. On dev's real message lengths, unpadded as the extension runs them, B takes about 37 ms per message on average (18 ms at the median) under the same throttling (reports/v3/speed_by_length.json); the per-pass limit above (about 1 s of computing per crawl pass, the backlog only while idle) is unchanged, so a pass labels fewer messages.

## Constraints

- IRB: nothing reads the home's `data/raw/`; participant text never leaves the browser; only labels do.
- Test pools never feed any choice: rules after the pilot, settings, or the pick.
- A model changes only with its version: v3 is version 3, with its own record under `reports/v3/`. The transformer needs a new model file format (the network plus its label lists), defined in the plan.
- Commits on the feature branch need the user's yes, as before; no Claude attribution; docs plain, no em dashes.

## Left to the plan

The prompt's exact wording, batch sizes, the WildChat and search-query samples, the synthetic chats' prompts, the training settings, the model file format, and the tests.

## Risks

- The cheap voters may label worse than expected on these labels. The pilot and the Opus check show it before the full spend, and the reserve pays for a change.
- Navigational messages are rare in chats; ORCAS and the synthetic chats supply them, but real participants' navigational messages may look different.
- Sonnet's deciding votes are the line nearest its cap: about $7 to 10 if 35 to 50% of messages split. The pilot's split rate shows which; the cap stops the job either way.
- Without human labels, "accuracy" means agreement with Opus, not with people.
