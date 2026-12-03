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
- Claude Haiku 5.5 refused to write the test chats twice, the second time with the study's purpose stated, so Claude Sonnet 5.5 writes them within line 4's cap. Line 4 spent $4.61 and paid for 944 of the 1,000 cells, 3,775 chats; the other 56 cells were left out by a partial freeze of whole cells (2026-12-03, my call).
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

## Speed budgets for the extension

The earlier design limited the model to 10 MB added to the extension, 5 ms per message on a mid-range laptop, and no outside libraries. For v3 these are lifted (user, 2026-12-02): up to about 30 MB added, at most 20 ms per message on a slow laptop, and one library, onnxruntime-web (Microsoft's open-source runtime for models in browsers).

The candidate that ships must, on a slow laptop, label a message in at most 20 ms, load in at most 1 s, and use at most 60 MB of memory. In the extension (a later plan) it runs in its own background worker, loads only when a crawl pass has new messages, spends at most about 1 s of computing per pass, labels the first-install backlog only while the computer is idle, uses one thread on the processor, and reads at most 160 tokens per message, context included.

Changed (user, 2026-12-03): at most 120 ms per message at 160 tokens; load (1 s) and memory (60 MB) unchanged. Under 20 ms only A qualified, though B and C beat it by 0.054 and 0.082 in dev kappa; B (92 ms per message at 160 tokens) meets 120 ms, and C (288 ms, 82.5 MB) stays out on speed and memory. The user chose this budget after the pick and before any test pool was scored, so the test pools still feed no choice. On dev's real message lengths, unpadded as the extension runs them, B takes about 37 ms per message on average (18 ms at the median) under the same throttling (reports/v3/speed_by_length.json); the per-pass limit above (about 1 s of computing per crawl pass, the backlog only while idle) is unchanged, so a pass labels fewer messages.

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
