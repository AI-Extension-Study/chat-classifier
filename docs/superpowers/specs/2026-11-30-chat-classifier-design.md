# Chat classifier: design

2026-11-30, draft for approval. Repo: `AI-Extension-Study/chat-classifier` (private), cloned in the home at `classifier/chat-classifier`.

## What this is for

The study records participants' chats on ChatGPT, Gemini, Claude and Google AI Mode without their text (IRB: researchers never read chat text). We want to know which chatbot people use for which kinds of task. This repo builds a small classifier that labels each user message with two category sets from Chatterji et al. (2025), intent and topic group (the paper's third, work or not, was dropped; see Scope), "How People Use ChatGPT", NBER w34255 (`misc/w34255.pdf` in the home), so our numbers can be read next to that paper's. The classifier runs in the participant's browser and only labels leave it.

The main use is a comparison across platforms (platform by task). That makes per-platform accuracy the central requirement: if the classifier is worse on Gemini chats than on ChatGPT chats, part of any Gemini/ChatGPT difference is measurement. Some arms sharpen this: MainSurvey SwitchToGemini blocks ChatGPT and Claude, SwitchToChatGPT blocks Gemini and Claude, and the EC Switch arms pay people to use Edge or Chrome (home `docs/repos/AI-extension-testing.md:112-116`).

## Scope

v1 labels each user message with:

| Classifier | Labels | Paper source |
|---|---|---|
| Intent | `asking`, `doing`, `expressing` | Appendix A.2 |
| Topic | `writing`, `practical_guidance`, `technical_help`, `multimedia`, `seeking_information`, `self_expression`, `other_unknown` | Appendix A.3 (24 categories), grouped by Table 3 |

Work dropped (user, 2026-12-01): the paper's work/non-work label is not a v1 output. Measured on the DeepSeek labels: when the labeller's first answer was `work`, a second labelling of the same chat said `non_work` 40% of the time (kappa 0.53, against 0.80 for intent and 0.83 for topic group), and only 44% of synthetic chats written as work were labelled work. Much of that looks inherent, since a message often does not show whether it is for the person's job. The work labels stay in `data/labels.jsonl` (the label prompt is the paper's, pinned, and asks for all three), but no classifier is trained on them and no result reports them. This drops the comparison with the paper's headline work share.

English only. Out of scope for v1: work or not, the 24 fine topics as an output, O*NET work activities, interaction quality, and wiring the classifier into the crawlers and the extension (a separate project once v1 passes; see Later).

Any of these makes v1 a failure even if it runs:

- chat text, or anything from which text could be rebuilt or guessed (embeddings, hashes, keywords), leaving the browser;
- errors that differ by platform enough to show a platform difference that is not there;
- crawls getting noticeably slower, or the extension much bigger;
- labels changing without a version change.

## Constraints

- IRB: no participant data in this repo, ever. Training and test data are public (WildChat) or synthetic; no code path reads the home's `data/raw/`. Outputs are fixed-list labels and counts.
- Labelling: the team's Claude accounts are not used for labelling, and there is no API budget (user, 2026-11-30). Labels, and the synthetic chats, come from ChatGPT's Instant model on chatgpt.com, in rounds that Claude in Chrome runs from a runner page (the Labeller section's dated paragraphs). Pasting effort caps the number of labels, so the design has to work with about 10,000 labelled messages. There is no deadline (user, 2026-11-30).
- Runtime: at most 10 MB added to the extension, at most 5 ms per message on a mid-range laptop, no network access for the model, identical output in Chrome and Edge.
- The inference code will later run inside the crawlers, so it is a TypeScript package with no dependencies.
- Data never goes in git. Public data licences are respected (WildChat-1M is ODC-BY).

## What the paper does

Each user message is labelled with up to 10 preceding messages (user and assistant) as context, each truncated to 5,000 characters, by gpt-5-mini with the Appendix A prompts, one classifier per call (Section 3.2). Human validation on 149 WildChat items (Table 5):

| Classifier | Human vs human κ | gpt-5-mini vs human plurality κ |
|---|---|---|
| Work | 0.66 | 0.83 |
| Intent | 0.60 | 0.74 |
| Topic, 7 groups | 0.47 | 0.56 |

The topic prompt asks for one of 24 categories; Table 3 groups them into 7. The paper says its replication package includes 100,000 WildChat messages labelled by this pipeline (Section 3.2). It is not online; the paper says its code is available on request.

## Approaches considered

Small model. The user picked static embeddings.

| Approach | Added size | Per message | Trade-off |
|---|---|---|---|
| Word and character n-grams + logistic regression | 1-5 MB | under 1 ms | many weights to learn, so it needs many labels; weak on paraphrase |
| Static word embeddings + linear head (Model2Vec-style) | about 4-10 MB, pruned, 8-bit | about 1 ms | pretrained embeddings carry meaning, so a small head learns from few labels; the tokenizer has to be ported |
| Small transformer (MiniLM-class, ONNX in WASM) | 25-35 MB | tens of ms, plus a reload on every service-worker wake | likely most accurate; over the size and speed budget; fallback only |
| Chrome's built-in Gemini Nano | 0 | slow | not in Edge, needs capable hardware, changes with Chrome updates; excluded |

Sizes and speeds are estimates, to be measured. Sending text to any outside service is excluded by the IRB rule.

Labelling. Three routes were on the table: the Claude API's batch mode (about 50,000 labels for roughly $25 on Haiku 5.5 to $900 on Opus 5.5), scripted headless Claude Code on the team's subscriptions, and pasting batches into another chatbot by hand. The user first chose the subscriptions, then moved to pasting (same day) after the design review asked whether a labelling script is allowed on a consumer subscription. Pasting fits the static-embedding model, whose head needs few labels, but it makes labelling the main cost of the project (see Effort).

Topic granularity. The user chose the 7 groups. The labeller still answers the paper's 24-category prompt and the answer is mapped to the 7 groups by Table 3, because a prompt that asks for 7 groups directly would be a different instrument from the paper's. The 24-category answer is kept in the training data; the model and its outputs use the 7 groups.

## Design

### Unit and outputs

A chat is an ordered list of turns `{role: 'user' | 'assistant', text}`. Each user message is classified with up to 10 preceding turns as context, each cut at 5,000 characters, as in the paper.

The package returns each user message's two labels, and per chat: for each classifier, the count of each label over the chat's user messages; the two labels of the first user message; the number of user messages; how many were skipped (empty, or not English); and the classifier version. Per-message labels make joint breakdowns possible (topic by intent). Which of these forms goes into the upload, and whether per-chat probability sums go too, is decided in the integration project under the IRB rule; the package supports all of them so that choice does not force a second data-format bump.

The English check runs in the browser and is a cheap heuristic (for example, the share of letters that are Latin and the share of tokens found in the vocabulary), tuned against WildChat's `language` field. Skipped messages are counted, never guessed.

### Labeller

Another chatbot, chosen by the user, applies the three Appendix A prompts verbatim. The prompt is `taxonomy/label-batch-prompt.txt`: the transcripts first, then the three prompts, then a strict reply format (one `n,work,intent,topic` line per item, the batch id echoed on the first line, `END,<count>` on the last). Transcripts come first because the topic prompt refers to "the user conversation at the top"; turns are marked `[user]:` and `[assistant]:` as in Table 2. The prompt text was rebuilt from the PDF (line-wrap markers, page breaks and split accents removed); all 24 topic categories are present with their examples. `taxonomy/label-batch-smoke-test.txt` is a ready-to-paste batch of five made-up items for checking that a chatbot follows the format.

How a batch runs:

1. A script writes a batch file with the items filled in: up to 10 preceding turns per item, user turns cut at 5,000 characters as in the paper, assistant turns cut at 1,500 so a paste holds more items, and the whole paste kept under the character cap in `train/config/batching.json`: 40,000 in the build plan, 60,000 at first, 120,000 with at most 60 items for Sonnet, and 60,000 with at most 40 items for ChatGPT Instant (the third dated paragraph below).
2. The batch is pasted into its own new temporary chat with ChatGPT's Instant model, the same model every time (the dated paragraphs below; the first plan was ChatGPT's "medium" mode by hand, then Sonnet on claude.ai).
3. The reply's code block comes back with the model's name, which every label records.
4. A parser checks the batch id, that every item has exactly one line, that every value is in its label set, and the END count. Failed or missing items go back into the queue.

Labeller change (user, 2026-11-30): ChatGPT "medium", pasted by hand, became Sonnet on claude.ai with extended thinking off, signed in to a test Claude account and run by an agent (a Claude Code session driving Claude in Chrome), one new chat per batch with memory off. It writes the synthetic chats too. The agent keeps up to 3 batches open at once, one per tab; that limit and the batch sizes come from `train/config/batching.json`, to be set from the dry run's measurements. The paper's prompts, the reply format and the repeats are unchanged. Each label records the model's name as claude.ai's model menu shows it, and each generator batch records it as its generator.

Rounds (user, 2026-11-30): nobody drives a browser from this machine, so the agent of the paragraph above is dropped. Each round, `./bin/paste export` writes one folder with every batch it can make now, in all phases at once: the open batches, unchanged, and a new batch for each piece of free work whose inputs exist. The phase order and the open-batch limit do not apply. The user runs the batches on claude.ai elsewhere (Sonnet, extended thinking off, the test account, each batch in its own new chat) and brings back one text file of replies headed by the model's name, and `./bin/paste import` splits it at its BATCH lines and ingests each reply with the usual checks. Round 1 is every generator batch and every WildChat label batch, round 2 the label batches for the synthetic chats, the repeats now due and round 1's leftovers, and round 3 whatever is still missing. A batch missing from the file, or one the chatbot refused, stays open and is exported again; one refused at two imports, by a reply that fails the checks or by the user's `REFUSED` line, is abandoned by the next export, and its work goes back in the queue. A `REFUSED` line that names the item or cell the chatbot will not do sets it aside and abandons the batch at import. Since the synthetic chats can now be labelled before their gen phase is complete, an `all` target over a synthetic pool is met only once that phase is complete. Each label records the model as `claude.ai <name>`, from the file.

Labeller change 2 (user, 2026-12-01): ChatGPT's Instant model on chatgpt.com labels and writes the synthetic chats, replacing Sonnet; round 1, exported for Sonnet, was never run, and was moved to `data/archive/` and exported again. Claude in Chrome, in the browser's side panel, runs each round: the user opens the round folder's `RUN.html` and pastes its `INSTRUCTIONS.md` (`train/config/export-instructions.md`, filled) into Claude in Chrome, which sends each batch in a new temporary chat. The side panel has no terminal and its context cannot hold a round (round 1 is 9.6 MB), so `RUN.html` holds the batches and does the checking (`train/runner/`): text moves between the page and ChatGPT only through the clipboard, never through Claude's context. The page reads each reply as the import does, stores it only under a batch in flight that it names, joins replies in parts, sends a miscounted batch once more in a new chat, keeps its state in IndexedDB, and downloads one replies file. Label batches go back to 40 items and 60,000 characters, since Instant's window on ChatGPT Plus was 32,000 tokens when last checked and round 1's largest paste was 124,623 characters; the page hands out the largest label batch first and the prompt stops the run if ChatGPT calls it too long. Generator batches stay at 8 cells. The import now stores the `MODEL:` line's name as it is (the page writes `chatgpt.com <the model menu's name>`); `ingest` alone stores `chatgpt-instant`. The paper's prompts, the reply format and the repeats are unchanged.

Labeller change 3 (user, 2026-12-01, the same day): the user reopened the no-API rule and chose DeepSeek's API, the cheapest feasible one, model `deepseek-flash` (DeepSeek-V4.1-Flash) with thinking off, sent by `./bin/paste api-run`. The reasons were money and time: the whole labelling run, about 4.4M tokens in and 1M out over three rounds, costs about $2.50 at DeepSeek's peak prices and $1.15 off-peak (prices read from DeepSeek's pricing page on 2026-12-01), and a round takes minutes instead of hours of Claude in Chrome. The batches, prompts, reply format, checks and repeats are unchanged; each batch is one request, and a reply the import would not store whole is sent once more. Temperature stays at DeepSeek's default (1), so the 5% repeats still measure the labeller's agreement with itself. Only WildChat chats (public) and synthetic chats are sent. The labeller is now a DeepSeek model, not OpenAI's, which matters for comparing label shares with the paper's; that comparison is an open item. Smoke test on round 1: the largest label batch (L0112, 21 items, 13,736 tokens in) and a generator batch (G0001, 8 cells, 3,740 tokens out) both came back whole at the first try, for $0.0048 together. The runner page stays as the fallback. Round 1's run then showed that DeepSeek often answers the user's last message at the end of a generated chat, which made the whole cell invalid: 128 of 175 generator batches failed their first try, and the run cost $1.28 with the retries. Since a conversation must end with the user's last message (the one a label is for), the parser now drops closing [assistant] turns with a warning and keeps the version; the user's messages are unchanged (controller's ruling, 2026-12-01). Judged that way, round 1 kept 1,388 of 1,400 cells and labelled 3,991 of 4,000 items; the replies file puts each batch's best try last, since the import tries the last copy first.

Labelling run (2026-12-01): four rounds through `deepseek-flash`, 662 requests, 4.38M tokens in and 1.66M out, $1.54 in all (round 1 $1.28, round 2 $0.24, rounds 3 and 4 $0.02), every phase complete. Synthetic chats: 1,600 for training and 3,998 for testing (2 SKIP lines). First labels: real-train 1,500, real-test 2,500 (1 item set aside after failing twice), synthetic-train 1,600, synthetic-test 3,992 (6 set aside). Repeat pairs: 472. The labeller's agreement with itself (Cohen's kappa over the repeat pairs): work 0.53, intent 0.80, topic group 0.83, so the work label is the noisiest. The labelled topic group equals the cell's intended one for 67% of synthetic-train and 69% of synthetic-test chats. Most rows the parser rejected gave the intent `unclear`, a topic value, not an intent; their items were labelled again in a later round.

Labeller pilot (2026-12-01, `./bin/paste pilot`, $0.52): 972 items (the 472 labelled twice, and 125 synthetic chats a platform) relabelled with `deepseek-v4-pro` (thinking off) and with `deepseek-flash` thinking. Neither beats the current labels. Pro agrees with them on 89% of intents and 86% of topic groups, the same as Flash agrees with itself; on 779 synthetic chats, the share labelled as written goes from 74.1% to 72.3% (intent) and from 67.5% to 69.4% (topic group), and Flash thinking does no better (71.9%, 68.4%). A majority of the three adds 0.4 points on intent and 2.6 on topic group. Where all three agree (about 80% of chats), 21% of intents and 25% of topic groups still differ from what the chat was written for, so most of that gap is in the synthetic chats or the categories, not the labeller. Decision pending with the user; the labels stay as they are.

Classifier v1 (2026-12-01; `./bin/paste model-train --version 1`, then `./bin/paste model-eval` on its file; results in `reports/v1/`): v1 fails the bar on four of its seven rules: the real-test share errors, the synthetic-test platform gaps, and intent kappa on both test pools. Topic group kappa and the file size hold. Each command ran once, and nothing was changed after the test numbers were seen.

`model-train` (printout in `reports/v1/train.txt`) split the training pools' labelled items into 2,486 training and 614 dev items. Of the three bases, potion-base-8M (Hub revision `bf8b056651a2c21b8d2565580b8569da283cab23`) had the best mean dev kappa, 0.548 against 0.505 for 4M and 0.425 for 2M, so no smaller base came within 0.01 of it: intent 0.567 at C 0.3, topic group 0.528 at C 1. Its file is 8,471,168 bytes. The revision is recorded here because the code did not pin it when v1 was trained; `embed.REVISIONS` (`train/chatcls/embed.py`) now pins all three candidates. The learning curve's last doubling, 1,243 to 2,486 items, gained +0.029 intent and +0.053 topic group, so by the stopping rule more labels would help both. Intent's gain is about one standard error of a dev kappa (near 0.03 on about 600 items), and its curve dips from 0.551 at 800 items to 0.538 at 1,243, so the case for more labels is clearer for topic group.

On the test pools, intent kappa is 0.535 on real-test and 0.567 on synthetic-test, under 0.60; topic group kappa is 0.481 and 0.518, over 0.47. On real-test, 6 of the 10 share-error intervals fall outside ±3 points. The worst is writing, +8.4 points [+6.8, +10.1]: the model labels 42.3% of messages writing where the reference labels have 33.9%. Rare labels are under-predicted (other_unknown -4.6, expressing -2.9). On synthetic-test, 10 of the 60 platform-gap intervals fall outside ±5 points, and 9 of the 10 pair AI Mode with another platform. On ChatGPT, Gemini and Claude chats the model gives too much practical_guidance (share errors +5.0 to +7.6) and too little seeking_information (-5.1 to -6.9); on AI Mode both errors are near zero (-0.1 and +0.4). So the six AI Mode gaps on those two labels have estimates 5.1 to 7.7 points from zero, past the margin before any interval is drawn; the worst is practical_guidance on ChatGPT minus AI Mode, +7.7 [+4.6, +10.9]. The other four failing gaps (intent doing against AI Mode, and practical_guidance on ChatGPT minus Claude) have estimates of 2.6 to 4.2 points and fail on their intervals' width.

An unbiased model at the measured disagreement rates passes the real-test rule in 81.5% of 200 simulated runs, so the real-test failure comes from the model's bias, not the test set's size. It passes the gap rule in 2.5% of runs when a cell's four versions draw their errors independently and in 98.5% when they share them (both rules: 1.5% and 80.5%). The model's own gap intervals average 4.0 points wide, close to the independent bound's 4.2 (shared: 2.4), so its errors on a cell's versions are mostly not shared, and at this noise level synthetic-test is too small for the gap rule even without bias. How many cells the gap rule would need was not simulated. Evaluated: 2,500 real-test items from 1,779 users (1 item set aside; the other 1,499 were never labelled, by design) and 3,992 synthetic-test items from 1,000 cells (6 items set aside, no cell).

Options for the user to choose; none is started:

- More labels. Labelling the 1,500 unlabelled real-train items costs about $0.15 at deepseek-flash prices and adds less than a doubling. The curve still rises, but real-test intent (0.535) is further below 0.60 than one last-doubling gain (+0.029). These are all ChatGPT chats, so they add no AI Mode examples. That matters for the three intent doing gaps, where AI Mode is the outlier; the six topic group AI Mode gaps come instead from the ChatGPT, Gemini and Claude versions' practical_guidance and seeking_information errors above, against an AI Mode near zero.
- A larger base. Dev mean kappa rose with each base (0.425, 0.505, 0.548), but 8M is the largest candidate and already uses 8,471,168 of the 10,000,000 bytes, so a base much larger than 8M fits only with a pruned vocabulary. This plan built no pruning, and the TypeScript tokenizer would have to match it.
- Fine-tuning the embeddings, the spec's fallback. It needs new training code and new dependencies in the env (a deep-learning library such as PyTorch; env changes need the user's yes). If only the vectors change, the file keeps its format and size. The labels leave room: the labeller agrees with itself at kappa 0.736 (intent) and 0.822 (topic group) on real-test's 119 repeat pairs, against the model's 0.535 and 0.481. Whether fine-tuning reaches that is untested.
- Larger test sets. Intervals narrow with the square root of the number of cells, so more test cells would let an unbiased model pass the gap rule, but they would not by themselves pass v1, whose six AI Mode gap estimates are past 5 points. New cells and their labels go through deepseek-flash; the whole labelling run, which wrote the 1,400 cells' chats and labelled every pool, cost $1.54.

At v1's disagreement an unbiased model passes the gap rule in only 2.5% of runs when a cell's versions err independently (above), and v1's errors are closer to independent than to shared: from the interval widths, their correlation across a cell's versions is about 0.24. So a better model alone is unlikely to pass the gap rule at 1,000 cells unless its disagreement falls well below v1's, which on synthetic-test is 0.20 to 0.22 for intent and 0.35 to 0.38 for topic group, by platform (`unbiased.disagreement` in `reports/v1/metrics.json`, the rates the simulation used). Passing most likely needs a better model and more test cells together.

Method changes made while the plan ran, which change how the Data and Evaluation sections below read:

- The dev split draws WildChat items by user (`hashed_ip`) and synthetic items by cell, so no user or cell sits on both sides. The item-level split had raised potion-base-2M's dev intent kappa from 0.448 to 0.510.
- The learning curve trains on 400, 800 and 1,600 items, half of the training items and all of them, instead of the spec's 1,000, 2,000 and 5,000. The stopping rule reads the last doubling, half to all, and a gain near 0.01 is within the dev noise above.
- The kappa rule is checked on real-test and on synthetic-test separately, and must hold on both.
- Real-test intervals resample users (`hashed_ip`), not conversations, since a user can have two items.
- The unbiased pass probability is reported under two couplings of a cell's platform versions (independent, the lower bound; shared, the upper bound), next to the real model's mean gap-interval width. They bound the pass rate for errors that are not negatively correlated across a cell's versions.

Classifier v2 (2026-12-02; spec `docs/superpowers/specs/2026-12-01-classifier-v2-design.md`, plan `docs/superpowers/plans/2026-12-01-classifier-v2.md`; `./bin/paste model-train --version 2`, then `./bin/paste model-eval` on its file; results in `reports/v2/`): v2 fails the same four rules as v1, and misses the v2 spec's own test of success, the real-test share rule with no loss of kappa, on both counts. The real-test share errors came close: 1 of 10 intervals falls outside ±3 points, against 6 for v1. Intent kappa rose on real-test and fell on synthetic-test, and the platform gaps got worse, 17 of 60 outside against 10. Each command ran once, at dd3fc3f (c93bcbb and later commits add only the reports and docs), and nothing was changed after the test numbers were seen.

| Rule | Needs | v1 | v2 |
|---|---|---|---|
| real-test share error (10 labels) | each 90% interval within ±3 points | fails: 6 of 10 outside; worst end +10.1 (topic group writing) | fails: 1 of 10 outside; worst end -3.6 (topic group practical_guidance) |
| synthetic-test platform gap (10 labels, 6 pairs) | each 90% interval within ±5 points | fails: 10 of 60 outside; worst end +10.9 (topic group practical_guidance, chatgpt - ai_mode) | fails: 17 of 60 outside; worst end +11.2 (intent doing, chatgpt - ai_mode) |
| intent kappa, real-test | at least 0.60 | fails: 0.535 | fails: 0.554 |
| intent kappa, synthetic-test | at least 0.60 | fails: 0.567 | fails: 0.529 |
| topic group kappa, real-test | at least 0.47 | holds: 0.481 | holds: 0.506 |
| topic group kappa, synthetic-test | at least 0.47 | holds: 0.518 | holds: 0.511 |
| model file size | at most 10,000,000 bytes | holds: 8,471,168 bytes | holds: 8,471,168 bytes |

What changed from v1. All 3,000 real-train items are labelled, so `model-train` (printout in `reports/v2/train.txt`) split 3,681 training and 919 dev items (v1: 2,486 and 614). The base is potion-base-8M again, with the best mean dev kappa, 0.559 against 0.531 for 4M and 0.482 for 2M. Every head of every base chose v1's scaling (only the two scalars standardized) over standardizing every column; the chosen C is 0.1 for intent and 3 for topic group (v1: 0.3 and 1). The learning curve's last doubling, 1,840 to 3,681 items, gained +0.014 intent and +0.005 topic group, so by the stopping rule more labels would help intent only. Each head's shift, fitted on the out-of-fold logits of the WildChat items in train plus dev and added to its intercepts, is: intent asking -0.44, doing -0.45, expressing +0.89; topic group writing -0.37, practical_guidance -0.07, technical_help -0.22, multimedia +0.21, seeking_information -0.14, self_expression +0.29, other_unknown +0.30. The shifts leave those items' out-of-fold top-label shares within 0.17 points (intent) and 0.10 points (topic group) of their reference shares.

The dev check fitted the shift within the training split and scored that split's model on dev, without the shift and with it. Dev mean kappa went from 0.559 to 0.552, a drop of 0.0071, under the 0.02 that stops the run. The check's own residuals are not printed; one over 1 point (`SHIFT_MAX_RESIDUAL` in `train/chatcls/train_model.py`) would have stopped the run. The largest share error in each dev group, in points:

| On dev | Intent, without the shift | Intent, with it | Topic group, without | Topic group, with |
|---|---|---|---|---|
| kappa | 0.601 | 0.587 | 0.517 | 0.517 |
| WildChat | +2.7 (asking) | -3.0 (doing) | -2.7 (practical_guidance) | -2.3 (writing) |
| synthetic chatgpt | +5.0 (doing) | -6.2 (asking) | +10.0 (writing) | +5.0 (practical_guidance) |
| synthetic gemini | +6.2 (doing) | +5.0 (doing) | -6.3 (multimedia) | -6.3 (multimedia) |
| synthetic claude | +5.0 (doing) | +7.5 (expressing) | -7.5 (practical_guidance) | -7.5 (practical_guidance) |
| synthetic ai_mode | +5.0 (asking) | -5.0 (doing) | +5.0 (writing) | -2.5 (technical_help) |

The dev table shows no measured benefit from the shift. Intent kappa fell by 0.014, and intent's largest WildChat error went from +2.7 points (asking) to -3.0 (doing); topic group kappa did not move, and its largest WildChat error went from -2.7 to -2.3. The check could not tell whether the shift helps on WildChat: dev has about 600 WildChat items, so a common label's share error there has a standard error of about 2 points, and every WildChat error in the table, with or without the shift, is within about 1.5 standard errors of zero. The synthetic dev groups are smaller: every synthetic error in the table is a multiple of 1.25 points, to rounding, so those rows are coarse.

v2 changes three things at once (twice the WildChat labels, the C, the shift), and nothing printed scores v2 without its shift on the test pools. Before the shift, v2's largest WildChat dev error was already 2.7 points for each head, against v1's real-test writing error of +8.4, so the dev check does not show that the shift, rather than the labels and the C, removed that error.

On real-test the share errors are now small: writing +0.2 points (v1 +8.4), other_unknown -0.2 (v1 -4.6), expressing +0.6 (v1 -2.9). The interval left outside is practical_guidance, -2.0 [-3.6, -0.4], where v1 had -2.0 [-3.7, -0.5]. On synthetic-test v2 over-uses expressing, 9.2% of chats against 3.7% in the reference labels (v1: 0.9%), at precision 0.29, and its intent accuracy falls from 78.6% to 74.8%. The intent shift raises expressing's probability on every chat (it adds to that label's intercept and takes from the other two), so it pushes toward this over-use; how much of the over-use it caused, the test pools cannot say, because the labels and the C changed with it.

Of the 17 failing gaps, 15 pair AI Mode with another platform (v1: 9 of 10), and 10 have estimates past 5 points before any interval is drawn (v1: 6), all against AI Mode; the largest is seeking_information on ChatGPT minus AI Mode, -8.4 [-11.2, -5.7]. v1's nine AI Mode failures all remain. Eight are new: intent asking against AI Mode (three pairs), topic group self_expression against AI Mode (three), and intent doing on ChatGPT against Gemini and against Claude; practical_guidance on ChatGPT minus Claude now holds. On the new AI Mode gaps, self_expression's share error is +3.9 to +4.5 points on ChatGPT, Gemini and Claude and -0.4 on AI Mode, and asking's is -0.9 to -2.7 on the three and +3.6 on AI Mode.

An unbiased model at v2's disagreement rates passes the real-test rule in 82.0% of 200 runs (v1: 81.5%). It passes the gap rule in 0.5% of runs when a cell's versions draw their errors independently and in 91.5% when they draw them together (v1: 2.5% and 98.5%), and both rules in 0.5% and 74.5% (v1: 1.5% and 80.5%). So even the upper bound's estimate is now under the 80% the test sets were sized for. That is the direction to expect, since v2 disagrees more with the reference labels on synthetic-test: intent 0.245 to 0.265 by platform, against 0.203 to 0.223 for v1 (`unbiased.disagreement` in each `metrics.json`). The simulation alone does not settle it: each pass rate comes from 200 runs, so 74.5%, like v1's 80.5%, has a Monte Carlo standard error of about 3 points. v2's own gap intervals average 4.3 points wide, against 4.4 for independent errors and 2.5 for shared ones (v1: 4.0, 4.2 and 2.4), so its errors on a cell's versions are again mostly not shared.

What this leaves. More labels like these are not the route to 0.60 intent kappa: every real-train item is labelled, the last doubling gained 0.014 on dev, and real-test intent is 0.046 short, more than three such gains. That needs a stronger model, a larger base with a pruned vocabulary or fine-tuning (v1's options above). Dev ran ahead of the test pools: intent kappa was 0.587 on dev with the shift, against 0.554 on real-test and 0.529 on synthetic-test, so a model chosen on dev needs room above 0.60 there. The gap rule needs a stronger model and more synthetic test cells together: more cells narrow the intervals but do not move v2's AI Mode gap estimates (above), and an unbiased model at v2's disagreement, with errors as independent as v2's, almost never passes at 1,000 cells.

Whether the next version keeps the shift is the user's choice. The dev check could not tell (above), and the rest of the evidence points both ways:

- For keeping it: the rare labels the shift raises most, expressing and other_unknown, went from v1's under-predictions to within a point of zero on real-test (above). For expressing, the change in C pushes the other way, which leaves the shift and the extra labels. A head fitted by scikit-learn minimizes the mean log-loss plus the sum of squared weights times 1/(2 C n), for n training items, so the product C n sets the regularization: 460 for v2's intent head (C 0.1, train plus dev's 4,600 items) against 930 for v1's (C 0.3, 3,100 items). v2's intent head is therefore about twice as regularized, which by itself pushes toward fewer rare labels, not more: a stronger penalty pulls each chat's logits toward the intercepts, where the common labels win. Topic group's C n went the other way, from 3,100 to 13,800, so for other_unknown the C and the shift push the same way.
- For dropping it: on synthetic-test, v2's asking share fell from v1's by 6.1 to 7.7 points on ChatGPT, Gemini and Claude but by 3.1 on AI Mode, and its self_expression share rose by 3.5 to 3.9 points on those three but by 0.6 on AI Mode; those two labels account for 6 of the 8 new failing gaps. One shift moves the platforms' shares by different amounts when their chats sit at different distances from the boundary it moves, since only chats near it change label. So the v2 design's premise, that one shift leaves the platform gaps about where they are, did not hold, though on test the shift is again confounded with the labels and the C. By the C argument above, the over-use of expressing on synthetic-test also comes from the shift or the labels.

For the next version, a measurement on training and dev data alone would separate the shift from the labels and the C: print every label's dev error in every group with and without the shift (`rebalance_check` in `train/chatcls/train_model.py` computes them already; the printout shows only the largest per group), or count, by platform, the synthetic-train chats whose label changes when the shift is added to their out-of-fold logits. Scoring v2 without the shift on the test pools would make the choice from test numbers, so it must not feed the decision.

Test-set reuse: v2's direction (more labels and a shift) was chosen after v1's test result was seen. v2's own choices (base, C, scaling, the shift, the dev check) come from training and dev data only.

Checks on the labels themselves:

- About 5% of items are labelled twice, in different batches and positions. A repeat is due only once its first label is stored, so in rounds it comes in the round after its first label. While its pool's target is not met it also waits 3 batches after the first label; once the target is met, the pool's remaining repeats are fetched without that gap, so a round can hold batches made only of repeats. Their agreement (test-retest κ) is the ceiling on how well any model can agree with these labels, so results are read against it. No setup is required to beat a fixed κ such as 0.9 that the labeller may not reach with itself.
- Agreement on those repeats is tracked by batch, to catch drift.
- Optional: a team member labels about 150 public WildChat messages, and the authors' 100,000 labels, if they send them, would measure our labels against the paper's directly.

Known departures from the paper: a different labelling model (record which); all three tasks in one pass; several items in one chat; assistant turns cut at 1,500 rather than 5,000 characters.

### Data

Real: WildChat-1M (the non-toxic release, ODC-BY), English, US conversations where there are enough. One random user message per conversation, as the paper samples, so every split is by conversation.

Synthetic: the same chatbot writes them (user, 2026-11-30) from `taxonomy/generate-batch-prompt.txt`; `taxonomy/generate-batch-smoke-test.txt` is a two-cell test paste. Code builds the cells, eight per paste for round 1 (five at first; `train/config/batching.json`):

- person: age band, occupation, education, US region, comfort with technology;
- need of the last user message: purpose (work or personal), intent, one of the 24 categories (so every fine category is covered), and a life area to keep situations varied;
- style notes: typos, lowercase, fragments, dictated run-ons, pasted text, follow-ups like "10 more";
- for each platform, the number of user messages and rough words per message, drawn from per-platform quantiles of the study's exports (below).

The person's parts fit together: each occupation allows only some educations (mostly a floor), students and the jobs that need a graduate degree allow only some ages, and nobody aged 18-24 has a graduate degree. The code draws the occupation, then the age, then the education (`occupation_rules` and `educations_by_age` in `train/config/cell_values.json`).

Each cell is written once for each platform (ChatGPT, Gemini, Claude, AI Mode): same person and need, typed the way they would type it there. The prompt describes what each platform is (AI Mode is a mode of Google Search, so first messages read like queries; Gemini works with Google's apps and takes dictation on Android), and a need that makes no sense on a platform comes back as a SKIP line. Conversations end at the user's last message, the one that gets labelled; assistant turns stay under about 80 words; images and files appear as `[image attached]` or `[file attached: name.ext]` markers. The person's messages are told to avoid em dashes and other marks of generated text, so the model cannot learn "synthetic" as a feature.

These matched sets let platform gaps be compared on the same tasks. When a task gets the same label whatever the platform, its errors cancel in the gap, so a gap is much less noisy than with independent sets; how much less depends on that agreement and is measured (for v1, little: its mean gap width is 4.0 points, against 4.2 for independent errors and 2.4 for shared ones; see Classifier v1 above). WildChat is all ChatGPT, so these chats are our only view of the other three platforms. The intended need is stored but never shown to the labeller; agreement between intended and labelled task is reported as a check on the generator.

Lengths from the exports (user, 2026-11-30): a home script reads the format-2 detail records in `data/raw/` and writes, per platform, quantiles of user messages per chat and of `text_words` per user message. Only that file enters this repo: those quantiles, the participant and chat counts per platform, and the names of the pull folders, all aggregates with no identifiers and no text; nothing else from the exports does.

Test sets, labelled and frozen before any training:

- real: WildChat messages;
- synthetic: matched sets for the four platforms, from a separate generation run whose persona values and instruction wording (`taxonomy/generate-batch-prompt.test.txt`) are not used for training data.

Their sizes follow from the bar (below). Training data mixes real and synthetic, and its size follows a learning curve: train at 1,000, 2,000 and 5,000 labels and stop labelling when doubling the labels raises κ on a dev split by less than 0.01.

### Model

Pretrained English static embeddings from the Model2Vec family, or ones distilled with its tool from a sentence-transformer, with the vocabulary pruned and the vectors quantized to 8 bits to fit the size budget. The builder picks the base model by the evaluation, under two constraints: its tokenizer must be portable to plain TypeScript with exact parity (BERT-style WordPiece is the easy case), and its licence must allow shipping it.

Features: the mean-pooled embedding of the target message and the mean-pooled embedding of its context, concatenated, plus a few cheap scalars (message length, position in the chat). Context turns are cut the way the labeller saw them (assistant turns at 1,500 characters), in training and in the browser alike. Heads: one multinomial logistic regression per classifier (2, 3 and 7 classes; work, the 2-class one, was dropped on 2026-12-01, see Scope) on frozen embeddings, with unweighted classes, since class weights would bias the shares. Fine-tuning the embeddings is a fallback if the frozen version misses the bar.

Evaluation always runs on the exported, quantized model file, read by a Python reader of the same format, so reported numbers are those of what ships.

### TypeScript package

At the repo root, since npm installs a git dependency from the root. Pure functions, no globals, no network: the caller loads the model file and passes its bytes. One binary model file per version, with a header (version, dimensions, label lists) and a SHA-256 trailer over every byte before it, which the loader checks before reading anything (format 1, amended 2026-12-01 so a header edit cannot load silently; `train/chatcls/model_file.py` documents the bytes). An integer `CLASSIFIER_VERSION` changes with any change to weights, tokenizer, features or labels. Weights of released versions are committed under `model/`; intermediate models are not.

Parity tests, the guard against silent failure:

- identical token IDs to the Python tokenizer on at least 10,000 strings, including accents, emoji, CJK, URLs and code;
- identical labels to the Python reader on every test-set item, probabilities within 1e-4.

Benchmark: time per message, load time and memory, in Node and in a real Chromium extension service worker.

### Evaluation and the bar

Reference labels: the pasted-chatbot labels on the frozen test sets. Reported for each classifier, overall and per platform: accuracy, Cohen's κ, the labels' own test-retest κ, per-label precision and recall, the confusion matrix, and each label's share error (its share under the model minus its share under the reference labels) with 90% bootstrap intervals by conversation (as built, synthetic-test resamples cells and real-test resamples users; see the method changes under Classifier v1 above). Joint shares (topic by intent) are reported the same way.

Items and cells that the labelling loop sets aside (no valid label or chat in two replies, or skipped by hand) are counted per pool and reported with the evaluation, because they are a selection on the frozen test samples. They are read with `workflow.set_aside()`, which joins the manual skips in `data/set_aside.jsonl` with the set-asides by two strikes on the closed batch records; the file alone misses the second kind.

v1 passes when all of these hold (work, which they still count, was dropped on 2026-12-01; see Scope):

- real set: for every label of the three classifiers, the 90% interval of the share error lies within ±3 points;
- synthetic sets: for every label and every pair of platforms, the 90% interval of the difference between the two platforms' share errors lies within ±5 points (user, 2026-11-30);
- κ against the reference labels at least the paper's human-vs-human κ (0.66 work, 0.60 intent, 0.47 topic);
- the runtime budget above.

Joint shares are reported, not gated: their cells are small and noisy.

The test sets are sized so that a model with no bias passes all of these comparisons with probability at least 0.8 (at v1's disagreement, the simulation under Classifier v1 above puts it at 1.5% to 80.5% for both interval rules). The builder computes the sizes by simulation from the disagreement rate measured on the first 300 labelled items, and reports that probability with the results. Rough guide, assuming about 15% of items flip a given label between model and reference labels and matched synthetic sets: the 5-point margin needs about 1,000 items per platform (3 points would have needed about 3,000), and the real set about 2,500. A rule written as point estimates (the first draft's "within 3 points" on 500 items per platform, across 72 comparisons) would fail an unbiased model by chance.

Each version ships with its test-set confusion matrices, which later analysis can use to correct shares.

## Repo layout and environment

```
package.json, tsconfig.json, src/, test/   TypeScript package (what the crawlers install)
model/                                     released weights and their manifest
taxonomy/                                  Appendix A prompts, the batch labelling prompt, 24-to-7 mapping (Table 3)
train/                                     Python: data, batch builder and label parser, training, evaluation, tests
data/                                      gitignored (samples, batches, labels); data/MANIFEST.json (hashes, sources) is committed
reports/                                   evaluation reports
docs/superpowers/specs/                    this document
```

Python runs in a new conda env, `chat-classifier`. Both languages have tests. Taxonomy tests check that the mapping covers each of the 24 categories exactly once and matches Table 3, and pin the prompt text by hash so any edit is deliberate.

## Later: integration (separate project)

Each crawler calls the package on the turns it already holds and puts only labels in its record. The Gemini, Claude and AI Mode crawlers never dispatch text today (home `docs/repos/crawlers.md:60`), and rex-content-processing passes a point on unredacted if a processor rejects (`crawlers.md:103`), so classifying in the extension's redactor would route text through a path that can leak it. The model file ships once in the extension and is loaded once per worker life, not once per crawler. Crawlers must pass images and files as the same `[image attached]` and `[file attached: name.ext]` markers the synthetic chats use, or the Multimedia topic loses its main cue. Adding labels to the records likely means a data-format bump, which re-sends every chat in each browser's crawl window once, so each browser classifies its whole window during its first passes.

## Effort

About 10,000 labelled items: matched synthetic test sets of about 4,000, a real test set of about 2,500, training labels of about 3,000, plus 5% repeats. At about 20 WildChat or 40 synthetic items per paste, that is about 350 labelling pastes, plus about 275 pastes that write some 5,500 synthetic chats (five cells, up to 20 chats, per paste). The test sets, not the training data, are most of the work. The first 300 labels may move these numbers either way. At round 1's sizes (up to 60 items and 120,000 characters a label paste, 8 cells a generator paste), a run on copies of the frozen pools with every reply good took 175 label pastes and 175 generator pastes, over three rounds of about 245, 100 and 7.

## Open items

1. Asking the paper's authors for their 100,000 labelled WildChat messages (optional). A hand-labelled gold set was tried and dropped (user, 2026-12-01: "it is difficult for me too ... just use labels we have"); `./bin/paste gold-page` and `gold-compare` stay for later. The DeepSeek labels are the reference labels.

Settled 2026-11-30 by the user: the 5-point platform margin, export quantiles for synthetic lengths, no deadline, the same chatbot writing the synthetic chats, and that chatbot being Sonnet on claude.ai with extended thinking off, on a test Claude account, run in rounds (the Labeller section's dated paragraphs; the first choice was ChatGPT's "medium" mode, from OpenAI, which also made the paper's labeller, gpt-5-mini). Every batch goes to a new chat with memory off, so saved memory and earlier chats cannot carry over between batches, and every label records the model.

Smoke tests, 2026-11-30, both on ChatGPT's "medium" mode, the first choice: the label paste (`taxonomy/label-batch-smoke-test.reply.txt`) came back in format, with plausible labels on all five items. The generator paste (`taxonomy/generate-batch-smoke-test.reply.txt`) came back in format: 8 of 8 conversations, every one with exactly the requested number of user messages and ending on a user message, user messages within 10 words of the requested length (35 against about 25 at worst), assistant turns of 37 to 62 words, and no SKIP lines.
