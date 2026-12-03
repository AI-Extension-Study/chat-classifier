# chat-classifier

A small classifier that runs in a study participant's browser and labels each user message of a chat with two category sets from Chatterji et al. (2025), "How People Use ChatGPT" (NBER w34255): Asking/Doing/Expressing, and the paper's 7 topic groups. The paper's third, work or not, was dropped on 2026-12-01: the labeller could not label it consistently (design doc, Scope). Only the labels leave the browser. It exists to show which chatbot the AI-Extension study's participants use for which kinds of task.

Status: the labelling pipeline (issue #1) is built, and every pool is labelled to its target through deepseek-flash (2026-12-01). v1 is trained and evaluated and fails the bar (`reports/v1/report.md`). v3 (new labels, model votes, a small transformer) fails its bar on rule 1 and stays out of the extension (2026-12-03, `reports/v3/report.md`; its design and plan are in the v3 section below). Design: `docs/superpowers/specs/2026-11-30-chat-classifier-design.md`. Plans: `docs/superpowers/plans/2026-11-30-labelling-pipeline.md` and `docs/superpowers/plans/2026-12-01-classifier-v1.md`.

Credits: real chats come from WildChat-1M (Zhao et al. 2024, `allenai/WildChat-1M`, ODC-BY). The labelling prompts are Appendix A of Chatterji et al. (2025), used verbatim. v3 also trains and tests on public search queries: NQ-open from Natural Questions (Kwiatkowski et al. 2019; Lee et al. 2019; `google-research-datasets/nq_open`, CC BY-SA 3.0), MS MARCO v2.1 (Nguyen et al. 2016, `microsoft/ms_marco`) and ORCAS (Craswell et al. 2020). Microsoft's terms allow MS MARCO and ORCAS for non-commercial research only and grant no licence (https://microsoft.github.io/msmarco/, https://microsoft.github.io/msmarco/ORCAS); `train/chatcls/v3/search.py` pins each source and records its terms.

## Labelling

Every label and every synthetic chat comes from DeepSeek's API, model `deepseek-flash` with thinking off, each batch in a request of its own (user, 2026-12-01). The fallback is ChatGPT's Instant model on chatgpt.com, driven by Claude in Chrome from the round folder's runner page, `RUN.html`. Only WildChat chats, public search queries (Natural Questions, MS MARCO, ORCAS) and synthetic chats go to any API or otherwise leave the machine. `./bin/paste` runs everything below.

### One-time setup

1. The env: `conda env create -f train/environment.yml` (env `chat-classifier`).
2. The real pools: `cd train && conda run -n chat-classifier python -m chatcls wildchat`. It downloads WildChat-1M (3.4 GB) into `data/external/` and freezes `real-test` (4,000 items) and `real-train` (3,000).
3. The length quantiles: `train/config/platform_lengths.json` is committed. It comes from the home's `scripts/classifier/length_quantiles.py`, run from the AI-Extension home over the nightly exports: `conda run -n claude-tools python -I scripts/classifier/length_quantiles.py --out classifier/chat-classifier/train/config/platform_lengths.json`. It only matters before step 4.
4. The cells: `cd train && conda run -n chat-classifier python -m chatcls cells` freezes `cells-train` (400) and `cells-test` (1,000).

A frozen pool is never rewritten; `data/MANIFEST.json` records its sha256, and every read checks it.

### Rounds

The work goes in rounds of three steps:

1. `./bin/paste export` writes a folder, `data/exports/round-<k>/`, with every batch that can be made now. `--out DIR` writes it to DIR instead. A folder that exists is refused, never overwritten.
2. `./bin/paste api-run --budget 2.50` sends every batch of the latest round to DeepSeek and writes `round-<k>-replies-api.md` in the round's folder (below). The fallback: open the folder's `RUN.html` in Chrome and paste its `INSTRUCTIONS.md` into Claude in Chrome, which runs each batch through ChatGPT's Instant model; the page downloads `round-<k>-replies-<n>-of-<n>.md`. Either file starts `MODEL: <name>`, then the replies, and a line `REFUSED,<id>` (or `REFUSED,<id>,<n>`) for a batch the chatbot refused.
3. `./bin/paste import FILE` stores every reply in that file and prints one summary.

It takes two or three rounds. At the sizes in `batching.json`, with every reply good, they hold 314, 147 and 9 batches (measured on copies of the frozen pools, 2026-12-01):

1. Round 1: every generator batch (175, the training and the test cells) and every WildChat label batch (139), about 9.6 million characters of pastes.
2. Round 2: the label batches for the chats round 1 wrote, the repeats now due, and round 1's leftovers.
3. Round 3: whatever is still missing, mostly the synthetic chats' repeats.

`export` prints the batches by phase and kind, the total characters and the folder. The folder holds:

| File | What |
|---|---|
| `INSTRUCTIONS.md` | the prompt to paste into Claude in Chrome: `train/config/export-instructions.md` with the round's numbers and the page's `file://` address |
| `RUN.html` | the runner page, with every batch of the round in it (`train/runner/`, below) |
| `ALL.md` | every batch, generator batches first, each between `===== BEGIN <id> =====` and `===== END <id> =====` lines |
| `batches/<id>.txt` | each batch's paste, a byte copy of `data/batches/<id>.txt` |
| `round.json` | the round number, when it was made, the batch ids by kind and the batch sizes |

An export holds every open batch unchanged (same id, same paste) and a new batch for every piece of work it can make now, in all phases at once: generator cells, WildChat items up to their targets, the synthetic chats written so far, and the repeats now due. Neither the phase order nor `max_open_batches` applies, and it goes over the phases until a pass makes no batch, so a repeat that falls due while it runs goes in the same round. It leaves out the batches still out with the user, those exported since the latest import that counted (below), so a second export with no import between prints `Nothing to export: the N batches of round 1 are waiting on an import`. When every phase is complete it prints `Nothing to export: every phase is complete.` Each batch's record gets `round`, the round that first exported it.

`import` takes the model's name from the file's first line that is not blank, `MODEL: <name>`, and stores `<name>` as the labeller on every label and as the generator on every generator batch; `--labeller NAME` stores NAME instead. A file with neither is refused, and so is a file whose bytes an import read before (the message gives that import's date); an import that stopped halfway was never logged, so it can be run again. The file is split at every line that is `BATCH,<id>` once spaces and backticks are stripped from both ends. Each reply runs from its BATCH line to the next one, so prose, code fences and Windows line ends around the replies do no harm; text before the first BATCH line is ignored. Each reply goes through the same checks as `ingest`. A batch whose reply is in the file twice is tried from the last copy to the first, and the first copy that is stored wins. The summary gives, per batch, what was stored or why not, then the totals: stored, refused, refused by the chatbot, exported but absent from the file, and unknown ids.

A refused reply, a bare `REFUSED` line and a batch missing from the file all leave the batch open, and the next export holds it again. A batch refused at two imports, by a reply that failed its checks or by a `REFUSED` line, is abandoned by the next export, which says so, and its work goes in a new batch of that round. `REFUSED,<id>,<n>` names the item (its `<<<ITEM n>>>` number) or the cell (the n-th `CELL`) that the chatbot will not do: the import sets it aside, as `skip` does, and abandons the batch, so the next export re-batches the rest without it. A numbered line whose n is out of range or no number is reported, sets nothing aside and counts as a bare line; a `REFUSED` line for a batch that is not open is reported and changes nothing. A label batch whose labels an interrupted ingest or import stored already is reported with the advice to abandon it, which keeps its labels.

An import counts as its round coming back only if it names a batch that is out. One that names none, such as a second file for a round that came back already, or the wrong file, leaves the batches out where they are, and no refusal in it counts toward abandoning; its summary says so.

`data/imports/` keeps a byte copy of every imported file, and `data/rounds.jsonl` logs every export and import.

### api-run

`./bin/paste api-run --budget USD [--round K] [--workers N] [--only ID,ID]` sends each batch's paste, unchanged, as the one user message of its own request to `https://api.deepseek.com/chat/completions`: model `deepseek-flash`, `"thinking": {"type": "disabled"}`, temperature left at its default (1), `max_tokens` 4,096 for a label batch and 16,384 for a generator batch, 16 requests at a time. Each reply is checked with the import's own parsers; one the import would not store whole is sent once more in a fresh request, and both go in the file with the one the import would store the most of last, since the import tries the last first. A batch with no reply text after two tries gets a `REFUSED` line. Every reply is kept in the round's `api/` folder as it arrives, with its tokens and cost in `api/log.jsonl`, so a run that stops goes on where it left off without paying twice; `round-<k>-replies-api.md` is written once every batch is finished. `--only` sends just the named batches and writes no file (a smoke test).

Money: before each request the run reserves its worst case (every paste character a token, `max_tokens` out) and never lets spending plus reservations pass `--budget`. Prices are DeepSeek's (2026-12-01): per million tokens, $0.30 in (cache miss) and $1.20 out at peak, 01:00-04:00 and 06:00-10:00 UTC on weekdays, and half that at all other times. A whole run of three rounds costs about $1.15 off-peak. The key comes from `$DEEPSEEK_API_KEY` or the macOS Keychain item `chat-classifier-deepseek` (`security add-generic-password -a chat-classifier -s chat-classifier-deepseek -w KEY`), never a file. A fatal API error (bad key, no balance) stops the run and keeps what came back.

### The runner page (fallback)

`RUN.html` is one self-contained page: the round's batches as JSON, and `train/runner/core.mjs` (the logic) and `ui.js` (buttons, paste boxes, storage) inlined. It never shows a batch or a reply. "Copy next batch" puts the next batch on the clipboard and says how long it is and the line ChatGPT's message box should end with; the largest label batch goes first, to find out at once whether ChatGPT takes a paste that long. A reply pasted into the reply box is read the way the import reads it, and stored only under a batch in flight whose `BATCH,<id>` line it has; an empty paste, the batch itself, an old reply and a reply to two batches at once are refused. A reply with no `END,<n>` line yet is kept as a part, so a reply in several code blocks, or continued after `continue`, is joined, without its repeated BATCH line; code fence lines and text before the BATCH line are dropped. Two batches can be in flight, and each reply is filed under the batch it names; a part that names no batch goes to the one batch waiting for more, or the page asks which. A reply whose rows (or chats and SKIP lines, four versions a cell) do not match the batch, or its END count, goes back in the queue for one more try in a new chat, and both copies go in the file for the import to choose from. Drop throws away a cut-off reply, and after a batch's second try records `REFUSED,<id>` instead; Refused records `REFUSED,<id>` or `REFUSED,<id>,<n>`; Release frees a batch without using up a try. After a stored reply, a Drop or a Refused, the page puts the next batch on the clipboard itself. The state is kept in the browser's IndexedDB, so a reload or a closed tab loses nothing. "Download replies" saves the file as `round-<k>-replies-<done>-of-<total>.md`.

Tests: `node --test train/runner/` (pytest runs it when node is installed), and `test_rounds.py` runs an exported page's batches through `core.mjs` with good replies and imports the file.
### One batch at a time

`next` and `ingest` run the same work one batch at a time, through the clipboard:

1. `./bin/paste next --copy` makes the next batch and puts it on the clipboard.
2. In chatgpt.com, open a new temporary chat, pick Instant in the model menu, paste and send.
3. When the reply is finished, press the copy button on its code block. If the reply is split over several code blocks, copy the whole reply instead, with the copy button under it.
4. `./bin/paste ingest --labeller NAME` reads the clipboard, checks the reply and stores it.

Then again from 1. `./bin/paste status` shows each phase's progress, the open batches, what is set aside and the labeller's agreement with itself. `next` without `--copy` only saves the paste (`data/batches/<id>.txt`), `copy BATCH_ID` puts an open batch's paste back on the clipboard, `ingest --file PATH` reads a saved reply instead of the clipboard, and `next --phase NAME` makes a batch of another phase than the current one.

`ingest` stores the `--labeller` name on every label of the reply, and on a generator batch's record as `generator`; without `--labeller` it stores `chatgpt-instant`. A blank name is refused. With the exact model name on each label, a change of model in ChatGPT shows in the data.

After an ingest, and for each batch in an import's summary, `Back in the queue` lists the items that got no valid row and the cells missing a version; they come back in a later batch by themselves. An item or cell that fails twice on its own is set aside instead (`Set aside, not back in the queue`), so it cannot block its phase (below). `Errors in the reply` lists the lines that were not stored, and why. `Warnings` flag generated chats whose length is off the cell's, and versions whose closing [assistant] turn was dropped (a conversation ends with the user's last message); those chats are kept.

### Several open batches, and batch sizes

`train/config/batching.json` sets the batch sizes and how many batches can be open at once: `max_label_items` (40) and `max_paste_chars` (60,000) for a label paste, `gen_cells_per_batch` (8) for a generator paste, and `max_open_batches` (3). `next` reads it for every batch, so an edit counts from the next batch on, and `$CHATCLS_BATCHING` names another file. Every key must be there and no other, each a positive integer.

`next` makes a batch only while fewer than `max_open_batches` are open. An export leaves that limit aside, since a round holds every batch it can make, so after an export `next` refuses until enough of them close. Everything in an open batch is reserved: no other batch takes its items, repeats or cells. `ingest`, `copy`, `abandon` and `skip` work on any open batch by its id. A phase is complete, and the next one starts, only when its targets are met, no repeat is waiting and none of its batches is open. So when everything the current phase has left is in open batches, or is a repeat waiting for its gap, `next` refuses with `phase X has nothing to hand out until one of its open batches (...) closes` (`WaitForOpen`): ingest a reply, or abandon a batch, and run `next` again.

### When it refuses

A refusal is one line and exit code 1, and no label or chat is stored. `conda run` then adds a line of its own (`ERROR conda.cli.main_run ...`), which can be ignored.

| Message starts | Meaning | Do |
|---|---|---|
| `G0003, L0007, L0008 are open, and max_open_batches` | As many batches are open as `batching.json` allows. | Ingest a reply, or abandon a batch. |
| `phase label-train has nothing to hand out` | Everything the phase has left is in its open batches, or waits for its repeat gap. The next phase starts only after those batches close. | Ingest a reply to one of them, or abandon one. |
| `phase label-train has nothing to hand out until phase gen-train is complete` | `next --phase` named a label phase whose synthetic chats are still being written. | Run `next` without `--phase`, or export. |
| `the file has no MODEL: line` | `import` found no model name: the file's first line that is not blank must be `MODEL: <name>`. | Add the line, or pass `--labeller NAME`. |
| `... has no BATCH, line and no REFUSED, line` | `import` was given a file with no reply in it, likely the wrong file. | Check the file. |
| `... is not UTF-8 text` | The file of replies was saved in another encoding. | Save it as UTF-8. |
| `... was imported already, at` | `import` read these exact bytes before; a second import would count their refusals twice. | Nothing, if it is the same file. A new file of replies has other bytes. |
| `.../data/exports/round-2 exists` | `export` never overwrites a round's folder. | If an export stopped before it finished, remove the folder and export again. |
| `this is the prompt` | The clipboard still holds the paste. | Copy the reply's code block. |
| `the text is empty`, `no line starts with BATCH,` | The clipboard holds something else. | Copy the reply's whole code block. |
| `the labeller name is blank` | `--labeller` was given an empty name. | Pass the model's name. |
| `unknown batch` | The reply names a batch this `data/` never made, such as a smoke test. | Check the batch id. |
| `batch L0007 was abandoned` | A late reply to an abandoned batch, or `copy` of one. | Nothing: its items go in a later batch. |
| `batch L0007 was ingested` | This reply is stored already. | Nothing. |
| `L0007: rows stop at 12 of 20: the chatbot may have skipped an item` | The chatbot skipped an item and renumbered the rest, or left out the last rows, so no row can be trusted. | Paste the batch again, or abandon it. |
| `L0007: rows stop at 12 of 20 and there is no END line` | The reply was cut off, or it was split over several code blocks and only one was copied. | If the reply has several code blocks, copy the whole reply and ingest that. Otherwise paste the batch again, or abandon it. |
| `L0007: rows run past 20` | The chatbot labelled an item twice and renumbered the rest. | Paste the batch again, or abandon it. |
| `L0007: line 3 is numbered 0` | The chatbot numbered the items from 0, so a label may sit on the wrong item. | Paste the batch again, or abandon it. |
| `L0007: no line is a row of the form n,work,intent,topic` | The chatbot answered in another format (a table, tabs, semicolons, `1.` numbering) or not at all. The message quotes the first line after the `BATCH,` line. | Paste the batch again, or abandon it. |
| `L0007: the reply has no rows between its BATCH and END lines` | The chatbot wrote no rows. | Paste the batch again, or abandon it. |
| `L0007: no row in the reply is valid` | Every row has an error; the message names the first. No item takes a strike. | Paste the batch again, or abandon it. |
| `G0007: no cell in the reply is complete` | No cell came back with all four versions; the message names the first error. No cell takes a strike. | Paste the batch again, or abandon it. |
| `tr00012 was accepted in G0007`, `tr00012's chats are stored` | `skip` named a generator cell whose chats are stored. | Skip their items in a label batch instead. |
| `.../data/pools/real-test.jsonl hashes to` | A frozen pool's file changed after it was frozen: an editor or a sync tool touched it. | Find what changed it. To rebuild, delete both pools of the command that froze it (`real-*` for `wildchat`, `cells-*` for `cells`) and rerun that command; MANIFEST.json refuses a rebuild whose bytes differ. |
| `every phase is complete` | All four phases are done. | |

A refused reply leaves its batch open, and the next export holds it again. To paste it again by hand instead, `./bin/paste copy L0007` puts it back on the clipboard; paste it into a new chat and ingest the new reply.

`./bin/paste abandon L0007` gives up an open batch, for example when the chatbot refused it or cut the paste. Its items or cells go back in the queue, its id is never used again, and a later reply to it is refused. Other open batches stay open.

If `ingest` stops halfway (Ctrl-C, a crash) after storing a reply but before closing its batch, the batch stays open. For a label batch, abandon it: its stored labels stay, and a second ingest of the reply would be refused. For a generator batch, ingest the same reply again: that closes the batch without adding its chats twice. Abandoning it works too: a cell whose chats reached the pool counts as done and is never asked for again, and only the other cells come back.

`CHATCLS_DEBUG=1 ./bin/paste ...` shows a refusal's full traceback instead of one line.

### Items that keep failing

An item takes a strike when a reply leaves it without a valid row while the rest of the reply worked (the reply has its END line and a valid row for another item), or when it was alone in its batch. A cell takes one the same way when it comes back incomplete. A reply that breaks as a whole, cut off or refused, strikes nothing. Two strikes set the item or cell aside: no batch takes it again, an `all` target stops counting it, and a numeric target fills from the next items in the pool. A repeat that is set aside keeps its first label. `status` lists what is set aside, per pool; ids that had a first label before they were set aside hold back no target, so they are listed apart and left out of each pool's `(k set aside)`.

When the chatbot refuses a whole batch because of one item, its refusal names that item's `<<<ITEM n>>>` number. Set the item aside and abandon the batch; the next batch, or the next export, takes the rest of its work. In rounds, a line `REFUSED,<id>,<n>` in the file of replies does both at import.

```
./bin/paste skip L0007 12
./bin/paste abandon L0007
./bin/paste next --copy
```

`skip BATCH_ID N` takes N as the `<<<ITEM n>>>` number in a label batch, or the n-th `CELL` in a generator batch, and works on an open, abandoned or closed batch. A reply to an open batch then stores nothing for that item or cell. A cell whose chats are stored cannot be skipped; skip their items in a label batch instead. `./bin/paste unskip ID` puts an item or cell back in the queue, whether `skip` or two strikes set it aside; it then needs two new strikes to be set aside again. IDs are as `status` lists them.

Set-aside items are a selection on the frozen test samples, so the evaluation reports them per pool. It reads them with `workflow.set_aside()`, which joins the skips in `data/set_aside.jsonl` with the set-asides by two strikes, which live on the closed batch records; the file alone misses those.

### Phases and effort

`train/config/phases.json` lists four phases. `next` runs them in order, each starting when the one before is complete; an export takes work from all four at once. A label phase's `all` target over the synthetic chats is met only once the phase that writes them is complete, since until then more chats can come.

| Phase | What it does | Pastes |
|---|---|---|
| `gen-train` | the chatbot writes chats for the 400 training cells, 8 cells a paste, each cell once per platform: up to 1,600 chats in `synthetic-train` | 50 |
| `label-train` | labels 1,500 `real-train` items and every training chat, plus repeats | 57 |
| `gen-test` | writes chats for the 1,000 test cells with the test prompt's wording: up to 4,000 chats in `synthetic-test` | 125 |
| `label-test` | labels 2,500 `real-test` items and every test chat, plus repeats | 118 |

The pastes are counted at the sizes in `batching.json`, in a run on copies of the frozen pools with every reply good: 175 generator pastes and 175 label pastes, where the design's Effort section estimated 275 and 350 at its smaller sizes. Refused and missing replies add pastes, and the first 300 labels may move the label counts either way. The model plan's sizing sets the `label-test` targets. A label paste holds at most 60 items and 120,000 characters: about 57 WildChat items on average, or 60 synthetic ones. A label batch takes the pool with the most items left against its target. A batch over a synthetic pool holds at most one version of any cell, repeats included, with the four platforms mixed, so the labeller never reads one need in several versions side by side; near the end of the pool these batches get smaller. About 5% of the labelled items (the first 5% of each pool by sha256 of the id) get a second label in a later batch, at a random place in the paste. A repeat is due only once its first label is stored, so in rounds it comes in the round after its first label. While its pool's target is not met it also waits 3 batches after the first label; once the target is met, its pool's remaining repeats are fetched without that gap, so a round can hold batches made only of repeats. From 30 repeat pairs on, `status` shows Cohen's kappa of the two labels over all pairs and over the latest 50, where a drop means the labeller drifts.

### Where the data is

Everything the loop writes stays in `data/`, which git ignores except `data/MANIFEST.json`.

| Path | What |
|---|---|
| `data/pools/` | the frozen pools (`real-*`, `cells-*`) and the generated chats (`synthetic-*`, append-only) |
| `data/batches/<id>.txt`, `<id>.json` | each paste, and its record: items or cells, repeats, template and its sha256, times, the round that first exported it, the ids its reply struck, and for a generator batch the cells it accepted, its SKIP lines and the generator's name |
| `data/replies/<id>.txt` | each raw reply; one that was refused and pasted again is kept as `<id>.replaced-<k>.txt` |
| `data/labels.jsonl` | one line per label: item, batch, position, work (collected, not used), intent, topic and its group, labeller (`<name>` from an imported file's MODEL line, or the `--labeller` name), repeat or not |
| `data/set_aside.jsonl` | one line per `skip` or `unskip`; the latest line for an item or cell is the one that counts. Read set-asides with `workflow.set_aside()`, not from this file alone |
| `data/exports/round-<k>/` | each round's folder, as `export` wrote it |
| `data/imports/<UTC timestamp>-<name>` | a byte copy of each imported file |
| `data/rounds.jsonl` | one line per export (round, folder, batch ids, batches abandoned) and per import (labeller, and the batches stored, refused, refused by the chatbot, set aside by a numbered REFUSED line, absent and unknown), in the order they ran |

## Training and evaluation

`./bin/paste model-train --version N` fits the classifier on `real-train` and `synthetic-train`. It scores potion-base-2M, -4M and -8M on a dev split, picks the one with the best mean dev kappa (a smaller base within 0.01 of it wins), refits on train plus dev, and writes `data/models/v<N>-<base>.bin` (gitignored; released weights will go under `model/`). It prints the split, each base's dev kappa, C and file size, the pick, the learning curve and the last doubling's gain. A second file of the same version with other bytes is refused, since a model changes only with its version.

`./bin/paste model-eval data/models/v<N>-<base>.bin [--boot 2000]` scores that file on `real-test` and `synthetic-test` against the design doc's bar, prints the verdict, and writes `reports/v<N>/report.md`, `metrics.json` and `confusion.json`.

v1 (potion-base-8M, 2026-12-01) fails the bar on intent kappa, the real-test share errors and the synthetic-test platform gaps: `reports/v1/report.md`, with model-train's printout in `reports/v1/train.txt`.

## v3

v3 gives each message one of five main labels, in decision order (social_other, make_change, navigational, fact_lookup, explanation_advice), and a Commercial flag. DeepSeek flash and Claude Haiku 5.5 vote on every message, Claude Sonnet 5.5 decides where they split, and Claude Opus 5.5 checks samples. Three candidate models train on the votes, and one is picked on dev under speed budgets measured in Chrome. Design: `docs/superpowers/specs/2026-12-02-classifier-v3-design.md`. Plan: `docs/superpowers/plans/2026-12-02-classifier-v3.md`.

Result (2026-12-03): the pick, candidate B (BERT-Mini, 8-bit, 11.7 MB, 90 ms per message at 160 tokens in throttled Chrome), fails the bar on rule 1, with a kappa with Opus of 0.861 where 0.881 is needed, and holds rule 2: the worst end of a WildChat share error's 90% interval is +1.8 points, against ±3. It stays out of the extension until the team has looked at why: `reports/v3/report.md`, and the design's "Result" section.

The commands, from the repo root, in the order they ran. Each paid one names its budget line, whose cap is in `train/config/v3_budget.json`; `--budget` caps the run within the line.

| Step | Command | Writes |
|---|---|---|
| Pools | `./bin/paste v3-pools [--freeze]` | the WildChat and search-query pools, train and test; dev is the part of each training pool chosen by each unit's hash |
| Synthetic chats | `./bin/paste v3-cells --split train\|test [--n N]`, then `./bin/paste v3-gen --split train\|test --budget USD`, then `--freeze` (`--partial` if a paste is unfinished: its missing cells never join the pool) | the cells and chats, in `data/` |
| Pilot | `./bin/paste v3-pilot --voter deepseek\|haiku\|sonnet --budget USD [--round N]`, `./bin/paste v3-check --set 1 --budget USD [--round N]`, `./bin/paste v3-pilot-report [--round N]` | `reports/v3/pilot.md` and `.json`, `pilot2.md` and `.json` |
| Votes | `./bin/paste v3-vote --voter deepseek\|haiku --budget USD`, then `--voter sonnet` | `data/v3/jobs/vote-*` |
| Opus's test check | `./bin/paste v3-check --set 2 --budget USD` | `data/v3/jobs/check2-opus` |
| Status and spend | `./bin/paste v3-status`, `./bin/paste v3-spend --write` | `reports/v3/spend.json` |
| Train | `./bin/paste v3-train --candidate A\|B\|C` | `data/models/v3-candidate-<X>.bin` and `.json`; Run 3 saved the printout as `reports/v3/train.txt` |
| Speed | `./bin/paste v3-bench --self-check`, then `./bin/paste v3-bench` | `reports/v3/bench.json` |
| Pick | `./bin/paste v3-pick` | `reports/v3/pick.json` |
| Evaluate | `./bin/paste v3-eval data/models/v3-candidate-<X>.bin --others` | `reports/v3/report.md`, `metrics.json`, `confusion.json` |

DeepSeek jobs do not run in DeepSeek's peak hours unless given `--peak-ok`. `v3-train`, `v3-bench`, `v3-pick` and `v3-eval` refuse while a vote job (and, for `v3-eval`, Opus's test check) still has a batch out or a test or dev paste unfinished. Once `metrics.json` records v3, training, the bench and the pick refuse to change it.

## v3 test site

A page where the team types a message and sees how v3's pick, candidate B, labels it. The page is only a text box, a Classify button (Ctrl or Cmd+Enter also sends) and the labels: each main label's probability, highest first with the top one highlighted, then the Commercial flag's probability of yes. A short chat works too, each turn on its own line after `user:` or `assistant:`, with the user's turn last. It labels with the code v3's evaluation ran, and the server refuses to start unless `model/v3-candidate-B.bin` is the file v3's record names (`reports/v3/metrics.json`). Nothing typed is kept: the text is labelled and dropped, and no request body is logged or stored. Participants' chats must not be pasted. Design: `docs/superpowers/specs/2026-12-03-v3-test-site-design.md`.

To run it locally, from the repo root:

```
cd train && conda run --no-capture-output -n chat-classifier uvicorn chatcls.v3.site_app:app --port 8000
```

then open http://127.0.0.1:8000. Without `--no-capture-output`, `conda run` shows none of the server's log while it runs, not even its address.

On Render, `render.yaml` describes one free web service. To create it, in Render: New, then Blueprint, pick the repository `AI-Extension-Study/chat-classifier` and the branch `main`. Render's GitHub access must include that repository. The build installs `web/requirements.txt` alone, under Python 3.12 from `.python-version`, and the start command is `uvicorn chatcls.v3.site_app:app --app-dir train --host 0.0.0.0 --port $PORT`. The free tier sleeps after 15 minutes without traffic, and the first request after that takes about a minute while it wakes. Anyone with the link can use the page.

`POST /label` takes `{"text": "..."}` and answers with the labels; 400 with a message for a chat it refuses (empty, over 20,000 characters, a last turn that is not the user's, or a broken character such as half of an emoji) or for a body that is not such JSON; and 413 for a body over 200,000 bytes.

The page's browser check is skipped unless asked for. It uses this repo's Playwright (`npm install` in `train/bench` once) and the installed Chrome: `cd train && CHATCLS_PLAYWRIGHT="$PWD/bench/package.json" conda run -n chat-classifier python -m pytest -q tests/test_v3_site_app.py -k browser`.
