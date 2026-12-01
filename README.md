# chat-classifier

A small classifier that runs in a study participant's browser and labels each user message of a chat with three category sets from Chatterji et al. (2025), "How People Use ChatGPT" (NBER w34255): work or not, Asking/Doing/Expressing, and the paper's 7 topic groups. Only the labels leave the browser. It exists to show which chatbot the AI-Extension study's participants use for which kinds of task.

Status: building the labelling pipeline (issue #1). Design: `docs/superpowers/specs/2026-11-30-chat-classifier-design.md`. Plan: `docs/superpowers/plans/2026-11-30-labelling-pipeline.md`.

Credits: real chats come from WildChat-1M (Zhao et al. 2024, `allenai/WildChat-1M`, ODC-BY). The labelling prompts are Appendix A of Chatterji et al. (2025), used verbatim.

## The paste loop

Every label and every synthetic chat comes from ChatGPT in its "medium" mode, pasted by hand, one new temporary chat per batch. Never the team's Claude accounts, never an API. `./bin/paste` runs the loop.

### One-time setup

1. The env: `conda env create -f train/environment.yml` (env `chat-classifier`).
2. The real pools: `cd train && conda run -n chat-classifier python -m chatcls wildchat`. It downloads WildChat-1M (3.4 GB) into `data/external/` and freezes `real-test` (4,000 items) and `real-train` (3,000).
3. The length quantiles: `train/config/platform_lengths.json` is committed. It comes from the home's `scripts/classifier/length_quantiles.py`, run from the AI-Extension home over the nightly exports: `conda run -n claude-tools python -I scripts/classifier/length_quantiles.py --out classifier/chat-classifier/train/config/platform_lengths.json`. It only matters before step 4.
4. The cells: `cd train && conda run -n chat-classifier python -m chatcls cells` freezes `cells-train` (400) and `cells-test` (1,000).

A frozen pool is never rewritten; `data/MANIFEST.json` records its sha256, and every read checks it.

### The loop

1. `./bin/paste next --copy` makes the next batch and puts it on the clipboard.
2. In ChatGPT, open a new temporary chat in "medium" mode (custom instructions off), paste and send.
3. When the reply is finished, press the copy button on its code block. If ChatGPT split the reply over several code blocks, copy the whole reply instead, with the copy button under it.
4. `./bin/paste ingest` reads the clipboard, checks the reply and stores it.

Then again from 1. `./bin/paste status` shows each phase's progress, the open batch, what is set aside and the labeller's agreement with itself. `next` without `--copy` only saves the paste (`data/batches/<id>.txt`), `ingest --file PATH` reads a saved reply instead of the clipboard, and `next --phase NAME` makes a batch of another phase than the current one.

Every label is recorded as `chatgpt-medium`. If ChatGPT's model menu changes, note the date: `labelled_at` then tells which labels came before it.

After an ingest, `Back in the queue` lists the items that got no valid row and the cells missing a version; they come back in a later batch by themselves. An item or cell that fails twice on its own is set aside instead (`Set aside, not back in the queue`), so it cannot block its phase (below). `Errors in the reply` lists the lines that were not stored, and why. `Length warnings` flag generated chats whose length is off the cell's; those chats are kept.

### When it refuses

A refusal is one line and exit code 1, and no label or chat is stored. `conda run` then adds a line of its own (`ERROR conda.cli.main_run ...`), which can be ignored.

| Message starts | Meaning | Do |
|---|---|---|
| `batch L0007 is open` | The last batch is neither ingested nor abandoned. | Ingest its reply, or abandon it. |
| `this is the prompt` | The clipboard still holds the paste. | Copy the reply's code block. |
| `the text is empty`, `no line starts with BATCH,` | The clipboard holds something else. | Copy the reply's whole code block. |
| `unknown batch` | The reply names a batch this `data/` never made, such as a smoke test. | Check the batch id. |
| `batch L0007 was abandoned` | A late reply to an abandoned batch. | Nothing: its items are in a later batch. |
| `batch L0007 was ingested` | This reply is stored already. | Nothing. |
| `L0007: rows stop at 12 of 20: ChatGPT may have skipped an item` | ChatGPT skipped an item and renumbered the rest, or left out the last rows, so no row can be trusted. | Paste the batch again, or abandon it. |
| `L0007: rows stop at 12 of 20 and there is no END line` | The reply was cut off, or ChatGPT split it over several code blocks and only one was copied. | If the reply has several code blocks, copy the whole reply and ingest that. Otherwise paste the batch again, or abandon it. |
| `L0007: rows run past 20` | ChatGPT labelled an item twice and renumbered the rest. | Paste the batch again, or abandon it. |
| `L0007: line 3 is numbered 0` | ChatGPT numbered the items from 0, so a label may sit on the wrong item. | Paste the batch again, or abandon it. |
| `L0007: no line is a row of the form n,work,intent,topic` | ChatGPT answered in another format (a table, tabs, semicolons, `1.` numbering) or not at all. The message quotes the first line after the `BATCH,` line. | Paste the batch again, or abandon it. |
| `L0007: the reply has no rows between its BATCH and END lines` | ChatGPT wrote no rows. | Paste the batch again, or abandon it. |
| `L0007: no row in the reply is valid` | Every row has an error; the message names the first. No item takes a strike. | Paste the batch again, or abandon it. |
| `G0007: no cell in the reply is complete` | No cell came back with all four versions; the message names the first error. No cell takes a strike. | Paste the batch again, or abandon it. |
| `.../data/pools/real-test.jsonl hashes to` | A frozen pool's file changed after it was frozen: an editor or a sync tool touched it. | Find what changed it. To rebuild, delete both pools of the command that froze it (`real-*` for `wildchat`, `cells-*` for `cells`) and rerun that command; MANIFEST.json refuses a rebuild whose bytes differ. |
| `every phase is complete` | All four phases are done. | |

A refused reply leaves its batch open. To paste the batch again, put it on the clipboard (`LANG=en_US.UTF-8 pbcopy < data/batches/L0007.txt`), paste it into a new temporary chat and ingest the new reply.

`./bin/paste abandon L0007` gives up an open batch, for example when ChatGPT refused it or cut the paste. Its items or cells go back in the queue, its id is never used again, and a later reply to it is refused.

If `ingest` stops halfway (Ctrl-C, a crash) after storing a reply but before closing its batch, the batch stays open. For a label batch, abandon it: its stored labels stay, and a second ingest of the reply would be refused. For a generator batch, ingest the same reply again: that closes the batch without adding its chats twice. Abandoning it works too, but the next batch then asks for the same cells again, and the pool keeps the chats that reached it first.

`CHATCLS_DEBUG=1 ./bin/paste ...` shows a refusal's full traceback instead of one line.

### Items that keep failing

An item takes a strike when a reply leaves it without a valid row while the rest of the reply worked (the reply has its END line and stored another label), or when it was alone in its batch. A cell takes one the same way when it comes back incomplete. A reply that breaks as a whole, cut off or refused, strikes nothing. Two strikes set the item or cell aside: no batch takes it again, an `all` target stops counting it, and a numeric target fills from the next items in the pool. A repeat that is set aside keeps its first label. `status` lists what is set aside, per pool.

When ChatGPT refuses a whole batch because of one item, its refusal names that item's `<<<ITEM n>>>` number. Set the item aside, abandon the batch, and make the next one:

```
./bin/paste skip L0007 12
./bin/paste abandon L0007
./bin/paste next --copy
```

`skip BATCH_ID N` takes N as the `<<<ITEM n>>>` number in a label batch, or the n-th `CELL` in a generator batch, and works on an open, abandoned or closed batch. `./bin/paste unskip ID` puts an item or cell back in the queue, whether `skip` or two strikes set it aside; it then needs two new strikes to be set aside again. IDs are as `status` lists them. Set-aside items are a selection on the frozen test samples, so the evaluation reports them per pool.

### Phases and effort

`train/config/phases.json` runs four phases in order; each starts when the one before is complete.

| Phase | What it does | Pastes, roughly |
|---|---|---|
| `gen-train` | ChatGPT writes chats for the 400 training cells, 5 cells a paste, each cell once per platform: up to 1,600 chats in `synthetic-train` | 80 |
| `label-train` | labels 1,500 `real-train` items and every training chat, plus repeats | 120 |
| `gen-test` | writes chats for the 1,000 test cells with the test prompt's wording: up to 4,000 chats in `synthetic-test` | 200 |
| `label-test` | labels 2,500 `real-test` items and every test chat, plus repeats | 235 |

That is about 280 generator pastes and 350 label pastes, as in the design's Effort section; the first 300 labels may move the label counts either way, and the model plan's sizing sets the `label-test` targets. A label paste holds at most 40 items and 60,000 characters: about 20 WildChat items or 40 synthetic ones. A label batch takes the pool with the most items left against its target. A batch over a synthetic pool holds at most one version of any cell, repeats included, with the four platforms mixed, so the labeller never reads one need in several versions side by side; near the end of the pool these batches get smaller. About 5% of the labelled items (the first 5% of each pool by sha256 of the id) get a second label, at least 3 batches after the first, at a random place in the paste; once a pool has met its target, its remaining repeats all come in its next batch. From 30 repeat pairs on, `status` shows Cohen's kappa of the two labels over all pairs and over the latest 50, where a drop means the labeller drifts.

### Where the data is

Everything the loop writes stays in `data/`, which git ignores except `data/MANIFEST.json`.

| Path | What |
|---|---|
| `data/pools/` | the frozen pools (`real-*`, `cells-*`) and the generated chats (`synthetic-*`, append-only) |
| `data/batches/<id>.txt`, `<id>.json` | each paste, and its record: items or cells, repeats, template and its sha256, times, the ids its reply struck, and for a generator batch the cells it accepted and its SKIP lines |
| `data/replies/<id>.txt` | each raw reply; one that was refused and pasted again is kept as `<id>.replaced-<k>.txt` |
| `data/labels.jsonl` | one line per label: item, batch, position, work, intent, topic and its group, labeller `chatgpt-medium`, repeat or not |
| `data/set_aside.jsonl` | one line per `skip` or `unskip`; the latest line for an item or cell is the one that counts |
