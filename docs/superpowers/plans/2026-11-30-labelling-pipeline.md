# Labelling Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the tools that turn WildChat chats and ChatGPT-written synthetic chats into labelled items through pasted ChatGPT batches, checking every reply before anything is stored.

**Architecture:** A Python package `chatcls` under `train/` freezes item pools (real WildChat chats, synthetic cells), renders paste-ready batches from the pinned prompt templates, parses ChatGPT's replies strictly, and stores labels and generated chats as JSONL under the gitignored `data/`. A two-command loop (`./bin/paste next`, `./bin/paste ingest`) walks the user through four phases. A home script turns the study's exports into per-platform length quantiles, the only thing from the exports that enters this repo.

**Tech Stack:** Python 3.12 in conda env `chat-classifier` (numpy, pandas, pyarrow, huggingface_hub, pytest); macOS `pbcopy`/`pbpaste`; the home script runs in `claude-tools`.

**Spec:** `docs/superpowers/specs/2026-11-30-chat-classifier-design.md`. This plan covers its Labeller and Data sections. The model, the evaluation and the TypeScript package get their own plans: the model plan once about 1,000 training labels exist, the package plan once the base model (and so the tokenizer) is chosen.

**Order of work, a reading of the spec:** the spec says test sets are "labelled and frozen before any training". This plan freezes the test pools (which chats, which cells) before anything is trained, but labels the training items first, so a pilot model in the next plan can measure the model-vs-label disagreement rate that sizes the test sets. Test items never reach training or model choice.

## Global Constraints

The Labeller and generator line below, and the Batches line's sizes and one open batch, were superseded on 2026-11-30, and again on 2026-12-01 (ChatGPT Instant, run by a Claude Code session with Claude in Chrome): see "Labeller change (user, 2026-11-30)", "Rounds" and "Labeller change 2 (user, 2026-12-01)" in the design doc's Labeller section.

- IRB: no participant data in this repo. Nothing under `train/` reads the home's `data/raw/`. The only bridge is `train/config/platform_lengths.json`: quantiles only (superseded: the file also holds per-platform participant and chat counts and the pull folder names, user 2026-11-30), written by the home script `scripts/classifier/length_quantiles.py`.
- Labeller and generator: ChatGPT "medium" mode, a new temporary chat per batch, recorded as `labeller = "chatgpt-medium"`. Never the team's Claude accounts, never an API (user, 2026-11-30).
- Prompts are pinned by sha256: `taxonomy/label-batch-prompt.txt` = `5798d8d91e88ae090986d80aad3a73f287ac5b5f89dbd417080612a3fb5cd3c3`, `taxonomy/generate-batch-prompt.txt` = `339078a5f9ec269379485b572d7c63d34a93a0cc31fc65f4ccc1e206e6ae5984`. Placeholders: `{{BATCH_ID}}`, `{{ITEMS}}` (label), `{{CELLS}}` (generator).
- Rendering an item: the target is the last user turn; at most 10 turns before it; user turns cut at 5,000 characters, assistant turns at 1,500; a cut turn ends with ` (truncated)`; `<<<` inside any text becomes `<<`.
- Batches: a label batch holds at most 40 items and 60,000 characters of paste (the spec said about 40,000; raised so a WildChat paste holds about 20 items, and checked in Task 8); a generator batch holds 5 cells; one open batch at a time.
- Labels: work `1` → `work`, `0` → `non_work`; intent `asking`, `doing`, `expressing`; topic one of the 24 Appendix A.3 names, mapped to 7 groups by Table 3. Values match after trimming and lowercasing; anything else is rejected, never coerced.
- Platforms: `chatgpt`, `gemini`, `claude`, `ai_mode`. The exports' `google-ai-mode` maps to `ai_mode`.
- Repeats: 5% of each label pool (the first 5% by sha256 of `item_id`) are labelled a second time, at least 3 batches after their first label.
- WildChat: `allenai/WildChat-1M`, revision `7d6490e462285cf85d91eabea0f9a954fbddcd1f` (ODC-BY, not gated, 837,989 conversations in 14 parquet files, 3.4 GB). Rows with `language == "English"`, `country == "United States"`, `toxic` false. One random non-empty user turn per conversation.
- Pools: `real-test` 4,000 items, `real-train` 3,000 items, `cells-test` 1,000 cells, `cells-train` 400 cells. A frozen pool file is never rewritten.
- Data: everything under `data/` is gitignored except `data/MANIFEST.json` (sources, revisions, sha256 of each frozen pool).
- Commands: Python runs as `conda run -n chat-classifier python ...` from `train/`. Tests: `cd train && conda run -n chat-classifier python -m pytest -q`.
- Git: ask the user before every commit (home rule 2); no Claude attribution (home rule 1). Docs follow the home writing rules: plain, no em dashes.

## Review Focus

1. A ChatGPT reply wrapped in prose or ``` fences, with CRLF line ends, trailing spaces or capitalised labels: rows still parse, and a value outside the vocabulary is rejected for that row. Test: `test_tolerates_fences_prose_crlf_case` (Task 2), `test_gen_tolerates_noise` (Task 6).
2. The wrong text ingested: a reply from another batch, the same reply twice, or the clipboard still holding the prompt. Each is refused with a message naming the problem, and nothing is written. Tests: `test_rejects_wrong_batch`, `test_prompt_instead_of_reply` (Task 2); `test_ingest_twice_refused`, `test_unknown_batch_refused` (Task 7).
3. A partial reply (missing rows, a generator cell with three of its four versions): good rows are kept, the rest go back into the queue, and no cell is half-stored. Tests: `test_missing_and_bad_rows` (Task 2), `test_incomplete_cell_dropped` (Task 6), `test_partial_reply_requeues` (Task 7).
4. WildChat's templated prompts (the same "prompt generator for Midjourney" text thousands of times), one heavy user flooding a pool, or one user in both train and test. Dedupe by template key, at most 2 items per `hashed_ip` per pool, no `hashed_ip` in two pools. Tests: `test_template_dedupe`, `test_ip_cap_and_split` (Task 4).
5. One item larger than the paste cap: it goes into a batch alone instead of stalling the queue. Test: `test_oversized_item_goes_alone` (Task 2).

## File Map

This repo (`classifier/chat-classifier`):

| Path | Responsibility |
|---|---|
| `.gitignore`, `README.md`, `CLAUDE.md` | repo rules; the paste guide (README) |
| `bin/paste` | wrapper: `./bin/paste next / ingest / status / abandon` |
| `taxonomy/` | prompts and smoke tests (exist); new: `generate-batch-prompt.test.txt`, `README.md` |
| `train/environment.yml`, `train/pyproject.toml` | env and pytest config |
| `train/chatcls/taxonomy.py` | label sets, Table 3 mapping, pinned prompt loading |
| `train/chatcls/items.py` | `Turn`, `Item`, JSONL I/O, `render_item` |
| `train/chatcls/label_batches.py` | label batch builder and reply parser |
| `train/chatcls/store.py` | data directory, pools, labels, batches, replies, manifest, repeats |
| `train/chatcls/stats.py` | `cohen_kappa` |
| `train/chatcls/wildchat.py` | download, filter, sample, split |
| `train/chatcls/cells.py` | synthetic cells and generator batch builder |
| `train/chatcls/gen_replies.py` | generator reply parser, chats to items |
| `train/chatcls/workflow.py`, `cli.py`, `__main__.py` | phases, the paste loop, the CLI |
| `train/config/phases.json`, `cell_values.json`, `platform_lengths.json` | loop phases; cell value lists; length quantiles (written by the home script) |
| `train/tests/` | tests and fixtures |

Home repo: `scripts/classifier/length_quantiles.py` and `scripts/classifier/test_length_quantiles.py`; one paragraph in `docs/repos/chat-classifier.md`.

---

### Task 0: Issue, first commit, branch

**Files:**
- Create: `.gitignore`, `README.md`, `CLAUDE.md`

- [ ] **Step 1: Show the user the issue draft and open it only after a yes**

Title: `Labelling pipeline: WildChat sample, synthetic chats and pasted ChatGPT batches`

Body:

```
The design (docs/superpowers/specs/2026-11-30-chat-classifier-design.md) labels chats by pasting batches into ChatGPT. This builds the tools for that: frozen pools of WildChat and synthetic chats, paste-ready batches, a strict checker for every reply, and a two-command loop (`./bin/paste next`, `./bin/paste ingest`).

Done when:
- real-test (4,000) and real-train (3,000) WildChat pools and the 400 + 1,000 synthetic cells are frozen, with hashes in data/MANIFEST.json;
- per-platform length quantiles come from the study's exports (home script; quantiles only; superseded: the file also holds per-platform participant and chat counts and the pull folder names, user 2026-11-30);
- one generator batch and one label batch have gone through ChatGPT and been ingested;
- the test suite passes.

Plan: docs/superpowers/plans/2026-11-30-labelling-pipeline.md
```

Run after the yes: `gh issue create -R AI-Extension-Study/chat-classifier --title "<title>" --body-file <file>`. Record the issue number.

- [ ] **Step 2: Write `.gitignore`**

```
/data/*
!/data/MANIFEST.json
__pycache__/
.pytest_cache/
node_modules/
.DS_Store
```

- [ ] **Step 3: Write `README.md` (stub) and `CLAUDE.md`**

README: three sentences on what the repo is, a pointer to the design doc, credits (WildChat, Zhao et al. 2024, ODC-BY; the prompts are Appendix A of Chatterji et al. 2025, NBER w34255). The paste guide is added in Task 7.

`CLAUDE.md` states, one line each:
- no participant data; nothing here reads the home's `data/raw/`, and the only bridge is `train/config/platform_lengths.json` (quantiles);
- never label or generate with the team's Claude accounts or an API; ChatGPT "medium" by paste (user, 2026-11-30);
- the env (`chat-classifier`) and the test command;
- frozen pools are never rewritten, and test pools never feed training or model choice;
- prompt files are pinned by hash, so changing one means a new pin and a line in the design doc;
- ask before every commit; no Claude attribution.

- [ ] **Step 4: First commit on `main` (ask the user first)**

```bash
git add .gitignore README.md CLAUDE.md docs taxonomy
git commit -m "Add the classifier design, the labelling plan and the paste-in prompts"
git push -u origin main
git switch -c labelling-pipeline
```

---

### Task 1: Environment and taxonomy

**Files:**
- Create: `train/environment.yml`, `train/pyproject.toml`, `train/chatcls/__init__.py`, `train/chatcls/taxonomy.py`
- Test: `train/tests/test_taxonomy.py`

**Interfaces:**
- Produces: `REPO_ROOT: Path` (the repo root); `WORK_CODES = {"1": "work", "0": "non_work"}`; `INTENTS = ("asking", "doing", "expressing")`; `TOPIC_CATEGORIES: tuple[str, ...]` (24, in the order Appendix A.3 lists them); `TOPIC_GROUPS = ("writing", "practical_guidance", "technical_help", "multimedia", "seeking_information", "self_expression", "other_unknown")`; `GROUP_OF: dict[str, str]`; `PLATFORMS = ("chatgpt", "gemini", "claude", "ai_mode")`; `PROMPT_OPENINGS = ("I need you to label", "I need realistic example conversations")`; `PINNED: dict[str, str]` (file name to sha256); `class PromptChanged(Exception)`; `load_prompt(name: str, root: Path = REPO_ROOT) -> str`.

- [ ] **Step 1: Create the env**

`train/environment.yml`:

```yaml
name: chat-classifier
channels: [conda-forge]
dependencies:
  - python=3.12
  - numpy
  - pandas
  - pyarrow
  - pytest
  - huggingface_hub
```

Run: `conda env create -f train/environment.yml && conda run -n chat-classifier python -c "import numpy, pandas, pyarrow, huggingface_hub, pytest; print('ok')"`
Expected: `ok`

`train/pyproject.toml` holds only `[tool.pytest.ini_options]` with `pythonpath = ["."]` and `testpaths = ["tests"]`.

- [ ] **Step 2: Write the failing tests**

```python
import hashlib, re, shutil
import pytest
from chatcls import taxonomy as t

def test_every_category_maps_to_one_group():
    assert len(t.TOPIC_CATEGORIES) == 24 and sorted(t.GROUP_OF) == sorted(t.TOPIC_CATEGORIES)
    assert set(t.GROUP_OF.values()) == set(t.TOPIC_GROUPS)

def test_group_sizes_match_table_3():
    sizes = {g: list(t.GROUP_OF.values()).count(g) for g in t.TOPIC_GROUPS}
    assert sizes == {"writing": 5, "practical_guidance": 4, "technical_help": 3, "multimedia": 3,
                     "seeking_information": 3, "self_expression": 3, "other_unknown": 3}

def test_table_3_spot_checks():
    g = t.GROUP_OF
    assert g["translation"] == "writing" and g["creative_ideation"] == "practical_guidance"
    assert g["data_analysis"] == "technical_help" and g["cooking_and_recipes"] == "seeking_information"
    assert g["games_and_role_play"] == "self_expression" and g["asking_about_the_model"] == "other_unknown"
    assert g["generate_or_retrieve_other_media"] == "multimedia"

def test_categories_match_the_label_prompt():
    names = re.findall(r"^- \*\*([a-z_]+)\*\*:", t.load_prompt("label-batch-prompt.txt"), re.M)
    assert tuple(names) == t.TOPIC_CATEGORIES

def test_prompt_pins():
    for name, digest in [("label-batch-prompt.txt", "5798d8d91e88ae090986d80aad3a73f287ac5b5f89dbd417080612a3fb5cd3c3"),
                         ("generate-batch-prompt.txt", "339078a5f9ec269379485b572d7c63d34a93a0cc31fc65f4ccc1e206e6ae5984")]:
        assert hashlib.sha256((t.REPO_ROOT / "taxonomy" / name).read_bytes()).hexdigest() == digest

def test_changed_prompt_is_refused(tmp_path):
    shutil.copytree(t.REPO_ROOT / "taxonomy", tmp_path / "taxonomy")
    with open(tmp_path / "taxonomy" / "label-batch-prompt.txt", "a") as f:
        f.write(" ")
    with pytest.raises(t.PromptChanged):
        t.load_prompt("label-batch-prompt.txt", root=tmp_path)
```

- [ ] **Step 2b: Run to see them fail**

Run: `cd train && conda run -n chat-classifier python -m pytest tests/test_taxonomy.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'chatcls'`

- [ ] **Step 3: Implement `train/chatcls/taxonomy.py`**

Table 3 is spec data, so here it is in full:

- writing: edit_or_critique_provided_text, personal_writing_or_communication, translation, argument_or_summary_generation, write_fiction
- practical_guidance: how_to_advice, tutoring_or_teaching, creative_ideation, health_fitness_beauty_or_self_care
- technical_help: mathematical_calculation, data_analysis, computer_programming
- multimedia: create_an_image, analyze_an_image, generate_or_retrieve_other_media
- seeking_information: specific_info, purchasable_products, cooking_and_recipes
- self_expression: greetings_and_chitchat, relationships_and_personal_reflection, games_and_role_play
- other_unknown: asking_about_the_model, other, unclear

`load_prompt` reads `root / "taxonomy" / name`, compares its sha256 with `PINNED[name]` and raises `PromptChanged` on a mismatch or an unpinned name.

- [ ] **Step 4: Run the tests**

Run: `cd train && conda run -n chat-classifier python -m pytest tests/test_taxonomy.py -q`
Expected: `6 passed`

- [ ] **Step 5: Commit (ask first)**: `git add train && git commit -m "Add the env and the label taxonomy with pinned prompts"`

---

### Task 2: Items, rendering and label batches

**Files:**
- Create: `train/chatcls/items.py`, `train/chatcls/label_batches.py`, `train/tests/fixtures/smoke_items.jsonl`
- Test: `train/tests/test_items.py`, `train/tests/test_label_batches.py`

**Interfaces:**
- Consumes: `taxonomy.WORK_CODES`, `INTENTS`, `TOPIC_CATEGORIES`, `PROMPT_OPENINGS`, `load_prompt`.
- Produces:
  - `items.py`: frozen dataclasses `Turn(role: str, text: str)` and `Item(item_id: str, source: str, platform: str, turns: tuple[Turn, ...], intended: dict | None = None, meta: dict | None = None)`; `item_to_dict(item: Item) -> dict`; `item_from_dict(d: dict) -> Item`; `write_items(path: Path, items: Iterable[Item]) -> None` (JSONL, one item per line, UTF-8); `read_items(path: Path) -> list[Item]`; `render_item(n: int, item: Item) -> str`; `MAX_CONTEXT_TURNS = 10`, `USER_CUT = 5000`, `ASSISTANT_CUT = 1500`.
  - `label_batches.py`: `MAX_LABEL_ITEMS = 40`, `MAX_PASTE_CHARS = 60_000`; `build_label_batch(batch_id: str, items: Sequence[Item], template: str, max_items: int = MAX_LABEL_ITEMS, max_chars: int = MAX_PASTE_CHARS) -> tuple[str, list[str]]` (paste text, included item ids in order); `find_batch_id(text: str) -> str | None`; dataclasses `LabelRow(n: int, work: str, intent: str, topic: str)` and `LabelReply(batch_id: str | None, rows: dict[int, LabelRow], errors: list[str], fatal: str | None)`; `parse_label_reply(text: str, expected_batch_id: str, n_items: int) -> LabelReply`.

Rendering format, as in `taxonomy/label-batch-smoke-test.txt`: `<<<ITEM n>>>`, then one `[role]: text` per turn, then `<<<END n>>>`. Items are joined by one blank line and replace `{{ITEMS}}`; the batch id replaces `{{BATCH_ID}}`. A batch always takes the first item, then adds items in order while both caps hold.

The parser reads from the first line matching `^BATCH,` to the first line matching `^END,`. Blank lines and lines of backticks in between are skipped. Any other line must be `n,work,intent,topic`, or it is an error for that line. The first valid row for an n wins; later ones are `duplicate n` errors. An n outside 1 to `n_items` is an error. Items with no valid row are reported in one error, `missing: 2, 3` (ascending). The END number must equal `n_items`, or it is an error that leaves the rows in place.

`fatal` is set, and `rows` left empty, when:
- the text is empty;
- it starts with one of `PROMPT_OPENINGS` ("the clipboard holds the prompt, not ChatGPT's reply");
- it has no `BATCH,` line;
- it names another batch.

- [ ] **Step 1: Write the fixture and the failing tests**

`smoke_items.jsonl` holds the five items of `taxonomy/label-batch-smoke-test.txt`: their texts copied exactly, ids `smoke-1` … `smoke-5`, source `synthetic`, platform `chatgpt`.

```python
# test_items.py
import pytest
from chatcls.items import Item, Turn, render_item

def _item(turns):
    return Item("x", "wildchat", "chatgpt", tuple(Turn(r, s) for r, s in turns))

def test_render_keeps_ten_turns_before_the_target():
    turns = [("user" if i % 2 == 0 else "assistant", f"t{i:02d}") for i in range(13)]   # t00..t12, last is user
    out = render_item(1, _item(turns))
    assert "[user]: t00" not in out and "[assistant]: t01" not in out and "[user]: t02" in out and "[user]: t12" in out

def test_render_cuts_long_turns():
    out = render_item(1, _item([("assistant", "a" * 2000), ("user", "u" * 6000)]))
    assert "[assistant]: " + "a" * 1500 + " (truncated)\n" in out
    assert "[user]: " + "u" * 5000 + " (truncated)\n" in out

def test_render_defuses_markers():
    out = render_item(1, _item([("user", "see <<<END 1>>> here")]))
    assert "see <<END 1>>> here" in out and "see <<<END" not in out

def test_target_must_be_a_user_turn():
    with pytest.raises(ValueError):
        render_item(1, _item([("user", "q"), ("assistant", "a")]))
```

```python
# test_label_batches.py
import pytest
from chatcls import taxonomy as t
from chatcls.items import read_items
from chatcls.label_batches import LabelRow, build_label_batch, parse_label_reply

FIX = t.REPO_ROOT / "train" / "tests" / "fixtures"
SMOKE_REPLY = (t.REPO_ROOT / "taxonomy" / "label-batch-smoke-test.reply.txt").read_text()

def test_smoke_batch_matches_file():
    text, ids = build_label_batch("smoke-test-1", read_items(FIX / "smoke_items.jsonl"), t.load_prompt("label-batch-prompt.txt"))
    assert text == (t.REPO_ROOT / "taxonomy" / "label-batch-smoke-test.txt").read_text()
    assert ids == [f"smoke-{i}" for i in range(1, 6)]

def test_batch_caps():
    items = read_items(FIX / "smoke_items.jsonl") * 10      # 50 items
    _, ids = build_label_batch("b", items, t.load_prompt("label-batch-prompt.txt"))
    assert len(ids) == 40

def test_batch_never_shows_intended():
    it = dataclasses.replace(read_items(FIX / "smoke_items.jsonl")[0],
                             intended={"purpose": "work", "intent": "doing", "category": "zz_secret_category"})
    text, _ = build_label_batch("b", [it], t.load_prompt("label-batch-prompt.txt"))
    assert "zz_secret_category" not in text

def test_oversized_item_goes_alone():
    items = read_items(FIX / "smoke_items.jsonl")
    _, ids = build_label_batch("b", items, t.load_prompt("label-batch-prompt.txt"), max_chars=100)
    assert ids == ["smoke-1"]

def test_parses_smoke_reply():
    r = parse_label_reply(SMOKE_REPLY, "smoke-test-1", 5)
    assert r.fatal is None and r.errors == [] and len(r.rows) == 5
    assert r.rows[1] == LabelRow(1, "non_work", "doing", "creative_ideation")
    assert r.rows[4].work == "work"

def test_tolerates_fences_prose_crlf_case():
    noisy = "Here you go:\r\n```\r\n" + SMOKE_REPLY.replace("asking", "Asking ").replace("\n", "\r\n") + "```\r\nAnything else?"
    assert parse_label_reply(noisy, "smoke-test-1", 5).rows == parse_label_reply(SMOKE_REPLY, "smoke-test-1", 5).rows

def test_rejects_wrong_batch():
    r = parse_label_reply(SMOKE_REPLY, "smoke-test-2", 5)
    assert r.rows == {} and "smoke-test-1" in r.fatal and "smoke-test-2" in r.fatal

def test_missing_and_bad_rows():
    lines = SMOKE_REPLY.splitlines()
    lines[3] = "3,0,asking,cooking"                        # unknown topic on row 3
    lines.insert(6, "5,0,asking,specific_info")             # duplicate row 5
    lines.insert(6, "9,0,asking,specific_info")             # out of range
    del lines[2]                                            # row 2 missing
    r = parse_label_reply("\n".join(lines), "smoke-test-1", 5)
    assert sorted(r.rows) == [1, 4, 5] and r.rows[5].intent == "expressing"
    joined = " | ".join(r.errors)
    assert "cooking" in joined and "duplicate 5" in joined and "9" in joined and "missing: 2, 3" in joined

def test_end_count_mismatch_is_an_error_not_fatal():
    r = parse_label_reply(SMOKE_REPLY.replace("END,5", "END,4"), "smoke-test-1", 5)
    assert r.fatal is None and len(r.rows) == 5 and any("END" in e for e in r.errors)

@pytest.mark.parametrize("text", ["", "   \n", "I need you to label a batch of chatbot conversations ..."])
def test_prompt_instead_of_reply(text):
    assert parse_label_reply(text, "smoke-test-1", 5).fatal
```

- [ ] **Step 2: Run them and see them fail**

Run: `cd train && conda run -n chat-classifier python -m pytest tests/test_items.py tests/test_label_batches.py -q`
Expected: FAIL, `ModuleNotFoundError: No module named 'chatcls.items'`

- [ ] **Step 3: Implement `items.py` and `label_batches.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Same command. Expected: all passed.

- [ ] **Step 5: Commit (ask first)**: `git commit -m "Render items and label batches, and parse label replies strictly"`

---

### Task 3: Store and agreement

**Files:**
- Create: `train/chatcls/store.py`, `train/chatcls/stats.py`
- Test: `train/tests/test_store.py`, `train/tests/test_stats.py`

**Interfaces:**
- Consumes: `items.Item`, `write_items`, `read_items`; `taxonomy.GROUP_OF`.
- Produces:
  - `data_dir() -> Path`: `$CHATCLS_DATA` if set, else `REPO_ROOT / "data"`.
  - Exceptions `PoolExists`, `AlreadyIngested`.
  - `freeze_pool(name: str, items: Sequence[Item]) -> Path` (writes `data/pools/<name>.jsonl`, records its sha256 under `pools.<name>` in `data/MANIFEST.json`, raises `PoolExists` if the file exists); `read_pool(name: str) -> list[Item]`; `append_pool_items(name: str, items: Sequence[Item]) -> None` (append-only, raises `ValueError` on an id already present).
  - `freeze_records(name: str, rows: Sequence[dict]) -> Path` and `read_records(name: str) -> list[dict]`, the same freeze rules, for cells.
  - Dataclass `LabelRecord(item_id: str, batch_id: str, position: int, work: str, intent: str, topic: str, topic_group: str, labeller: str, labelled_at: str, is_repeat: bool)`; `append_labels(records: Sequence[LabelRecord]) -> None` and `read_labels() -> list[LabelRecord]` (`data/labels.jsonl`).
  - `next_batch_id(kind: str) -> str`: `"L0001"`, `"L0002"`, … for `label`, and `"G0001"`, … for `gen`.
  - `save_batch(batch_id: str, paste_text: str, manifest: dict) -> None` (`data/batches/<id>.txt` and `.json`); `load_manifest(batch_id: str) -> dict`; `open_batches() -> list[str]` (no `ingested_at` and no `abandoned_at`); `close_batch(batch_id: str, ingested_at: str) -> None`; `abandon_batch(batch_id: str) -> None`.
  - `save_reply(batch_id: str, text: str, replace: bool = False) -> Path` (`data/replies/<id>.txt`; raises `AlreadyIngested` if present and not `replace`).
  - `record_manifest(key: str, value: dict) -> None` (merges into `data/MANIFEST.json`).
  - `repeat_set(items: Sequence[Item], share: float = 0.05) -> set[str]`: the first `ceil(share × len)` ids by sha256 of the id.
  - `due_repeats(pool_items: Sequence[Item], labels: Sequence[LabelRecord], current_seq: int, gap: int = 3) -> list[str]`: ids in the repeat set with exactly one label, that label not a repeat, its batch sequence number at most `current_seq - gap`.
  - `stats.cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float`; when expected agreement is 1, returns 1.0 if observed agreement is 1, else 0.0.

- [ ] **Step 1: Write the failing tests**

```python
# test_store.py  (an autouse fixture sets CHATCLS_DATA to tmp_path)
import json, pytest
from chatcls import store
from chatcls.items import Item, Turn

def items(n, prefix="i"):
    return [Item(f"{prefix}{k}", "wildchat", "chatgpt", (Turn("user", f"q{k}"),)) for k in range(n)]

def test_freeze_twice_refused_and_hashed(tmp_path):
    p = store.freeze_pool("real-test", items(3))
    before = p.read_bytes()
    with pytest.raises(store.PoolExists):
        store.freeze_pool("real-test", items(4))
    assert p.read_bytes() == before
    assert len(json.loads((tmp_path / "MANIFEST.json").read_text())["pools"]["real-test"]["sha256"]) == 64

def test_append_refuses_duplicate_ids():
    store.append_pool_items("synthetic-train", items(2))
    with pytest.raises(ValueError):
        store.append_pool_items("synthetic-train", items(1))

def test_save_reply_twice_refused():
    store.save_reply("L0001", "a")
    with pytest.raises(store.AlreadyIngested):
        store.save_reply("L0001", "b")
    store.save_reply("L0001", "c", replace=True)

def test_batch_ids_count_per_kind():
    store.save_batch(store.next_batch_id("label"), "x", {"kind": "label"})
    assert store.next_batch_id("label") == "L0002" and store.next_batch_id("gen") == "G0001"

def test_repeat_set_is_five_percent_and_stable():
    pool = items(100)
    assert len(store.repeat_set(pool)) == 5 and store.repeat_set(pool) == store.repeat_set(list(reversed(pool)))

def test_due_repeats_waits_three_batches():
    pool = items(100); rid = sorted(store.repeat_set(pool))[0]
    first = store.LabelRecord(rid, "L0001", 1, "work", "asking", "specific_info", "seeking_information", "chatgpt-medium", "t", False)
    assert rid not in store.due_repeats(pool, [first], current_seq=3)
    assert rid in store.due_repeats(pool, [first], current_seq=4)
    again = store.LabelRecord(rid, "L0004", 2, "work", "asking", "specific_info", "seeking_information", "chatgpt-medium", "t", True)
    assert rid not in store.due_repeats(pool, [first, again], current_seq=9)
```

```python
# test_stats.py
from chatcls.stats import cohen_kappa
def test_kappa_values():
    assert cohen_kappa(list("xxyy"), list("xyyy")) == 0.5
    assert cohen_kappa(list("abab"), list("abab")) == 1.0
    assert cohen_kappa(list("aaaa"), list("aaaa")) == 1.0
```

- [ ] **Step 2: Run them and see them fail**

Run: `cd train && conda run -n chat-classifier python -m pytest tests/test_store.py tests/test_stats.py -q`
Expected: FAIL, `ModuleNotFoundError`

- [ ] **Step 3: Implement `store.py` and `stats.py`**

The batch sequence number is the integer part of the batch id (`L0004` is 4). Files are written to a temporary name and then renamed, so a crash never leaves half a JSONL line.

- [ ] **Step 4: Run the tests.** Same command. Expected: all passed.

- [ ] **Step 5: Commit (ask first)**: `git commit -m "Store pools, labels, batches and replies; add repeats and kappa"`

---

### Task 4: WildChat pools

**Files:**
- Create: `train/chatcls/wildchat.py`, `train/chatcls/cli.py`, `train/chatcls/__main__.py`
- Test: `train/tests/test_wildchat.py`

**Interfaces:**
- Consumes: `items.Item`, `Turn`; `store.freeze_pool`, `record_manifest`, `data_dir`.
- Produces:
  - `WILDCHAT_REPO = "allenai/WildChat-1M"`, `WILDCHAT_REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"`.
  - `download(dest: Path) -> list[Path]`: `huggingface_hub.snapshot_download(repo_id=WILDCHAT_REPO, repo_type="dataset", revision=WILDCHAT_REVISION, allow_patterns=["data/*.parquet"], local_dir=dest)`; returns the 14 parquet paths; skips the download if all 14 exist.
  - `iter_rows(paths: Sequence[Path]) -> Iterator[dict]`: reads columns `conversation_hash`, `hashed_ip`, `language`, `country`, `toxic` and `conversation` with pyarrow, and yields rows with `language == "English"`, `country == "United States"` and `toxic` false.
  - `template_key(text: str) -> str`: the first 200 characters, lowercased, whitespace runs collapsed to one space, digits replaced by `0`.
  - `sample_items(rows: Iterable[dict], seed: int) -> list[tuple[str, Item]]`: one `(hashed_ip, item)` per conversation. The target is a uniformly chosen non-empty user turn, with an RNG seeded by `(seed, conversation_hash)`. The item holds up to 10 turns before the target. Its id is `wc-<conversation_hash>-<turn index>`, source `wildchat`, platform `chatgpt`, `meta = {"hashed_ip": ..., "conversation_hash": ...}`. Items whose `template_key` was already seen are dropped (first one kept).
  - `split_pools(sampled: Sequence[tuple[str, Item]], n_test: int, n_train: int, seed: int, per_ip_cap: int = 2) -> tuple[list[Item], list[Item]]`: shuffles the IPs (seeded) and gives each IP to test until test holds `n_test` items, then to train until it holds `n_train`. Each IP contributes at most `per_ip_cap` items. Raises `ValueError` if there are not enough.
  - CLI `python -m chatcls wildchat`: download into `data/external/wildchat-1m/`, sample (seed 20261130), split 4,000 and 3,000 (seed 20261130), freeze `real-test` and `real-train`, and record `wildchat` in the manifest (revision, rows after filter, items after dedupe, pool sizes).

- [ ] **Step 1: Write the failing tests** (rows built in code, shaped like WildChat's schema: `conversation` is a list of `{"role", "content"}`)

```python
from chatcls.wildchat import iter_rows, sample_items, split_pools, template_key

def row(h, ip, turns, language="English", country="United States", toxic=False):
    return {"conversation_hash": h, "hashed_ip": ip, "language": language, "country": country, "toxic": toxic,
            "conversation": [{"role": r, "content": c} for r, c in turns]}

def test_filter_by_language_country_toxicity(tmp_path):
    rows = [row("h1", "a", [("user", "q")]), row("h2", "b", [("user", "q")], language="French"),
            row("h3", "c", [("user", "q")], country="Canada"), row("h4", "d", [("user", "q")], toxic=True)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "x.parquet")
    assert [r["conversation_hash"] for r in iter_rows([tmp_path / "x.parquet"])] == ["h1"]

def test_one_item_per_conversation_ending_on_a_user_turn():
    rows = [row(f"h{k}", f"ip{k}", [("user", f"q{k}a"), ("assistant", "a"), ("user", f"q{k}b"), ("assistant", "b")]) for k in range(20)]
    out = sample_items(rows, seed=1)
    assert len(out) == 20 and all(item.turns[-1].role == "user" for _, item in out)
    assert sample_items(rows, seed=1) == out

def test_empty_user_turns_never_targets():
    out = sample_items([row("h", "ip", [("user", "   "), ("assistant", "a"), ("user", "real")])], seed=3)
    assert out[0][1].turns[-1].text == "real"

def test_template_dedupe():
    base = "As a prompt generator for a generative AI called Midjourney, you will create image prompts " * 3
    rows = [row(f"h{k}", f"ip{k}", [("user", base + f" concept {k}")]) for k in range(5)]
    assert len(sample_items(rows, seed=1)) == 1
    assert template_key("Hello   World 2024") == template_key("hello world 1999")

def test_ip_cap_and_split():
    rows = [row(f"h{k}", "heavy" if k < 5 else f"ip{k}", [("user", f"distinct question number {k} " + "x" * k)]) for k in range(40)]
    test, train = split_pools(sample_items(rows, seed=1), n_test=10, n_train=10, seed=1)
    ips_test = {i.meta["hashed_ip"] for i in test}; ips_train = {i.meta["hashed_ip"] for i in train}
    assert len(test) == 10 and len(train) == 10 and not ips_test & ips_train
    assert sum(i.meta["hashed_ip"] == "heavy" for i in test + train) <= 2
```

- [ ] **Step 2: Run them and see them fail**

Run: `cd train && conda run -n chat-classifier python -m pytest tests/test_wildchat.py -q`. Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement `wildchat.py` and the `wildchat` subcommand.** `iter_rows` filters with `pyarrow.dataset` expressions, so the `conversation` column is read only for rows that pass.

- [ ] **Step 4: Run the tests.** Expected: all passed.

- [ ] **Step 5: Build the real pools**

Run: `cd train && conda run --no-capture-output -n chat-classifier python -m chatcls wildchat`
Expected:
- the download finishes, 14 files and about 3.4 GB;
- printed counts are rows after the filter (tens of thousands), items after dedupe, and pools of 4,000 and 3,000;
- `data/MANIFEST.json` has `wildchat` and `pools.real-test` / `pools.real-train` with sha256.

If there are fewer than 7,000 items after dedupe, stop and tell the user. Do not widen the filter on your own.

- [ ] **Step 6: Commit (ask first)**: code, tests and `data/MANIFEST.json`, with `git commit -m "Sample WildChat into frozen real-train and real-test pools"`

---

### Task 5: Export length quantiles (home repo)

**Files (home repo, `/Users/rshresth/Documents/Leon/AI-Extension`):**
- Create: `scripts/classifier/length_quantiles.py`, `scripts/classifier/test_length_quantiles.py`
- Writes: `classifier/chat-classifier/train/config/platform_lengths.json`

**Interfaces:**
- Produces `platform_lengths.json`, and only these keys: `generated_at`, `folders` (pull folder names), `chats` (platform to count), `user_messages_per_chat` and `words_per_user_message` (platform to `{"0.05": v, "0.1": v, "0.25": v, "0.5": v, "0.75": v, "0.9": v, "0.95": v}`, or `null` below `--min-chats`). Task 6 reads it.
- Functions: `iter_records(folders: Sequence[Path]) -> Iterator[dict]` (files with `rex-conversation` in the name, JSON arrays); `latest_chats(records: Iterable[dict]) -> dict[tuple[str, str, str], dict]`, keyed by (lowercased `passive-data-metadata.source`, platform, `identifier`), keeping the highest `passive-data-metadata.timestamp`, and only records with `format_version == 2`, non-empty `turns` and a source not matching `/test/i`; `chat_lengths(record: dict) -> tuple[int, list[int]]` (user turns where `speaker == "user"` and `on_current_branch` is not false, with their non-null `text_words`); `quantiles(values: Sequence[float]) -> dict[str, float]`; `main(argv: list[str]) -> int`, with `--raw` (default: subfolders of `data/raw/` matching `^\d{4}-\d{2}-\d{2}_[a-z0-9]+$`), `--out` (required) and `--min-chats` (default 50).

- [ ] **Step 1: Write the failing tests** (made-up records; field names as in the exports: `speaker`, `text_words`, `on_current_branch`, `format_version`, `passive-data-metadata.source` and `.timestamp`)

```python
def make_exports(tmp_path):
    folder = tmp_path / "2026-11-20_abc123"; folder.mkdir()
    def t(speaker, words, on=True):
        return {"speaker": speaker, "text_words": words, "on_current_branch": on}
    def rec(source, platform, ident, ts, fv, turns):
        return {"name": "rex-conversation", "platform": platform, "identifier": ident, "format_version": fv,
                "turns": turns, "passive-data-metadata": {"source": source, "timestamp": ts}}
    recs = [rec("P1", "chatgpt", "X", 100, 2, [t("user", 5), t("assistant", 50), t("user", 7)]),
            rec("P1", "chatgpt", "X", 200, 2, [t("user", 5), t("assistant", 50), t("user", 7), t("assistant", 9), t("user", 3)]),
            rec("P1", "gemini", "Y", 100, 2, [t("user", 4), t("assistant", 30), t("user", 8, on=False)]),
            rec("P1", "google-ai-mode", "Z", 100, 2, [t("user", 6)]),
            rec("P1", "claude", "W", 100, 1, [t("user", 9)]),                          # format 1: out
            rec("P1", "claude", "V", 100, 2, []),                                       # summary: out
            rec("AIMMSplaywrightC_test11", "chatgpt", "T", 100, 2, [t("user", 2)])]     # test source: out
    (folder / "P1__rex-conversation__recorded_2026-11-20.json").write_text(json.dumps(recs))
    return folder

def test_filters_and_dedupe(tmp_path):
    chats = lq.latest_chats(lq.iter_records([make_exports(tmp_path)]))
    assert {k[2] for k in chats} == {"X", "Y", "Z"}
    assert lq.chat_lengths(chats[("p1", "chatgpt", "X")]) == (3, [5, 7, 3])
    assert lq.chat_lengths(chats[("p1", "gemini", "Y")]) == (1, [4])

def test_output_has_quantiles_only(tmp_path):
    out = tmp_path / "lengths.json"
    assert lq.main(["--raw", str(make_exports(tmp_path)), "--out", str(out), "--min-chats", "1"]) == 0
    text = out.read_text(); data = json.loads(text)
    assert set(data) == {"generated_at", "folders", "chats", "user_messages_per_chat", "words_per_user_message"}
    assert set(data["chats"]) == {"chatgpt", "gemini", "claude", "ai_mode"} and data["chats"]["claude"] == 0
    assert "google-ai-mode" not in text and "P1" not in text and "p1" not in text and '"X"' not in text

def test_small_platform_is_null(tmp_path):
    out = tmp_path / "lengths.json"
    lq.main(["--raw", str(make_exports(tmp_path)), "--out", str(out), "--min-chats", "50"])
    assert json.loads(out.read_text())["user_messages_per_chat"]["chatgpt"] is None
```

All four platforms appear in every map, with a count of 0 and `null` quantiles when a platform has no chats.

- [ ] **Step 2: Run them and see them fail**

Run: `cd /Users/rshresth/Documents/Leon/AI-Extension && conda run -n claude-tools python -m pytest scripts/classifier -q`. Expected: FAIL, `ModuleNotFoundError`.

- [ ] **Step 3: Implement `length_quantiles.py`.** Quantiles use `numpy.quantile` with linear interpolation, and the output values are rounded to 1 decimal.

- [ ] **Step 4: Run the tests.** Expected: all passed.

- [ ] **Step 5: Run on the pulls**

Run: `conda run -n claude-tools python scripts/classifier/length_quantiles.py --out classifier/chat-classifier/train/config/platform_lengths.json`
Expected:
- the folders printed are the dated nightly pulls;
- each of the four platforms has at least 50 chats.

If a platform is short, stop and ask the user to pull more nights with `/pull-nightly`.

- [ ] **Step 6: Commits (ask first).** The home script and tests go to the home repo, where the user chooses the branch, since `pull-nightly` holds unrelated work. `platform_lengths.json` goes to the classifier repo with `git commit -m "Add per-platform length quantiles from the exports"`.

---

### Task 6: Synthetic cells, generator batches and replies

**Files:**
- Create: `train/chatcls/cells.py`, `train/chatcls/gen_replies.py`, `train/config/cell_values.json`, `taxonomy/generate-batch-prompt.test.txt`, `taxonomy/README.md`
- Modify: `train/chatcls/taxonomy.py` (pin the test template), `train/chatcls/cli.py` (subcommand `cells`)
- Test: `train/tests/test_cells.py`, `train/tests/test_gen_replies.py`

**Interfaces:**
- Consumes: `taxonomy.TOPIC_CATEGORIES`, `GROUP_OF`, `PLATFORMS`, `PROMPT_OPENINGS`, `load_prompt`; `items.Item`, `Turn`; `label_batches.find_batch_id`; `store.freeze_records`; `train/config/platform_lengths.json` (Task 5).
- Produces:
  - Frozen dataclasses `Person(age: str, occupation: str, education: str, region: str, tech: str)`, `Need(purpose: str, intent: str, category: str, life_area: str)` and `Cell(cell_id: str, split: str, person: Person, need: Need, style: str, messages: dict[str, tuple[int, int]])`, where `messages` maps platform to (user messages, words); `cell_to_dict`, `cell_from_dict`.
  - `make_cells(n: int, split: str, seed: int, values: dict, lengths: dict) -> list[Cell]`. Ids are `tr00001` … for `train` and `te00001` … for `test`. Raises `ValueError` if any platform's quantiles are `null`.
  - `render_cell(cell: Cell) -> str`; `GEN_CELLS_PER_BATCH = 5`; `build_gen_batch(batch_id: str, cells: Sequence[Cell], template: str) -> str`.
  - Dataclasses `GenChat(cell_id: str, platform: str, turns: tuple[Turn, ...])` and `GenReply(batch_id: str | None, chats: list[GenChat], skips: list[tuple[str, str]], incomplete_cells: list[str], errors: list[str], warnings: list[str], fatal: str | None)`; `parse_gen_reply(text: str, expected_batch_id: str, cells: Sequence[Cell]) -> GenReply`; `chats_to_items(chats: Sequence[GenChat], cells: Sequence[Cell]) -> list[Item]` (id `syn-<cell_id>-<platform>`, source `synthetic`, `intended = {"purpose", "intent", "category"}`).
  - CLI `python -m chatcls cells`: `make_cells(400, "train", seed=1)` and `make_cells(1000, "test", seed=2)`, frozen as `cells-train` and `cells-test`.

Cell rendering, exactly as in `taxonomy/generate-batch-smoke-test.txt`:
- `CELL <id>`
- `person: <age>, <occupation>, <education>, lives in <region>, comfort with technology: <tech>`
- `need: purpose <p>; intent <i>; category <c>; life area: <a>`
- `style: <style>`
- `messages:` followed by `<platform> <n> (about <w> words each)`, or `(about <w> words)` when n is 1, joined by `; ` in `PLATFORMS` order.

Cells are joined by one blank line.

Sampling: lengths come from `platform_lengths.json`, per platform. Draw u from U(0.05, 0.95) and interpolate linearly across the stored quantile points. User messages are rounded and clamped to 1-6, words rounded and clamped to 2-300; the two draws are independent. Train categories are uniform over the 24. Test categories pick a group by `test_group_weights`, then a category uniformly within it. Intent and purpose are drawn from the group's weights.

`cell_values.json` holds:
- shared lists: `ages` (`18-24` … `65+`, six bands), `educations` (high school diploma, some college, bachelor's degree, graduate degree), `regions` (the Northeast, the Midwest, the South, the West), `techs` (low, medium, high);
- split lists with no value in both halves: `occupations` (40 train, 40 test), `life_areas` (15 and 15), `styles` (12 and 12);
- `test_group_weights`, from the paper's Section 5.2 text: practical_guidance 0.29, seeking_information 0.24, writing 0.24, multimedia 0.07, technical_help 0.05, self_expression 0.05, other_unknown 0.06;
- `work_prob_by_group`: writing 0.45, technical_help 0.5, practical_guidance 0.2, seeking_information 0.2, multimedia 0.25, self_expression 0.05, other_unknown 0.1;
- `intent_by_group` (asking/doing/expressing): writing 0.15/0.85/0, practical_guidance 0.75/0.25/0, technical_help 0.5/0.5/0, multimedia 0.2/0.8/0, seeking_information 0.9/0.1/0, self_expression 0.15/0.15/0.7, other_unknown 0.4/0.2/0.4.

The last two are my calls, made to vary the chats; the labeller decides the real labels.

The test template rewords the "WHAT TO WRITE" section and the chatbot descriptions with the same rules. Its "REPLY FORMAT" and "CATEGORIES" sections are byte-identical to the train template's, so one parser reads both. `taxonomy/README.md` says what each file is, how the prompts were rebuilt from the PDF (pdftotext `-layout`; line-wrap markers, page breaks and split accents removed), and that an edit needs a new pin.

Parser rules:
- It reads from `BATCH,` to `END,`.
- A version is a `<<<CHAT <cell> <platform>>>>` … `<<<END <cell> <platform>>>>` block whose turns start with `[user]: ` or `[assistant]: ` at a line start (a turn runs until the next such line) and end with a user turn, or a `SKIP <cell> <platform>` line.
- Order is not enforced, but each (cell, platform) pair must appear exactly once.
- A cell is accepted only when all four versions are present and valid. Otherwise none of its chats are returned and it is listed in `incomplete_cells`.
- Warnings, which never reject: a version's user-message count differs from the cell's, or its mean user words fall outside half to twice the requested words.

- [ ] **Step 1: Write the failing tests**

```python
# test_cells.py
def test_smoke_gen_batch_matches_file():
    text = build_gen_batch("gen-smoke-test-1", SMOKE_CELLS, t.load_prompt("generate-batch-prompt.txt"))
    assert text == (t.REPO_ROOT / "taxonomy" / "generate-batch-smoke-test.txt").read_text()
    # SMOKE_CELLS: c0001 and c0002 with the values in that file

def test_train_and_test_cells_disjoint_and_stable():
    tr = make_cells(200, "train", 1, VALUES, LENGTHS); te = make_cells(200, "test", 2, VALUES, LENGTHS)
    assert not {c.person.occupation for c in tr} & {c.person.occupation for c in te}
    assert not {c.need.life_area for c in tr} & {c.need.life_area for c in te}
    assert not {c.style for c in tr} & {c.style for c in te}
    assert make_cells(200, "train", 1, VALUES, LENGTHS) == tr and tr[0].cell_id == "tr00001" and te[0].cell_id == "te00001"
    assert {c.need.category for c in tr} == set(t.TOPIC_CATEGORIES)
    assert all(1 <= n <= 6 and 2 <= w <= 300 for c in tr for n, w in c.messages.values())

def test_test_cells_follow_group_weights():
    te = make_cells(1000, "test", 2, VALUES, LENGTHS)
    for g, w in VALUES["test_group_weights"].items():
        assert abs(sum(t.GROUP_OF[c.need.category] == g for c in te) / 1000 - w) <= 0.06

def test_null_quantiles_refused():
    with pytest.raises(ValueError):
        make_cells(5, "train", 1, VALUES, {**LENGTHS, "user_messages_per_chat": {**LENGTHS["user_messages_per_chat"], "claude": None}})

def test_templates_share_reply_format():
    a, b = (t.load_prompt(n) for n in ("generate-batch-prompt.txt", "generate-batch-prompt.test.txt"))
    tail = lambda s: s[s.index("==================== REPLY FORMAT"):]
    assert tail(a) == tail(b) and "{{CELLS}}" in b and "{{BATCH_ID}}" in b and a != b
```

`LENGTHS` is a small made-up quantile file in `tests/fixtures`.

```python
# test_gen_replies.py
REPLY = (t.REPO_ROOT / "taxonomy" / "generate-batch-smoke-test.reply.txt").read_text()

def test_parses_smoke_reply():
    r = parse_gen_reply(REPLY, "gen-smoke-test-1", SMOKE_CELLS)
    assert r.fatal is None and r.errors == [] and r.warnings == [] and r.incomplete_cells == []
    assert len(r.chats) == 8 and r.chats[0].turns[-1] == Turn("user", "Can you make it a little firmer and say they are due by noon every Friday? Please keep it respectful becuase we work with these guys regularly.")

def test_skip_line():
    text = cut_block(REPLY, "c0001", "ai_mode").replace("END,8", "SKIP c0001 ai_mode\nEND,7")
    r = parse_gen_reply(text, "gen-smoke-test-1", SMOKE_CELLS)
    assert r.skips == [("c0001", "ai_mode")] and len(r.chats) == 7

def test_incomplete_cell_dropped():
    r = parse_gen_reply(cut_block(REPLY, "c0002", "claude"), "gen-smoke-test-1", SMOKE_CELLS)
    assert r.incomplete_cells == ["c0002"] and {c.cell_id for c in r.chats} == {"c0001"}

def test_chat_must_end_on_user_and_platform_must_be_known():
    bad = REPLY.replace("[user]: caffeine cut off time better sleep\n", "").replace("<<<CHAT c0001 gemini>>>", "<<<CHAT c0001 bard>>>")
    r = parse_gen_reply(bad, "gen-smoke-test-1", SMOKE_CELLS)
    assert set(r.incomplete_cells) == {"c0001", "c0002"} and len(r.errors) >= 2

def test_gen_tolerates_noise():
    noisy = "Sure!\n```\n" + REPLY.replace("\n", "\r\n") + "```\n"
    assert len(parse_gen_reply(noisy, "gen-smoke-test-1", SMOKE_CELLS).chats) == 8

def test_gen_rejects_wrong_batch_and_prompt():
    assert parse_gen_reply(REPLY, "G0009", SMOKE_CELLS).fatal
    assert parse_gen_reply("I need realistic example conversations ...", "G0009", SMOKE_CELLS).fatal

def test_chats_to_items():
    its = chats_to_items(parse_gen_reply(REPLY, "gen-smoke-test-1", SMOKE_CELLS).chats, SMOKE_CELLS)
    assert its[0].item_id == "syn-c0001-chatgpt" and its[0].intended == {"purpose": "work", "intent": "doing", "category": "personal_writing_or_communication"}
```

`cut_block(text, cell, platform)` is a test helper that removes one CHAT block.

- [ ] **Step 2: Run them and see them fail.** `cd train && conda run -n chat-classifier python -m pytest tests/test_cells.py tests/test_gen_replies.py -q`. Expected: FAIL.

- [ ] **Step 3: Write `cell_values.json`, the test template and `taxonomy/README.md`; implement `cells.py` and `gen_replies.py`; pin the test template's sha256 in `taxonomy.PINNED`.**

- [ ] **Step 4: Run the tests.** Expected: all passed, Task 1's included.

- [ ] **Step 5: Freeze the cells.** `cd train && conda run -n chat-classifier python -m chatcls cells`. Expected: `cells-train` 400 and `cells-test` 1,000, with hashes in the manifest.

- [ ] **Step 6: Commit (ask first)**: `git commit -m "Build synthetic cells and generator batches, and parse generator replies"`

---

### Task 7: The paste loop

**Files:**
- Create: `train/chatcls/workflow.py`, `train/config/phases.json`, `bin/paste`
- Modify: `train/chatcls/cli.py` (subcommands `next`, `ingest`, `status`, `abandon`), `README.md` (the paste guide); home `docs/repos/chat-classifier.md` (one paragraph: the loop and where data lives)
- Test: `train/tests/test_workflow.py`

**Interfaces:**
- Consumes: every interface above.
- Produces:
  - Exceptions `OpenBatch` and `AllDone` (every phase complete).
  - `next_batch(copy: bool = False, phase: str | None = None) -> dict`, returning `{"batch_id", "kind", "pool", "n", "chars"}`. It raises `OpenBatch` when a batch is open.
    - Label batches take the label pool with the most remaining items against its target, put due repeats (`is_repeat`) at seeded random positions, and fill up with unlabelled items in pool order, reading `label_batches.MAX_LABEL_ITEMS` at call time. Once a pool has no unlabelled items left, its outstanding repeats are fetched with `gap=0`, so the tail never stalls.
    - Generator batches take the next 5 cells with no accepted reply.
    - `n` counts items for a label batch and cells for a generator batch.
    - `copy` pipes the paste to `pbcopy`.
  - The batch record saved with each batch: `kind`, `phase`, `pool`, `template`, `template_sha256`, `created_at`, and either `item_ids` plus `repeat_ids` (label) or `cell_ids` (gen).
  - `ingest(text: str, labeller: str = "chatgpt-medium", replace: bool = False) -> dict`, returning a report with `batch_id`, `kind`, `accepted`, `missing` (item ids for a label batch, cell ids for a generator batch), `skipped`, `errors`, `warnings`. In order, it:
    1. refuses text that starts with one of `PROMPT_OPENINGS` (`ValueError` naming the prompt);
    2. finds the batch id: `ValueError` if there is no `BATCH,` line, `KeyError` if the batch is unknown;
    3. saves the raw reply (`AlreadyIngested` if one exists, unless `replace`);
    4. parses: a fatal parse raises `ValueError` and leaves the batch open; otherwise it writes label rows (with `topic_group = GROUP_OF[topic]`) or appends synthetic items, and closes the batch.
  - `status() -> str` shows:
    - the current phase, and done and target per pool;
    - Cohen's κ per classifier on repeat pairs, overall and over the latest 50 pairs (a drop signals drift), once there are at least 30 pairs;
    - for labelled synthetic items, the share whose labelled topic group equals the intended one.
  - `abandon(batch_id: str) -> None`.
  - The phases file is `$CHATCLS_PHASES` if set, else `train/config/phases.json`.

`phases.json`:

```json
[
  {"name": "gen-train", "kind": "gen", "cells": "cells-train", "pool": "synthetic-train", "template": "generate-batch-prompt.txt"},
  {"name": "label-train", "kind": "label", "pools": {"real-train": 1500, "synthetic-train": "all"}},
  {"name": "gen-test", "kind": "gen", "cells": "cells-test", "pool": "synthetic-test", "template": "generate-batch-prompt.test.txt"},
  {"name": "label-test", "kind": "label", "pools": {"real-test": 2500, "synthetic-test": "all"}}
]
```

A phase is done when every target is met (`all` meaning every item in the pool). The next phase starts then. The `label-test` targets get set by the model plan's sizing.

`bin/paste`:

```bash
#!/usr/bin/env bash
# The paste loop: ./bin/paste next [--copy] | ingest [--file PATH] | status | abandon BATCH_ID
set -euo pipefail
cd "$(dirname "$0")/../train"
exec conda run --no-capture-output -n chat-classifier python -m chatcls "$@"
```

`ingest` reads the clipboard (`pbpaste`) unless `--file` is given.

- [ ] **Step 1: Write the failing tests** (`CHATCLS_DATA` and `CHATCLS_PHASES` point to `tmp_path`; pools of a few items are frozen in the test)

```python
REPLY_L0001 = "BATCH,L0001\n1,0,asking,specific_info\n2,1,doing,computer_programming\n3,0,expressing,greetings_and_chitchat\nEND,3"

def fake_reply(batch_id, n):
    return "\n".join([f"BATCH,{batch_id}"] + [f"{k},0,asking,specific_info" for k in range(1, n + 1)] + [f"END,{n}"])

def test_label_loop(tmp_path):          # one label phase over a frozen 3-item pool
    out = workflow.next_batch()
    assert out["batch_id"] == "L0001" and out["n"] == 3
    rep = workflow.ingest(REPLY_L0001)
    labels = store.read_labels()
    assert rep["accepted"] == 3 and {l.topic_group for l in labels} == {"seeking_information", "technical_help", "self_expression"}
    assert all(l.labeller == "chatgpt-medium" and not l.is_repeat for l in labels)

def test_open_batch_blocks_next_until_abandoned():
    workflow.next_batch()
    with pytest.raises(workflow.OpenBatch):
        workflow.next_batch()
    workflow.abandon("L0001")
    assert workflow.next_batch()["batch_id"] == "L0002"

def test_ingest_twice_refused():
    workflow.next_batch(); workflow.ingest(REPLY_L0001)
    with pytest.raises(store.AlreadyIngested):
        workflow.ingest(REPLY_L0001)
    assert len(store.read_labels()) == 3

def test_unknown_batch_refused():
    with pytest.raises(KeyError):
        workflow.ingest("BATCH,L0042\n1,0,asking,specific_info\nEND,1")
    assert store.read_labels() == []

def test_partial_reply_requeues():
    workflow.next_batch(); workflow.ingest("BATCH,L0001\n1,0,asking,specific_info\n2,1,doing,computer_programming\nEND,2")
    assert workflow.next_batch()["n"] == 1

def test_gen_loop_and_incomplete_cell():   # one gen phase over cells-train holding the two smoke cells
    out = workflow.next_batch()
    assert out["batch_id"] == "G0001" and out["n"] == 2
    rep = workflow.ingest(cut_block(SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001"), "c0002", "claude"))
    assert sorted(i.item_id for i in store.read_pool("synthetic-train")) == [f"syn-c0001-{p}" for p in sorted(t.PLATFORMS)]
    assert rep["missing"] == ["c0002"] and workflow.next_batch()["n"] == 1

def test_repeats_come_back_later(monkeypatch):   # one label phase: real-train, target "all", a frozen 40-item pool
    monkeypatch.setattr(label_batches, "MAX_LABEL_ITEMS", 5)
    while True:
        try:
            out = workflow.next_batch()
        except workflow.AllDone:
            break
        workflow.ingest(fake_reply(out["batch_id"], out["n"]))
    labels = store.read_labels()
    first = {l.item_id: int(l.batch_id[1:]) for l in labels if not l.is_repeat}
    repeats = [l for l in labels if l.is_repeat]
    assert {r.item_id for r in repeats} == store.repeat_set(store.read_pool("real-train")) and len(repeats) == 2
    assert all(int(r.batch_id[1:]) > first[r.item_id] for r in repeats)

def test_clipboard_with_prompt_refused():
    workflow.next_batch()
    with pytest.raises(ValueError, match="prompt"):
        workflow.ingest("I need you to label a batch ...")
```

- [ ] **Step 2: Run them and see them fail.** `cd train && conda run -n chat-classifier python -m pytest tests/test_workflow.py -q`. Expected: FAIL.

- [ ] **Step 3: Implement `workflow.py`, the subcommands and `bin/paste` (`chmod +x`).** The CLI prints each exception's message in one line and exits 1. A label phase is complete when its targets are met and no repeats of its pools are outstanding.

- [ ] **Step 4: Run the whole suite.** `cd train && conda run -n chat-classifier python -m pytest -q`. Expected: all passed.

- [ ] **Step 5: Write the README paste guide.** Cover:
  - one-time setup (env, `python -m chatcls wildchat`, the home quantile script, `python -m chatcls cells`);
  - the loop: `./bin/paste next --copy`, paste into a new temporary chat in ChatGPT's "medium" mode, press the copy button on the reply's code block, `./bin/paste ingest`;
  - what each error means, and `abandon`;
  - the phase order and the rough paste counts from the spec's Effort section.

- [ ] **Step 6: Commit (ask first)**: `git commit -m "Add the paste loop: next, ingest, status and abandon"`

---

### Task 8: Dry run with the user

No new code. It checks the loop against real ChatGPT before the user commits hours to it.

- [ ] **Step 1:** `./bin/paste status`. Expected: phase `gen-train`, 0 of 400 cells.
- [ ] **Step 2:** `./bin/paste next --copy` makes `G0001`. The user pastes it into a new temporary chat in ChatGPT "medium", copies the reply with the code block's copy button, then runs `./bin/paste ingest`. Expected: 5 cells accepted (up to 20 chats); warnings listed, if any.
- [ ] **Step 3:** `./bin/paste next --copy --phase label-train` makes `L0001`, a full label batch of real WildChat items. Expected:
  - ChatGPT takes the paste whole: the reply's `END,` count equals the item count;
  - `ingest` reports 0 missing.

  If ChatGPT cut the paste, turned it into an attachment it misread, or dropped rows, lower `MAX_PASTE_CHARS` and repeat.
- [ ] **Step 4:** Record in the spec's Smoke tests paragraph:
  - items per paste for WildChat and for synthetic batches;
  - the paste size that worked;
  - minutes per paste.

  Update the Effort section if the numbers moved.
- [ ] **Step 5:** Ask the user to review the branch, then open a PR that closes the issue (rule 2: ask before pushing or opening it).
