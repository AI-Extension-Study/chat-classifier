"""v3's synthetic chats: each split's cell pool, the generator job that sends it, and the chats that come back.

RUNS fixes each split's run: the training cells go to DeepSeek flash on budget line 1, the test cells to Claude Sonnet
5.5 on line 4 (Claude Haiku 5.5 refused to write them, twice; the controller's ruling, 2026-12-03), each with its own
template (TEMPLATES), cell pool and chat pool. make_job puts cells.CELLS_PER_PASTE cells in each paste, P0001, P0002,
...; a paste's id is also its batch id, the one its reply must name. Every send goes through jobs.run_job, which spends
only from the job's line (v3-gen in v3/cli.py). collect reads each paste's best try (jobs.best_text with check) and
rewrites the job's results.jsonl, one line per chat; freeze turns results.jsonl into the chat pool, once.

A need's four versions stay on one side of every split. A cell is drawn for one split and frozen in that split's cell
pool; a job's pastes hold only its own pool's cells; the parser keeps only the versions of a paste's own cells; and
dev is drawn by cell (pools.unit_of), so no cell has a version on two sides. Each chat's item carries the need it was
written for as intended, which no label paste shows (items.render_item shows the turns only).
"""

import hashlib
import json
import platform
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

from chatcls import api_run, store, taxonomy
from chatcls.gen_replies import GenChat, parse_gen_reply
from chatcls.items import Item, Turn
from chatcls.taxonomy import PLATFORMS, REPO_ROOT
from chatcls.v3 import budget, cells, jobs
from chatcls.v3.cells import Cell
from chatcls.v3.labels import MAIN_LABELS
from chatcls.v3.pools import CELLS_TEST, CELLS_TRAIN, SYNTHETIC_TEST, SYNTHETIC_TRAIN

TEMPLATES = {"train": "v3-generate-prompt.txt", "test": "v3-generate-prompt.test.txt"}
RUNS = {"train": {"job": "gen-train", "provider": "deepseek", "model": "deepseek-flash", "line": 1, "cells": CELLS_TRAIN,
                  "pool": SYNTHETIC_TRAIN, "seed": 301},
        "test": {"job": "gen-test", "provider": "anthropic", "model": "claude-sonnet-5-5", "line": 4, "cells": CELLS_TEST,
                 "pool": SYNTHETIC_TEST, "seed": 302}}
N_TRAIN_CELLS = 2000           # the test size is set after the pilot, by its simulation (v3-cells --n)
# The cells' inputs: v1's persona, life area and style lists, and the per-platform length quantiles (aggregates only,
# the one thing from the study's exports in this repo); cells.STRATA_FILE gives the needs' strata.
CELL_VALUES = REPO_ROOT / "train" / "config" / "cell_values.json"
PLATFORM_LENGTHS = REPO_ROOT / "train" / "config" / "platform_lengths.json"
# collect's warning for a chat that names a label: the templates forbid it, since the voters would read the name.
NAMES_A_LABEL = "the chat names a label, which the voters would see:"
_LABEL_NAME = re.compile(r"\b(" + "|".join(MAIN_LABELS) + r")\b", re.IGNORECASE)


def _run(split: str) -> dict:
    if split not in RUNS:
        raise ValueError(f"split {split!r} is not train or test")
    return RUNS[split]


def _frozen(pool: str) -> bool:
    return store._pool_path(pool).exists()


def freeze_cells(split: str, n: int) -> Path:
    """Draw n cells for split with its seed (make_cells), freeze them as its cell pool, and record under v3_cells in
    MANIFEST.json the split, seed, size and sha256 of the three inputs. The bytes hashed are the bytes parsed.

    The test split takes whole rounds of the strata only (20 cells with v3_cells.json), so every label and the
    Commercial share come out exact (controller's ruling, 2026-12-02); a training size may end in part of a round.
    Raises ValueError for another split, an n that is not a whole number from 1 up, or a test n that is not whole
    rounds (naming the nearest sizes that are), and PoolExists if the pool is frozen.
    """
    run = _run(split)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n {n!r}: give the number of cells, a whole number from 1 up")
    inputs = {"cell_values": CELL_VALUES, "platform_lengths": PLATFORM_LENGTHS, "strata": cells.STRATA_FILE}
    data = {name: path.read_bytes() for name, path in inputs.items()}
    strata = json.loads(data["strata"])["strata"]
    one_round = len(cells.slots(strata))
    if split == "test" and n % one_round:
        below = n - n % one_round
        sizes = [size for size in (below, below + one_round) if size > 0]
        raise ValueError(f"the synthetic test takes whole rounds of the strata, {one_round} cells each, so that every "
                         f"label and the Commercial share come out exact; {n} is not: use {' or '.join(map(str, sizes))}")
    drawn = cells.make_cells(n, split, run["seed"], json.loads(data["cell_values"]), json.loads(data["platform_lengths"]),
                             strata)
    path = store.freeze_records(run["cells"], [cells.cell_to_dict(cell) for cell in drawn])
    store.record_manifest("v3_cells", {run["cells"]: {
        "split": split, "seed": run["seed"], "n": n,
        **{f"{name}_sha256": hashlib.sha256(raw).hexdigest() for name, raw in data.items()},
        # random.Random draws the cells, so the Python version is the one that matters for a rebuild.
        "versions": {"python": platform.python_version()}}})
    return path


def make_job(split: str) -> str:
    """The split's generator job, made from its frozen cell pool if it is not there yet; returns its name. Each paste
    holds up to CELLS_PER_PASTE cells in the pool's order and is built with the split's template, its id (P0001, ...)
    as its batch id. Making it again with the same cells and template gives the same job (jobs.create_job). Raises
    ValueError when the cell pool is not frozen or holds a cell of another split."""
    run = _run(split)
    try:
        rows = store.read_records(run["cells"])
    except FileNotFoundError:
        raise ValueError(f"{run['cells']} is not frozen yet: ./bin/paste v3-cells --split {split} draws it") from None
    drawn = [cells.cell_from_dict(row) for row in rows]
    strays = [cell.cell_id for cell in drawn if cell.split != split]
    if strays:
        raise ValueError(f"{run['cells']} holds cells of another split: {_some(strays)}")
    template = taxonomy.load_prompt(TEMPLATES[split])
    pastes = []
    for k in range(0, len(drawn), cells.CELLS_PER_PASTE):
        chunk = drawn[k:k + cells.CELLS_PER_PASTE]
        paste_id = f"P{k // cells.CELLS_PER_PASTE + 1:04d}"
        pastes.append({"id": paste_id, "kind": "gen", "paste": cells.build_gen_paste(paste_id, chunk, template),
                       "cells": [cells.cell_to_dict(cell) for cell in chunk]})
    jobs.create_job(run["job"], line=run["line"], provider=run["provider"], model=run["model"], kind="gen",
                    template=TEMPLATES[split], pastes=pastes)
    return run["job"]


def check(paste: dict, text: str) -> tuple[bool, str, int]:
    """Whether a reply to the paste has every cell whole (each platform a valid chat or a SKIP line), why not, and how
    many cells it has whole; -1 when parse_gen_reply finds it fatal (empty, the prompt itself, another batch's reply).
    The paste's id is its batch id."""
    reply = parse_gen_reply(text, paste["id"], [cells.cell_from_dict(row) for row in paste["cells"]])
    if reply.fatal:
        return False, reply.fatal, -1
    incomplete = len(reply.incomplete_cells)
    return not incomplete, f"{incomplete} cells incomplete" if incomplete else "", len(paste["cells"]) - incomplete


def collect(split: str) -> dict:
    """Read each paste's best try (jobs.best_text with check) and rewrite the job's results.jsonl from them: one line
    per chat, {cell_id, platform, turns, paste, try, model}, pastes in job order, each reply's chats in the parser's
    order. The file is written only when its bytes change, so a second call with no new replies changes nothing.

    Returns {"accepted": the whole cells' ids, "incomplete": the other cells' ids (a paste with no usable try gives
    all its cells), "skips": (cell id, platform) of the SKIP lines, "warnings": the parser's, then one for each chat
    whose text (any turn, any case) holds a main label's name, NAMES_A_LABEL and the names in MAIN_LABELS' order,
    "chats": the GenChats}, each in job order. A warning never drops a chat."""
    run = _run(split)
    name = run["job"]
    job = jobs.read_job(name)
    folder = jobs.jobs_root() / name
    log = api_run.read_log(folder / "log.jsonl")
    found: dict[str, list] = {"accepted": [], "incomplete": [], "skips": [], "warnings": [], "chats": []}
    rows = []
    for paste in job["pastes"]:
        drawn = [cells.cell_from_dict(row) for row in paste["cells"]]
        text = jobs.best_text(name, paste["id"], check)
        if text is None:
            found["incomplete"] += [cell.cell_id for cell in drawn]
            continue
        entry = _try_of(folder, paste["id"], log.get(paste["id"], []), text)
        reply = parse_gen_reply(text, paste["id"], drawn)
        incomplete = set(reply.incomplete_cells)
        found["accepted"] += [cell.cell_id for cell in drawn if cell.cell_id not in incomplete]
        found["incomplete"] += reply.incomplete_cells
        found["skips"] += reply.skips
        found["warnings"] += reply.warnings
        for chat in reply.chats:
            named = {word.lower() for turn in chat.turns for word in _LABEL_NAME.findall(turn.text)}
            if named:
                names = ", ".join(label for label in MAIN_LABELS if label in named)
                found["warnings"].append(f"{chat.cell_id} {chat.platform}: {NAMES_A_LABEL} {names}")
        found["chats"] += reply.chats
        rows += [{"cell_id": chat.cell_id, "platform": chat.platform,
                  "turns": [{"role": turn.role, "text": turn.text} for turn in chat.turns],
                  "paste": paste["id"], "try": entry["try"], "model": entry.get("model")} for chat in reply.chats]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    path = folder / "results.jsonl"
    if not (path.exists() and path.read_bytes() == data):
        with store._replacing(path) as tmp:
            tmp.write_bytes(data)
    return found


def _try_of(folder: Path, paste_id: str, entries: list[dict], text: str) -> dict:
    """The log entry of the try whose reply is text. Of tries with the same reply, the last, as api_run.best_last puts
    the last of equals last."""
    for entry in reversed(entries):
        path = folder / f"{paste_id}.{entry['try']}.txt"
        if path.exists() and path.read_text(encoding="utf-8") == text:
            return entry
    raise ValueError(f"no try of {paste_id} in {folder} holds the reply chosen for it; did a reply file change?")


def chats_to_items(chats: Sequence[GenChat], cells: Sequence[Cell], generator: str) -> list[Item]:
    """One item per chat: id syn-<cell id>-<platform>, source synthetic, the cell's need as intended ({"main",
    "commercial"}), never shown to the voters, and meta {"generator": generator}. Raises ValueError for a chat whose
    cell is not among cells."""
    by_id = {cell.cell_id: cell for cell in cells}
    items = []
    for chat in chats:
        if chat.cell_id not in by_id:
            raise ValueError(f"chat {chat.cell_id} {chat.platform}: {chat.cell_id} is not among the cells given")
        need = by_id[chat.cell_id].need
        items.append(Item(f"syn-{chat.cell_id}-{chat.platform}", "synthetic", chat.platform, chat.turns,
                          {"main": need.main, "commercial": need.commercial}, {"generator": generator}))
    return items


def freeze(split: str, partial: bool = False) -> Path:
    """Freeze the split's chat pool (v3-synthetic-train or v3-synthetic-test) once, from the job's results.jsonl, which
    collect rewrites first; record it under v3_synthetic in MANIFEST.json. Each item's generator is the job's model.
    The job's line is held throughout, so no run adds replies while the pool is read.

    Raises PoolExists when the pool is frozen, LineBusy while a run holds the line, ValueError while one of the job's
    batches is out or a create may have made one (jobs._batches_out), partial or not, since those chats are paid for
    and the batch's reserve stays held until a run collects it, and ValueError when a paste is unfinished (no try
    passed and fewer than api_run.TRIES tries) unless partial: then the pool takes what the finished and unfinished
    pastes have, and their missing cells never join it, since a frozen pool is never rewritten."""
    run = _run(split)
    if _frozen(run["pool"]):
        raise store.PoolExists(f"{run['pool']} is frozen already, and a frozen pool is never rewritten")
    with budget.line_lock(run["line"]):
        return _freeze(split, run, partial)


def _freeze(split: str, run: dict, partial: bool) -> Path:
    name, pool = run["job"], run["pool"]
    job = jobs.read_job(name)
    folder = jobs.jobs_root() / name
    drawn = [cells.cell_from_dict(row) for paste in job["pastes"] for row in paste["cells"]]
    strays = [cell.cell_id for cell in drawn if cell.split != split]
    if strays:
        raise ValueError(f"job {name} holds cells of another split: {_some(strays)}")
    if jobs._batches_out(folder):
        raise ValueError(f"job {name} has a batch out (its results not all logged) or a create that may have made one: "
                         f"its chats are paid for, and its reserve stays held on line {job['line']} until a run collects "
                         f"it. Collect it first with ./bin/paste v3-gen --split {split} --budget 0, which sends nothing "
                         "new, then freeze")
    log = api_run.read_log(folder / "log.jsonl")
    unfinished = [paste["id"] for paste in job["pastes"] if not api_run.finished(log.get(paste["id"], []))]
    if unfinished and not partial:
        pastes = "paste is" if len(unfinished) == 1 else "pastes are"
        raise ValueError(f"job {name}: {len(unfinished)} {pastes} unfinished ({_some(unfinished)}); send them with "
                         f"./bin/paste v3-gen --split {split}, or freeze what there is with --partial")
    found = collect(split)
    lines = (folder / "results.jsonl").read_text(encoding="utf-8").split("\n")
    chats = [GenChat(row["cell_id"], row["platform"], tuple(Turn(turn["role"], turn["text"]) for turn in row["turns"]))
             for row in (json.loads(line) for line in lines if line)]
    items = chats_to_items(chats, drawn, job["model"])
    path = store.freeze_pool(pool, items)
    by_platform = Counter(item.platform for item in items)
    by_label = Counter((item.intended["main"], item.platform) for item in items)
    store.record_manifest("v3_synthetic", {pool: {
        "job": name, "line": job["line"], "provider": job["provider"], "model": job["model"],
        "template": job["template"], "template_sha256": job["template_sha256"], "cells_pool": run["cells"],
        "cells": len(drawn), "accepted_cells": len(found["accepted"]), "incomplete_cells": len(found["incomplete"]),
        "skips": len(found["skips"]), "chats": len(items),
        "chats_by_platform": {chatbot: by_platform[chatbot] for chatbot in PLATFORMS},
        # Per intended main label, since SKIP lines and incomplete cells can leave one label short on one platform.
        "chats_by_main_and_platform": {label: {chatbot: by_label[(label, chatbot)] for chatbot in PLATFORMS}
                                       for label in MAIN_LABELS},
        "unfinished_pastes": len(unfinished)}})
    return path


def _some(ids: Sequence[str], k: int = 5) -> str:
    """The first k ids, for a message that stays one line."""
    return ", ".join(ids[:k]) + (f" and {len(ids) - k} more" if len(ids) > k else "")
