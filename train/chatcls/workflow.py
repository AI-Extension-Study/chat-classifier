"""The paste loop: the next batch to paste into ChatGPT, its reply read into the store, and progress.

The phases in train/config/phases.json ($CHATCLS_PHASES if set) run in order; a phase starts once the
ones before it are complete. A gen phase has ChatGPT write chats for the cells of a frozen cells pool,
GEN_CELLS_PER_BATCH cells a batch, and appends them to an item pool; it is complete when closed batches
have accepted every cell. A label phase labels each of its pools up to its target ("all" is every item
in the pool), plus the repeats: the ids of store.repeat_set that get a second label in a later batch.
It is complete when every target is met and no repeat is waiting. One batch is open at a time.

An item or cell that keeps failing is set aside, so it cannot stall its phase. A reply that leaves one
missing gives it a strike, but only when the item or cell failed on its own: the reply has its END
line and stored something else, or the batch held nothing else. A reply that stores nothing from a
batch of two or more is refused instead. Two strikes set the item or cell aside; `skip` sets one
aside by hand and `unskip` puts one back. No batch takes a set-aside id, and an "all" target counts
only the ids not set aside.
"""

import hashlib
import json
import os
import random
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from chatcls import label_batches, store
from chatcls.cells import GEN_CELLS_PER_BATCH, build_gen_batch, cell_from_dict
from chatcls.gen_replies import cell_id_of, chats_to_items, parse_gen_reply
from chatcls.items import Item
from chatcls.stats import cohen_kappa
from chatcls.taxonomy import GROUP_OF, PLATFORMS, PROMPT_OPENINGS, REPO_ROOT, load_prompt

PHASES_FILE = REPO_ROOT / "train" / "config" / "phases.json"
LABEL_TEMPLATE = "label-batch-prompt.txt"
LABELLER = "chatgpt-medium"
REPEAT_GAP = 3          # a repeat comes at least this many batches after the item's first label
KAPPA_MIN_PAIRS = 30
KAPPA_LATEST = 50       # kappa over the latest pairs too, so drift shows against the overall value
# pbcopy and pbpaste encode text by the locale. With none set, as in a bare `conda run`, they use
# MacRoman and garble every character outside ASCII (checked on the find pasteboard, 2026-11-30).
CLIPBOARD_ENV = {"LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"}
_PHASE_KEYS = {"gen": {"name", "kind", "cells", "pool", "template"}, "label": {"name", "kind", "pools"}}


class OpenBatch(Exception):
    """A batch is open: its reply is ingested, or the batch abandoned, before the next one is made."""


class AllDone(Exception):
    """Every phase is complete."""


def load_phases() -> list[dict]:
    """The phases, in order, from $CHATCLS_PHASES if set and not empty, else train/config/phases.json."""
    path = Path(os.environ.get("CHATCLS_PHASES") or PHASES_FILE)
    phases = json.loads(path.read_text(encoding="utf-8"))
    names = [phase.get("name") for phase in phases]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: a phase name appears twice")
    for phase in phases:
        keys = _PHASE_KEYS.get(phase.get("kind"))
        if keys is None or set(phase) != keys:
            raise ValueError(f"{path}: phase {phase.get('name')!r} must have exactly the keys "
                             f"{sorted(_PHASE_KEYS['gen'])} (gen) or {sorted(_PHASE_KEYS['label'])} (label)")
        if phase["kind"] == "label":
            bad = [pool for pool, target in phase["pools"].items()
                   if target != "all" and not (type(target) is int and target > 0)]
            if not phase["pools"] or bad:
                raise ValueError(f"{path}: phase {phase['name']} needs pools whose targets are a positive "
                                 f"number or \"all\"; check {', '.join(bad) or 'its pools'}")
    return phases


# Where each phase stands

@dataclass(frozen=True)
class _LabelPool:
    name: str
    target: int | str       # as phases.json gives it
    items: list[Item]
    labelled: set[str]      # ids with a first label
    remaining: int          # first labels still to take before the target is met
    waiting: list[str]      # repeat-set ids labelled once and not set aside, in pool order: the repeats to come
    repeated: int           # ids with their second label
    aside: dict[str, str]   # set-aside ids, and why


@dataclass(frozen=True)
class _LabelPhase:
    phase: dict
    pools: list[_LabelPool]

    @property
    def complete(self) -> bool:
        return all(pool.remaining == 0 and not pool.waiting for pool in self.pools)


@dataclass(frozen=True)
class _GenPhase:
    phase: dict
    cells: list[dict]       # the cells pool's rows, in pool order
    done: set[str]          # cells accepted by a closed batch, all four versions there as chats or SKIPs
    skips: int              # SKIP lines in those batches
    aside: dict[str, str]   # set-aside cell ids, and why

    @property
    def left(self) -> list[dict]:
        return [row for row in self.cells if row["cell_id"] not in self.done and row["cell_id"] not in self.aside]

    @property
    def complete(self) -> bool:
        return not self.left


def _state(phase: dict, phases: list[dict], labels: list[store.LabelRecord],
           aside: dict[str, dict[str, str]]) -> _LabelPhase | _GenPhase:
    if phase["kind"] == "gen":
        # Done cells come from the batch records, not from the pool: a cell given four SKIP lines
        # has no chats, and would otherwise be sent again forever.
        records = [store.load_manifest(batch_id) for batch_id in store.batch_ids() if batch_id.startswith("G")]
        closed = [r for r in records if r.get("cells") == phase["cells"] and r.get("ingested_at") is not None]
        done = {cell_id for record in closed for cell_id in record["accepted_cell_ids"]}
        return _GenPhase(phase, store.read_records(phase["cells"]), done, sum(len(r["skips"]) for r in closed),
                         aside.get(phase["cells"], {}))
    # A gen phase's item pool has no file before its first generator batch, and reads as empty then.
    appendable = {other["pool"] for other in phases if other["kind"] == "gen"}
    next_seq = _number(store.next_batch_id("label"))
    pools = []
    for name, target in phase["pools"].items():
        items = store.read_pool(name, missing_ok=name in appendable)
        ids = {item.item_id for item in items}
        own_aside = aside.get(name, {})
        labelled = {label.item_id for label in labels if not label.is_repeat and label.item_id in ids}
        repeated = {label.item_id for label in labels if label.is_repeat and label.item_id in ids}
        if target == "all":
            # A set-aside item may hold a first label (its repeat failed, or it was skipped after its
            # label), so "all" counts the items still to label rather than the pool size less the labels.
            remaining = sum(1 for i in ids if i not in labelled and i not in own_aside)
        else:
            remaining = max(target - len(labelled), 0)
        # With gap 0 every repeat-set id labelled once is due, since its first label's batch is closed
        # and so numbered below the next batch.
        waiting = [i for i in store.due_repeats(items, labels, next_seq, gap=0) if i not in own_aside]
        pools.append(_LabelPool(name, target, items, labelled, remaining, waiting, len(repeated), own_aside))
    return _LabelPhase(phase, pools)


def _states(phases: list[dict], labels: list[store.LabelRecord],
            aside: dict[str, dict[str, str]]) -> Iterator[_LabelPhase | _GenPhase]:
    """Each phase's state, in order. A generator, so next_batch reads no pool past the current phase."""
    return (_state(phase, phases, labels, aside) for phase in phases)


# The next batch

def next_batch(copy: bool = False, phase: str | None = None) -> dict:
    """Make the next batch of the current phase (or of the phase named), save its paste and record,
    and return {"batch_id", "kind", "pool", "n", "chars"}: n counts items for a label batch and cells
    for a generator batch. copy also puts the paste on the clipboard.

    Raises ValueError for an unknown or complete phase name, OpenBatch while a batch is open, and
    AllDone when every phase is complete.
    """
    phases = load_phases()
    names = [p["name"] for p in phases]
    if phase is not None and phase not in names:
        raise ValueError(f"no phase {phase!r}; the phases are {', '.join(names)}")
    open_ids = store.open_batches()
    if open_ids:
        raise OpenBatch(f"batch {open_ids[0]} is open: ingest its reply, or abandon it "
                        f"(./bin/paste abandon {open_ids[0]})")
    labels = store.read_labels()
    aside = set_aside()
    if phase is None:
        state = next((s for s in _states(phases, labels, aside) if not s.complete), None)
        if state is None:
            raise AllDone("every phase is complete")
    else:
        state = _state(phases[names.index(phase)], phases, labels, aside)
        if state.complete:
            raise ValueError(f"phase {phase} is complete")
    batch_id, paste, record = _gen_batch(state) if isinstance(state, _GenPhase) else _label_batch(state, labels)
    store.save_batch(batch_id, paste, record)
    if copy:
        subprocess.run(["pbcopy"], input=paste.encode("utf-8"), check=True, env={**os.environ, **CLIPBOARD_ENV})
    n = len(record["cell_ids"] if record["kind"] == "gen" else record["item_ids"])
    return {"batch_id": batch_id, "kind": record["kind"], "pool": record["pool"], "n": n, "chars": len(paste)}


def _label_batch(state: _LabelPhase, labels: list[store.LabelRecord]) -> tuple[str, str, dict]:
    # The pool with the most first labels left to take; max keeps the first of a tie, the pool listed
    # first in phases.json. Once no pool has any left, the first with repeats waiting.
    pool = max((p for p in state.pools if p.remaining or p.waiting), key=lambda p: p.remaining)
    batch_id = store.next_batch_id("label")
    # Read at call time, not bound at import as build_label_batch's defaults are.
    limits = {"max_items": label_batches.MAX_LABEL_ITEMS, "max_chars": label_batches.MAX_PASTE_CHARS}
    # A repeat waits REPEAT_GAP batches after its first label. Once the pool has no first labels left
    # to take, all its waiting repeats are due at once, since no later batch of new items would come
    # to carry them. Every batch is a new temporary chat, so ChatGPT cannot remember the first label.
    gap = REPEAT_GAP if pool.remaining else 0
    by_id = {item.item_id: item for item in pool.items}
    # A batch holds at most one version of a synthetic cell, repeats included: side by side, the most
    # explicit version would show the labeller the need behind the terse ones, and tie their labels
    # together. Toward the end of a pool, batches shrink instead.
    due = [by_id[i] for i in store.due_repeats(pool.items, labels, _number(batch_id), gap) if i not in pool.aside]
    repeats = _one_per_cell(due, set())[:limits["max_items"]]
    # A set-aside item is passed over, so a numeric target fills from the next items in order.
    unlabelled = [item for item in _label_order(pool.items)
                  if item.item_id not in pool.labelled and item.item_id not in pool.aside]
    fresh = _one_per_cell(unlabelled, {_cell_key(item) for item in repeats})
    fresh = fresh[:min(pool.remaining, limits["max_items"] - len(repeats))]
    if not repeats and not fresh:
        raise ValueError(f"pool {pool.name} has no unlabelled items left that are not set aside, but only "
                         f"{len(pool.labelled)} of its target {pool.target} are labelled")
    template = load_prompt(LABEL_TEMPLATE)
    # Which items fit, repeats first, so the size cap never puts off a due repeat for a new item.
    _, fit = label_batches.build_label_batch(batch_id, repeats + fresh, template, **limits)
    repeats = repeats[:len(fit)]
    fresh = fresh[:len(fit) - len(repeats)]
    # The repeats go to random places among the new items, which keep their order. The draw is seeded by
    # the batch id, so the batch can be rebuilt. A paste's length does not depend on the order of its
    # items, so the same items fit again.
    slots = set(random.Random(batch_id).sample(range(len(fit)), len(repeats)))
    repeat_iter, fresh_iter = iter(repeats), iter(fresh)
    ordered = [next(repeat_iter) if k in slots else next(fresh_iter) for k in range(len(fit))]
    paste, ids = label_batches.build_label_batch(batch_id, ordered, template, **limits)
    if ids != [item.item_id for item in ordered]:
        raise RuntimeError(f"batch {batch_id}: its items fitted in one order but not in another")
    repeat_ids = {item.item_id for item in repeats}
    return batch_id, paste, {
        "kind": "label", "phase": state.phase["name"], "pool": pool.name, "template": LABEL_TEMPLATE,
        "template_sha256": _sha256(template), "created_at": _now(), "item_ids": ids,
        "repeat_ids": [item_id for item_id in ids if item_id in repeat_ids],
    }


def _cell_key(item: Item) -> tuple[str, str]:
    """The cell an item belongs to: a synthetic chat's cell, or the item itself for a real chat."""
    cell = cell_id_of(item)
    return ("cell", cell) if cell is not None else ("item", item.item_id)


def _one_per_cell(items: list[Item], taken: set[tuple[str, str]]) -> list[Item]:
    """items without those whose cell is in taken or came earlier in items. Adds the cells kept to taken."""
    kept = []
    for item in items:
        cell = _cell_key(item)
        if cell not in taken:
            taken.add(cell)
            kept.append(item)
    return kept


def _label_order(items: list[Item]) -> list[Item]:
    """The order in which label batches take new items. A real pool keeps pool order.

    The generator appends a synthetic pool cell by cell, each cell's versions together, so there the
    versions are spread out: with C cells ranked in pool order, platform p's version of the cell
    ranked r goes to slot (r + p * ceil(C / 4)) mod C, and slots are taken in order, platforms in
    PLATFORMS order within one. With four or more cells a slot holds four different cells, one per
    platform, so a batch mixes the platforms and meets a cell twice only when the pool is small.
    """
    if not any(cell_id_of(item) for item in items):
        return list(items)
    rank: dict[tuple[str, str], int] = {}
    for item in items:
        rank.setdefault(_cell_key(item), len(rank))
    step = -(-len(rank) // len(PLATFORMS))

    def slot(item: Item) -> tuple[int, int]:
        p = PLATFORMS.index(item.platform) if item.platform in PLATFORMS else 0
        return (rank[_cell_key(item)] + p * step) % len(rank), p

    return sorted(items, key=slot)


def _gen_batch(state: _GenPhase) -> tuple[str, str, dict]:
    phase = state.phase
    batch_id = store.next_batch_id("gen")
    template = load_prompt(phase["template"])
    cells = [cell_from_dict(row) for row in state.left[:GEN_CELLS_PER_BATCH]]
    return batch_id, build_gen_batch(batch_id, cells, template), {
        "kind": "gen", "phase": phase["name"], "pool": phase["pool"], "cells": phase["cells"],
        "template": phase["template"], "template_sha256": _sha256(template), "created_at": _now(),
        "cell_ids": [cell.cell_id for cell in cells],
    }


# Replies

def ingest(text: str, labeller: str = LABELLER) -> dict:
    """Store ChatGPT's reply to the open batch it names, and close the batch.

    Returns {"batch_id", "kind", "accepted", "missing", "set_aside", "skipped", "errors", "warnings"},
    and for a generator batch "added". accepted counts the labels stored (a label batch) or the cells
    accepted (a generator batch); added the chats appended to the pool, which leaves out the chats of
    accepted cells that were in the pool already, after a crash between storing and closing a batch;
    missing lists the item or cell ids the reply left without a valid row or chat, in batch order;
    set_aside those of them that are set aside now (by this reply's strike, or before), while the rest
    go back into the queue; skipped the [cell_id, platform] SKIP lines.

    Nothing is saved for text that is a prompt, is empty or has no BATCH, line (ValueError), or names
    a batch that is unknown (KeyError), abandoned (ValueError) or ingested (store.AlreadyIngested).
    Otherwise the raw reply is saved first, as the only record of the paste. A reply the parser
    refuses, or one that would store nothing from a batch of two or more, raises ValueError and leaves
    the batch open, so the batch can be pasted again; the next reply then replaces it, and the refused
    one is kept as <id>.replaced-<k>.txt.
    """
    opening = next((o for o in PROMPT_OPENINGS if text.lstrip().startswith(o)), None)
    if opening is not None:
        raise ValueError(f'this is the prompt, not ChatGPT\'s reply: it starts "{opening}". Copy the '
                         "reply with the copy button on its code block.")
    if not text.strip():
        raise ValueError("the text is empty: copy ChatGPT's reply with the copy button on its code block")
    batch_id = label_batches.find_batch_id(text)
    if batch_id is None:
        raise ValueError("no line starts with BATCH, so this is not a reply to a batch: copy the reply's "
                         "whole code block")
    record = store.load_manifest(batch_id)
    if record.get("abandoned_at") is not None:
        raise ValueError(f"batch {batch_id} was abandoned at {record['abandoned_at']}, so its reply is not stored")
    if record.get("ingested_at") is not None:
        raise store.AlreadyIngested(f"batch {batch_id} was ingested at {record['ingested_at']}; "
                                    "its reply is stored already")
    try:
        store.save_reply(batch_id, text)
    except store.AlreadyIngested:
        # The batch is open, so the reply saved before was refused. A closed batch never gets here.
        store.save_reply(batch_id, text, replace=True)
    if record["kind"] == "gen":
        return _ingest_gen(batch_id, record, text)
    return _ingest_label(batch_id, record, text, labeller)


def _refused(batch_id: str, why: str) -> ValueError:
    return ValueError(f"{batch_id}: {why}. No label or chat from it is stored, and the batch stays open: paste "
                      f"it again from {store.paste_path(batch_id)} into a new temporary chat, or abandon it.")


def _first_error(errors: list[str]) -> str:
    return errors[0] if errors else "not listed"


def _strikes_for(missing: list[str], ended: bool, stored: int, batch_size: int) -> list[str]:
    """The missing ids that take a strike: only when each failed on its own, so a reply that broke as
    a whole (cut off, split over code blocks) strikes nothing. That is when the reply has its END line
    and stored something else, or when the batch held nothing else."""
    return list(missing) if (ended and stored) or batch_size == 1 else []


def _set_aside_among(pool: str, ids: list[str]) -> list[str]:
    """The ids that are set aside now, by this reply's strikes or earlier, in the order given."""
    aside = set_aside().get(pool, {})
    return [i for i in ids if i in aside]


def _ingest_label(batch_id: str, record: dict, text: str, labeller: str) -> dict:
    item_ids = record["item_ids"]
    reply = label_batches.parse_label_reply(text, batch_id, len(item_ids))
    if reply.fatal:
        raise _refused(batch_id, reply.fatal)
    if not reply.rows and len(item_ids) > 1:
        raise _refused(batch_id, f"no row in the reply is valid; the first error is {_first_error(reply.errors)}")
    missing = [item_id for n, item_id in enumerate(item_ids, 1) if n not in reply.rows]
    now = _now()
    repeats = set(record["repeat_ids"])
    store.append_labels([
        store.LabelRecord(item_ids[n - 1], batch_id, n, row.work, row.intent, row.topic, GROUP_OF[row.topic],
                          labeller, now, item_ids[n - 1] in repeats)
        for n, row in sorted(reply.rows.items())])
    # Stored, then closed: a failure between the two leaves an open batch whose next ingest is refused
    # by append_labels, never labels stored twice. Abandoning that batch recovers, and its labels stay.
    # The strikes go in the write that closes the batch.
    store.close_batch(batch_id, now, {"strikes": _strikes_for(missing, reply.ended, len(reply.rows), len(item_ids))})
    return {"batch_id": batch_id, "kind": "label", "accepted": len(reply.rows), "missing": missing,
            "set_aside": _set_aside_among(record["pool"], missing),
            "skipped": [], "errors": reply.errors, "warnings": []}


def _ingest_gen(batch_id: str, record: dict, text: str) -> dict:
    rows = {row["cell_id"]: row for row in store.read_records(record["cells"])}
    cells = [cell_from_dict(rows[cell_id]) for cell_id in record["cell_ids"]]
    reply = parse_gen_reply(text, batch_id, cells)
    if reply.fatal:
        raise _refused(batch_id, reply.fatal)
    accepted = [cell_id for cell_id in record["cell_ids"] if cell_id not in reply.incomplete_cells]
    if not accepted and len(cells) > 1:
        raise _refused(batch_id, f"no cell in the reply is complete; the first error is {_first_error(reply.errors)}")
    # A crash between the append and the close leaves the chats in the pool and the batch open. So a
    # cell whose chats are in the pool already counts as accepted and keeps those chats, whether this
    # is the same reply ingested again or a reply to a later batch with the same cells, and the four
    # versions of a cell always come from one reply.
    pool, errors = record["pool"], list(reply.errors)
    earlier = _chats_by_cell(store.read_pool(pool, missing_ok=True))
    mine = _chats_by_cell(chats_to_items(reply.chats, cells))
    new = []
    for cell_id in accepted:
        if cell_id not in earlier:
            new += mine.get(cell_id, {}).values()
        elif earlier[cell_id] != mine.get(cell_id, {}):
            errors.append(f"{cell_id}: its chats are in {pool} already, from an earlier reply, and differ from "
                          "this reply's; the pool keeps the earlier ones")
    store.append_pool_items(pool, new)
    skips = [[cell_id, platform] for cell_id, platform in reply.skips]
    strikes = _strikes_for(reply.incomplete_cells, reply.ended, len(accepted), len(cells))
    store.close_batch(batch_id, _now(), {"accepted_cell_ids": accepted, "skips": skips, "strikes": strikes})
    return {"batch_id": batch_id, "kind": "gen", "accepted": len(accepted), "added": len(new),
            "missing": reply.incomplete_cells, "set_aside": _set_aside_among(record["cells"], reply.incomplete_cells),
            "skipped": skips, "errors": errors, "warnings": reply.warnings}


def _chats_by_cell(chats: list[Item]) -> dict[str, dict[str, Item]]:
    """cell id -> {item id: item} for synthetic chats."""
    found: dict[str, dict[str, Item]] = {}
    for item in chats:
        found.setdefault(cell_id_of(item) or item.item_id, {})[item.item_id] = item
    return found


def abandon(batch_id: str) -> None:
    """Give up an open batch: its items or cells go back into the queue, and a reply to it is refused."""
    store.abandon_batch(batch_id)


# Set-aside items and cells

def _strikes() -> dict[tuple[str, str], list[str]]:
    """(pool, id) -> the closed batches whose reply struck it, oldest first. The pool is a label batch's
    item pool, or a generator batch's cells pool. Batches close in the order they are made, since one
    batch is open at a time, so the list is in the order the strikes came."""
    found: dict[tuple[str, str], list[str]] = {}
    for batch_id in store.batch_ids():
        record = store.load_manifest(batch_id)
        if record.get("ingested_at") is None or not record.get("strikes"):
            continue
        pool = record["cells"] if record["kind"] == "gen" else record["pool"]
        for struck in record["strikes"]:
            found.setdefault((pool, struck), []).append(batch_id)
    return found


def set_aside() -> dict[str, dict[str, str]]:
    """pool -> {id: why} for every set-aside item (in a label pool) and cell (in a cells pool).

    An id is set aside when its latest record in data/set_aside.jsonl is a skip, or when it has two
    strikes more than that record counted (an unskip records the strikes it had, so strikes before it
    no longer count). Pools with nothing set aside are left out. The evaluation reports these per
    pool, since they are a selection on the frozen test samples.
    """
    strikes = _strikes()
    latest = {(record["pool"], record["id"]): record for record in store.read_set_aside()}
    found: dict[str, dict[str, str]] = {}
    for pool, set_id in sorted(set(strikes) | set(latest)):
        record = latest.get((pool, set_id))
        hits = strikes.get((pool, set_id), [])
        if record is not None and record["set_aside"]:
            why = f"skipped in {record['batch_id']}"
        else:
            since = hits[record["strikes"]:] if record is not None else hits
            if len(since) < 2:
                continue
            why = "failed in " + ", ".join(since)
        found.setdefault(pool, {})[set_id] = why
    return found


def skip(batch_id: str, n: int) -> dict:
    """Set aside the item or cell numbered n in the batch's paste: the <<<ITEM n>>> number of a label
    batch, the n-th CELL of a generator batch. Works on an open, abandoned or closed batch.

    For a batch ChatGPT refuses because of one item: skip the item, abandon the batch, then make the
    next one. Returns {"id", "pool", "open"}, open telling whether the batch still needs abandoning.
    Raises KeyError for an unknown batch and ValueError for an n outside the batch.
    """
    record = store.load_manifest(batch_id)
    gen = record["kind"] == "gen"
    ids = record["cell_ids"] if gen else record["item_ids"]
    if not 1 <= n <= len(ids):
        raise ValueError(f"{batch_id} has {len(ids)} {'cells' if gen else 'items'}, numbered 1 to {len(ids)}; "
                         f"there is no {n}")
    pool, set_id = (record["cells"] if gen else record["pool"]), ids[n - 1]
    store.append_set_aside([{"pool": pool, "id": set_id, "set_aside": True,
                             "strikes": len(_strikes().get((pool, set_id), [])), "batch_id": batch_id, "n": n,
                             "at": _now()}])
    return {"id": set_id, "pool": pool,
            "open": record.get("ingested_at") is None and record.get("abandoned_at") is None}


def unskip(set_id: str) -> list[str]:
    """Put a set-aside item or cell back in the queue, whether `skip` or two strikes set it aside; it
    then needs two new strikes to be set aside again. Returns the pools it is back in (one, unless two
    pools share the id). Raises ValueError if it is not set aside."""
    pools = [pool for pool, ids in set_aside().items() if set_id in ids]
    if not pools:
        raise ValueError(f"{set_id} is not set aside")
    strikes = _strikes()
    store.append_set_aside([{"pool": pool, "id": set_id, "set_aside": False,
                             "strikes": len(strikes.get((pool, set_id), [])), "batch_id": None, "n": None,
                             "at": _now()} for pool in pools])
    return pools


def read_clipboard() -> str:
    """The clipboard's text, from pbpaste."""
    out = subprocess.run(["pbpaste"], capture_output=True, check=True, env={**os.environ, **CLIPBOARD_ENV})
    return out.stdout.decode("utf-8")


# Progress

def status() -> str:
    """Each phase's progress, the open batch, what is set aside, the labeller's agreement with itself on
    the repeats, and how often a synthetic chat's labelled topic group is the one it was written for."""
    phases = load_phases()
    labels = store.read_labels()
    aside = set_aside()
    states = list(_states(phases, labels, aside))
    current = next((s.phase["name"] for s in states if not s.complete), None)
    lines = [f"Current phase: {current}" if current else "Every phase is complete."]
    lines += [_progress_line(state) for state in states]
    open_ids = store.open_batches()
    lines.append(f"Open batch: {open_ids[0]}: ingest its reply, or abandon it" if open_ids else "Open batch: none")
    return "\n".join(lines + _aside_lines(aside) + _agreement(labels) + _intended(states, labels))


def _set_aside_count(aside: dict[str, str]) -> str:
    return f" ({len(aside)} set aside)" if aside else ""


def _progress_line(state: _LabelPhase | _GenPhase) -> str:
    name = state.phase["name"]
    if isinstance(state, _GenPhase):
        pool = state.phase["pool"]
        chats = len(store.read_pool(pool, missing_ok=True))
        done = len(state.done & {row["cell_id"] for row in state.cells})
        return (f"{name}: {done} of {len(state.cells)} cells done{_set_aside_count(state.aside)}; {chats} chats and "
                f"{state.skips} SKIP lines in {pool}")
    targets = ", ".join(f"{p.name} {len(p.labelled)} of {f'all {len(p.items)}' if p.target == 'all' else p.target}"
                        f"{_set_aside_count(p.aside)}" for p in state.pools)
    repeated = sum(p.repeated for p in state.pools)
    waiting = sum(len(p.waiting) for p in state.pools)
    return f"{name}: labelled {targets}; repeats {repeated} done, {waiting} waiting"


def _aside_lines(aside: dict[str, dict[str, str]]) -> list[str]:
    if not aside:
        return ["Set aside: none"]
    lines = [f"Set aside: {sum(len(ids) for ids in aside.values())} (./bin/paste unskip ID puts one back)"]
    for pool, ids in sorted(aside.items()):
        lines.append(f"  {pool} {len(ids)}: " + ", ".join(f"{set_id} ({why})" for set_id, why in sorted(ids.items())))
    return lines


def _agreement(labels: list[store.LabelRecord]) -> list[str]:
    first: dict[str, store.LabelRecord] = {}
    pairs = []
    for label in labels:    # in the order written, so the last pairs are the latest
        if not label.is_repeat:
            first.setdefault(label.item_id, label)
        elif label.item_id in first:
            pairs.append((first[label.item_id], label))
    if len(pairs) < KAPPA_MIN_PAIRS:
        return [f"Repeat pairs: {len(pairs)}. Kappa is shown from {KAPPA_MIN_PAIRS} pairs."]
    latest = pairs[-KAPPA_LATEST:]
    lines = [f"Repeat pairs: {len(pairs)}. Cohen's kappa over all pairs / the latest {len(latest)}:"]
    for name, field in (("work", "work"), ("intent", "intent"), ("topic group", "topic_group")):
        overall, recent = (cohen_kappa([getattr(a, field) for a, _ in some], [getattr(b, field) for _, b in some])
                           for some in (pairs, latest))
        lines.append(f"  {name} {overall:.2f} / {recent:.2f}")
    return lines


def _intended(states: list[_LabelPhase | _GenPhase], labels: list[store.LabelRecord]) -> list[str]:
    first = {label.item_id: label for label in labels if not label.is_repeat}
    parts, seen = [], set()
    for state in states:
        for pool in state.pools if isinstance(state, _LabelPhase) else []:
            if pool.name in seen:
                continue
            seen.add(pool.name)
            judged = [item for item in pool.items if item.intended and item.item_id in first]
            if judged:
                match = sum(GROUP_OF[item.intended["category"]] == first[item.item_id].topic_group for item in judged)
                parts.append(f"{pool.name} {match} of {len(judged)} ({match / len(judged):.0%})")
    return [f"Labelled topic group equals the intended one: {', '.join(parts) or 'no synthetic item labelled yet'}"]


def _number(batch_id: str) -> int:
    return int(batch_id[1:])


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
