"""The paste loop: the next batch to paste into the chatbot, its reply read into the store, and progress.

The phases in train/config/phases.json ($CHATCLS_PHASES if set) run in order. A gen phase has the
chatbot write chats for the cells of a frozen cells pool and appends them to an item pool; a cell is
done once a closed batch accepted it or its chats are in the pool. A label phase labels each of its
pools up to its target ("all" is every item in the pool), plus the repeats: the ids of
store.repeat_set that get a second label in a later batch. An "all" target over a pool that a gen
phase writes is met only once that gen phase is complete (rule T10-b), since until then more chats
can come. A phase is complete when every cell is done or every target met, no repeat is waiting, and
none of its batches is open. The current phase is the first one that is not complete.

train/config/batching.json ($CHATCLS_BATCHING if set) gives the batch sizes and how many batches may
be open at once; it is read for every batch. Everything in an open batch is reserved: no other batch
takes its items, repeats or cells. When the current phase has nothing else to hand out, next_batch
raises WaitForOpen rather than start the next phase. An export (rounds.py) leaves the limit on open
batches aside and asks every phase in turn.

An item or cell that keeps failing is set aside, so it cannot stall its phase. A reply that leaves one
missing gives it a strike, but only when the item or cell failed on its own: the reply has its END
line and a valid answer for something else, or the batch held nothing else. A reply with no valid
answer from a batch of two or more is refused instead. Two strikes set the item or cell aside; `skip`
sets one aside by hand and `unskip` puts one back. No batch takes a set-aside id, an "all" target
counts only the ids not set aside, and a reply stores nothing for an id set aside before it came.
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
from chatcls.cells import build_gen_batch, cell_from_dict
from chatcls.gen_replies import cell_id_of, chats_to_items, parse_gen_reply
from chatcls.items import Item
from chatcls.stats import cohen_kappa
from chatcls.taxonomy import GROUP_OF, PLATFORMS, PROMPT_OPENINGS, REPO_ROOT, load_prompt

PHASES_FILE = REPO_ROOT / "train" / "config" / "phases.json"
BATCHING_FILE = REPO_ROOT / "train" / "config" / "batching.json"
LABEL_TEMPLATE = "label-batch-prompt.txt"
# What ingest records as the labeller (and a generator batch's generator) when a single ingest is given no
# --labeller. An import never uses it: it takes the model's name from the file's MODEL: line, or --labeller.
DEFAULT_LABELLER = "claude-web-sonnet"
REPEAT_GAP = 3          # a repeat comes at least this many batches after the item's first label
KAPPA_MIN_PAIRS = 30
KAPPA_LATEST = 50       # kappa over the latest pairs too, so drift shows against the overall value
# pbcopy and pbpaste encode text by the locale. With none set, as in a bare `conda run`, they use
# MacRoman and garble every character outside ASCII (checked on the find pasteboard, 2026-11-30).
CLIPBOARD_ENV = {"LANG": "en_US.UTF-8", "LC_ALL": "en_US.UTF-8"}
_PHASE_KEYS = {"gen": {"name", "kind", "cells", "pool", "template"}, "label": {"name", "kind", "pools"}}
_BATCHING_KEYS = ("max_label_items", "max_paste_chars", "gen_cells_per_batch", "max_open_batches")


class OpenBatch(Exception):
    """max_open_batches batches are open: a reply is ingested, or a batch abandoned, before the next one is made."""


class WaitForOpen(Exception):
    """The phase has nothing to hand out until one of its open batches is ingested or abandoned, or until
    the gen phase that writes one of its pools is complete."""


class AllDone(Exception):
    """Every phase is complete."""


class PhaseComplete(ValueError):
    """The phase named is complete, so it has no batch to make."""


class ReplyRefused(ValueError):
    """The reply failed the checks: nothing from it is stored, and its batch stays open. why says what
    failed, without the advice for a single ingest that the message adds."""

    def __init__(self, batch_id: str, why: str):
        super().__init__(f"{batch_id}: {why}. No label or chat from it is stored, and the batch stays open: paste it "
                         f"again into a new chat (./bin/paste copy {batch_id} puts it on the clipboard), or abandon it.")
        self.batch_id, self.why = batch_id, why


def _read_json(path: Path):
    """The JSON value in path. A syntax error names the file, as the checks on its keys do."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{path}: not valid JSON: {error}") from error


def load_phases() -> list[dict]:
    """The phases, in order, from $CHATCLS_PHASES if set and not empty, else train/config/phases.json."""
    path = Path(os.environ.get("CHATCLS_PHASES") or PHASES_FILE)
    phases = _read_json(path)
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


def load_batching() -> dict[str, int]:
    """The batch sizes and the most batches open at once, from $CHATCLS_BATCHING if set and not empty,
    else train/config/batching.json: exactly the keys max_label_items, max_paste_chars,
    gen_cells_per_batch and max_open_batches, each a positive integer. Raises ValueError naming every
    key that is missing, unknown or not a positive integer."""
    path = Path(os.environ.get("CHATCLS_BATCHING") or BATCHING_FILE)
    values = _read_json(path)
    if not isinstance(values, dict):
        raise ValueError(f"{path} must hold a JSON object with the keys {', '.join(_BATCHING_KEYS[:-1])} "
                         f"and {_BATCHING_KEYS[-1]}")
    problems = [f"{key} is missing" for key in _BATCHING_KEYS if key not in values]
    problems += [f"{key} is an unknown key" for key in values if key not in _BATCHING_KEYS]
    # type() rather than isinstance(), which would take true and false as 1 and 0.
    problems += [f"{key} is {json.dumps(values[key])}, not a positive integer" for key in _BATCHING_KEYS
                 if key in values and not (type(values[key]) is int and values[key] > 0)]
    if problems:
        raise ValueError(f"{path}: {'; '.join(problems)}")
    return values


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
    held: set[str]          # ids in an open batch, which no other batch takes
    writers: list[str]      # for an "all" target, the gen phases that write this pool and are not complete

    @property
    def fresh_left(self) -> int:
        """First labels still to hand out: remaining, less the unlabelled items that open batches hold."""
        return max(self.remaining - len(self.held - self.labelled - set(self.aside)), 0)

    @property
    def met(self) -> bool:
        """The target is met: no first label left to take, and (rule T10-b) no chat left to come."""
        return self.remaining == 0 and not self.writers


@dataclass(frozen=True)
class _LabelPhase:
    phase: dict
    pools: list[_LabelPool]
    open_ids: list[str]     # open batches that are this phase's or hold items of its pools

    @property
    def complete(self) -> bool:
        return not self.open_ids and all(pool.met and not pool.waiting for pool in self.pools)


@dataclass(frozen=True)
class _GenPhase:
    phase: dict
    cells: list[dict]       # the cells pool's rows, in pool order
    done: set[str]          # cells accepted by a closed batch (all four versions there as chats or SKIPs), or
                            # whose chats are in the item pool
    skips: int              # SKIP lines in the closed batches
    aside: dict[str, str]   # set-aside cell ids, and why
    held: set[str]          # cells in an open batch, which no other batch takes
    open_ids: list[str]     # open batches that are this phase's or hold cells of its cells pool

    @property
    def left(self) -> list[dict]:
        return [row for row in self.cells if row["cell_id"] not in self.done and row["cell_id"] not in self.aside]

    @property
    def complete(self) -> bool:
        return not self.left and not self.open_ids


def _state(phase: dict, phases: list[dict], labels: list[store.LabelRecord], aside: dict[str, dict[str, str]],
           open_records: list[tuple[str, dict]]) -> _LabelPhase | _GenPhase:
    open_ids = _open_ids(phase, open_records)
    if phase["kind"] == "gen":
        # Done cells come from the batch records, since a cell given four SKIP lines has no chats and
        # would otherwise be sent again forever. They also come from the pool, since a crash between
        # storing a reply's chats and closing its batch leaves chats there that no closed batch accepted;
        # sent again, such a cell would get a second set of chats.
        records = [store.load_manifest(batch_id) for batch_id in store.batch_ids() if batch_id.startswith("G")]
        closed = [r for r in records if r.get("cells") == phase["cells"] and r.get("ingested_at") is not None]
        done = {cell_id for record in closed for cell_id in record["accepted_cell_ids"]}
        done |= {cell_id_of(item) for item in store.read_pool(phase["pool"], missing_ok=True)} - {None}
        return _GenPhase(phase, store.read_records(phase["cells"]), done, sum(len(r["skips"]) for r in closed),
                         aside.get(phase["cells"], {}), _held(open_records, "gen", phase["cells"]), open_ids)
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
        # and so numbered below the next batch. A repeat out in an open batch still waits: its second
        # label is stored only when that batch closes.
        waiting = [i for i in store.due_repeats(items, labels, next_seq, gap=0) if i not in own_aside]
        # Rule T10-b: an export labels the chats a gen phase has written so far, before the phase is
        # complete, so "all" counts only once no more chats can come.
        writers = [other["name"] for other in phases if target == "all" and other["kind"] == "gen"
                   and other["pool"] == name and not _state(other, phases, labels, aside, open_records).complete]
        pools.append(_LabelPool(name, target, items, labelled, remaining, waiting, len(repeated), own_aside,
                                _held(open_records, "label", name), writers))
    return _LabelPhase(phase, pools, open_ids)


def _states(phases: list[dict], labels: list[store.LabelRecord], aside: dict[str, dict[str, str]],
            open_records: list[tuple[str, dict]]) -> Iterator[_LabelPhase | _GenPhase]:
    """Each phase's state, in order. A generator, so next_batch reads no pool past the current phase."""
    return (_state(phase, phases, labels, aside, open_records) for phase in phases)


def _open_records() -> list[tuple[str, dict]]:
    """Each open batch's id and record: G before L, oldest first."""
    return [(batch_id, store.load_manifest(batch_id)) for batch_id in store.open_batches()]


def _held(open_records: list[tuple[str, dict]], kind: str, pool: str) -> set[str]:
    """The ids that open batches of this kind hold in this pool: the items of label batches over an item
    pool, or the cells of generator batches over a cells pool."""
    key, ids = ("cells", "cell_ids") if kind == "gen" else ("pool", "item_ids")
    return {i for _, record in open_records if record["kind"] == kind and record[key] == pool for i in record[ids]}


def _open_ids(phase: dict, open_records: list[tuple[str, dict]]) -> list[str]:
    """The open batches that are the phase's own, or that hold items or cells of its pools."""
    key, pools = ("cells", {phase["cells"]}) if phase["kind"] == "gen" else ("pool", set(phase["pools"]))
    return [batch_id for batch_id, record in open_records
            if record["phase"] == phase["name"] or (record["kind"] == phase["kind"] and record[key] in pools)]


# The next batch

def next_batch(copy: bool = False, phase: str | None = None, cap_open: bool = True) -> dict:
    """Make the next batch of the current phase (or of the phase named), save its paste and record,
    and return {"batch_id", "kind", "pool", "n", "chars"}: n counts items for a label batch and cells
    for a generator batch. copy also puts the paste on the clipboard. The batch takes nothing that an
    open batch holds, and its sizes come from batching.json, read now. cap_open=False leaves
    max_open_batches aside; only an export uses it, since a round holds every batch it can make.

    Raises ValueError for an unknown phase name or a bad batching.json, PhaseComplete (a ValueError)
    for a complete phase named, OpenBatch when max_open_batches batches are open, WaitForOpen when the
    phase has nothing to hand out until one of its open batches closes or the gen phase that writes
    one of its pools is complete, and AllDone when every phase is complete.
    """
    phases = load_phases()
    names = [p["name"] for p in phases]
    if phase is not None and phase not in names:
        raise ValueError(f"no phase {phase!r}; the phases are {', '.join(names)}")
    limits = load_batching()
    open_records = _open_records()
    if cap_open and len(open_records) >= limits["max_open_batches"]:
        ids = [batch_id for batch_id, _ in open_records]
        raise OpenBatch(f"{', '.join(ids)} {'is' if len(ids) == 1 else 'are'} open, and max_open_batches in "
                        f"batching.json is {limits['max_open_batches']}: ingest a reply, or abandon a batch "
                        "(./bin/paste abandon ID), first")
    labels = store.read_labels()
    aside = set_aside()
    if phase is None:
        state = next((s for s in _states(phases, labels, aside, open_records) if not s.complete), None)
        if state is None:
            raise AllDone("every phase is complete")
    else:
        state = _state(phases[names.index(phase)], phases, labels, aside, open_records)
        if state.complete:
            raise PhaseComplete(f"phase {phase} is complete")
    if isinstance(state, _GenPhase):
        batch_id, paste, record = _gen_batch(state, limits)
    else:
        batch_id, paste, record = _label_batch(state, labels, limits)
    store.save_batch(batch_id, paste, record)
    if copy:
        _to_clipboard(paste.encode("utf-8"))
    n = len(record["cell_ids"] if record["kind"] == "gen" else record["item_ids"])
    return {"batch_id": batch_id, "kind": record["kind"], "pool": record["pool"], "n": n, "chars": len(paste)}


def _wait(state: _LabelPhase | _GenPhase) -> WaitForOpen:
    return WaitForOpen(f"phase {state.phase['name']} has nothing to hand out until one of its open batches "
                       f"({', '.join(state.open_ids)}) closes: ingest a reply, or abandon a batch "
                       "(./bin/paste abandon ID), first")


def _label_batch(state: _LabelPhase, labels: list[store.LabelRecord], limits: dict[str, int]) -> tuple[str, str, dict]:
    batch_id = store.next_batch_id("label")
    caps = {"max_items": limits["max_label_items"], "max_chars": limits["max_paste_chars"]}
    # The pool with the most first labels left to hand out goes first; the sort is stable, so a tie goes
    # to the pool listed first in phases.json, and the pools with none left come after, for their
    # repeats. A pool whose work all sits in open batches or waits out its repeat gap gives nothing, and
    # the next one is tried.
    for pool in sorted(state.pools, key=lambda p: p.fresh_left, reverse=True):
        repeats, fresh = _label_pick(pool, labels, _number(batch_id), caps["max_items"])
        if repeats or fresh:
            break
    else:
        if state.open_ids:
            raise _wait(state)
        writers = {(name, pool.name) for pool in state.pools for name in pool.writers}
        if writers:
            raise WaitForOpen(f"phase {state.phase['name']} has nothing to hand out until "
                              + " and ".join(f"phase {name} is complete, since {pool} gets its chats from it"
                                             for name, pool in sorted(writers)))
        pool = max(state.pools, key=lambda p: p.fresh_left)
        raise ValueError(f"pool {pool.name} has no unlabelled items left that are not set aside, but only "
                         f"{len(pool.labelled)} of its target {pool.target} are labelled")
    template = load_prompt(LABEL_TEMPLATE)
    # Which items fit, repeats first, so the size cap never puts off a due repeat for a new item.
    _, fit = label_batches.build_label_batch(batch_id, repeats + fresh, template, **caps)
    repeats = repeats[:len(fit)]
    fresh = fresh[:len(fit) - len(repeats)]
    # The repeats go to random places among the new items, which keep their order. The draw is seeded by
    # the batch id, so the batch can be rebuilt. A paste's length does not depend on the order of its
    # items, so the same items fit again.
    slots = set(random.Random(batch_id).sample(range(len(fit)), len(repeats)))
    repeat_iter, fresh_iter = iter(repeats), iter(fresh)
    ordered = [next(repeat_iter) if k in slots else next(fresh_iter) for k in range(len(fit))]
    paste, ids = label_batches.build_label_batch(batch_id, ordered, template, **caps)
    if ids != [item.item_id for item in ordered]:
        raise RuntimeError(f"batch {batch_id}: its items fitted in one order but not in another")
    repeat_ids = {item.item_id for item in repeats}
    return batch_id, paste, {
        "kind": "label", "phase": state.phase["name"], "pool": pool.name, "template": LABEL_TEMPLATE,
        "template_sha256": _sha256(template), "created_at": _now(), "item_ids": ids,
        "repeat_ids": [item_id for item_id in ids if item_id in repeat_ids],
    }


def _label_pick(pool: _LabelPool, labels: list[store.LabelRecord], seq: int,
                max_items: int) -> tuple[list[Item], list[Item]]:
    """The due repeats and the new items that a batch numbered seq takes from the pool, before the paste's
    character cap. Neither holds anything set aside or held by an open batch."""
    # A repeat waits REPEAT_GAP batches after its first label. Once the pool has met its target (labels
    # stored, not items out in open batches, and no chat left to come), all its waiting repeats are due
    # at once, since no later batch of new items would come to carry them. Every batch is a new chat
    # with memory off, so the chatbot cannot remember the first label.
    gap = 0 if pool.met else REPEAT_GAP
    by_id = {item.item_id: item for item in pool.items}
    unavailable = set(pool.aside) | pool.held
    # A batch holds at most one version of a synthetic cell, repeats included: side by side, the most
    # explicit version would show the labeller the need behind the terse ones, and tie their labels
    # together. Toward the end of a pool, batches shrink instead.
    due = [by_id[i] for i in store.due_repeats(pool.items, labels, seq, gap) if i not in unavailable]
    repeats = _one_per_cell(due, set())[:max_items]
    # A set-aside item is passed over, so a numeric target fills from the next items in order.
    unlabelled = [item for item in _label_order(pool.items)
                  if item.item_id not in pool.labelled and item.item_id not in unavailable]
    fresh = _one_per_cell(unlabelled, {_cell_key(item) for item in repeats})
    return repeats, fresh[:min(pool.fresh_left, max_items - len(repeats))]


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
    PLATFORMS order within one. A slot then usually holds four different cells, one per platform, so a
    batch mixes the platforms. Not always: with fewer than 4 cells, or with 6 or 9 (where
    3 * ceil(C / 4) = C), a slot can hold two versions of one cell. _one_per_cell in _label_pick keeps
    each batch to one version of a cell either way.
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


def _gen_batch(state: _GenPhase, limits: dict[str, int]) -> tuple[str, str, dict]:
    free = [row for row in state.left if row["cell_id"] not in state.held]
    if not free:
        raise _wait(state)
    phase = state.phase
    batch_id = store.next_batch_id("gen")
    template = load_prompt(phase["template"])
    size = limits["gen_cells_per_batch"]
    cells = [cell_from_dict(row) for row in free[:size]]
    return batch_id, build_gen_batch(batch_id, cells, template, max_cells=size), {
        "kind": "gen", "phase": phase["name"], "pool": phase["pool"], "cells": phase["cells"],
        "template": phase["template"], "template_sha256": _sha256(template), "created_at": _now(),
        "cell_ids": [cell.cell_id for cell in cells],
    }


def copy_batch(batch_id: str) -> None:
    """Put an open batch's saved paste back on the clipboard, to paste it again, for example after a
    refused reply. Raises UnknownBatch for an unknown batch, AlreadyIngested for an ingested one and
    ValueError for an abandoned one."""
    record = store.load_manifest(batch_id)
    if record.get("ingested_at") is not None:
        raise store.AlreadyIngested(f"batch {batch_id} was ingested at {record['ingested_at']}; "
                                    "its reply is stored already")
    if record.get("abandoned_at") is not None:
        raise ValueError(f"batch {batch_id} was abandoned at {record['abandoned_at']}; make the next batch "
                         "instead (./bin/paste next --copy)")
    _to_clipboard(store.paste_path(batch_id).read_bytes())


def _to_clipboard(data: bytes) -> None:
    subprocess.run(["pbcopy"], input=data, check=True, env={**os.environ, **CLIPBOARD_ENV})


# Replies

def ingest(text: str, labeller: str = DEFAULT_LABELLER) -> dict:
    """Store the chatbot's reply to the open batch it names, and close the batch. labeller, the name of the
    model that answered, goes on every label stored, and on a generator batch's record as "generator".

    Returns {"batch_id", "kind", "accepted", "missing", "set_aside", "skipped", "errors", "warnings"},
    and for a generator batch "added". accepted counts the labels stored (a label batch) or the cells
    accepted (a generator batch); added the chats appended to the pool, which leaves out the chats of
    accepted cells that were in the pool already, after a crash between storing and closing a batch;
    missing lists the item or cell ids that got nothing stored from this reply, in batch order: those
    the reply left without a valid row or chat, and those set aside before the reply came, whose answers
    are not stored; set_aside those of them that are set aside now (by this reply's strike, or before),
    while the rest go back into the queue; skipped the [cell_id, platform] SKIP lines.

    Nothing is saved for a blank labeller name (ValueError), or for text that is a prompt, is empty or
    has no BATCH, line (ValueError), or names a batch that is unknown (KeyError), abandoned (ValueError)
    or ingested (store.AlreadyIngested). Otherwise the raw reply is saved first, as the only record of
    the paste. A reply the parser refuses, or one with no valid answer from a batch of two or more,
    raises ReplyRefused (a ValueError) and leaves the batch open, so the batch can be pasted again; the
    next reply then replaces it, and the refused one is kept as <id>.replaced-<k>.txt.
    """
    if not isinstance(labeller, str) or not labeller.strip():
        raise ValueError("the labeller name is blank: give the model's name as the chatbot's model menu shows it "
                         "(--labeller NAME)")
    labeller = labeller.strip()      # so that "Sonnet 4.5 " and "Sonnet 4.5" are one labeller
    opening = next((o for o in PROMPT_OPENINGS if text.lstrip().startswith(o)), None)
    if opening is not None:
        raise ValueError(f'this is the prompt, not the chatbot\'s reply: it starts "{opening}". Copy the '
                         "reply with the copy button on its code block.")
    if not text.strip():
        raise ValueError("the text is empty: copy the chatbot's reply with the copy button on its code block")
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
        return _ingest_gen(batch_id, record, text, labeller)
    return _ingest_label(batch_id, record, text, labeller)


def _refused(batch_id: str, why: str) -> ReplyRefused:
    return ReplyRefused(batch_id, why)


def _first_error(errors: list[str]) -> str:
    return errors[0] if errors else "not listed"


def _strikes_for(failed: list[str], ended: bool, answered: int, batch_size: int) -> list[str]:
    """The failed ids that take a strike: only when each failed on its own, so a reply that broke as a
    whole (cut off, split over code blocks) strikes nothing. That is when the reply has its END line and
    a valid answer for something else (answered counts its valid rows or complete cells), or when the
    batch held nothing else."""
    return list(failed) if (ended and answered) or batch_size == 1 else []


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
    # An item set aside before the reply came (skipped while its batch was open) gets no label from it,
    # and its valid row is no failure, so it takes no strike.
    aside = set_aside().get(record["pool"], {})
    kept = {n: row for n, row in reply.rows.items() if item_ids[n - 1] not in aside}
    failed = [item_id for n, item_id in enumerate(item_ids, 1) if n not in reply.rows]
    missing = [item_id for n, item_id in enumerate(item_ids, 1) if n not in kept]
    now = _now()
    repeats = set(record["repeat_ids"])
    store.append_labels([
        store.LabelRecord(item_ids[n - 1], batch_id, n, row.work, row.intent, row.topic, GROUP_OF[row.topic],
                          labeller, now, item_ids[n - 1] in repeats)
        for n, row in sorted(kept.items())])
    # Stored, then closed: a failure between the two leaves an open batch whose next ingest is refused
    # by append_labels, never labels stored twice. Abandoning that batch recovers, and its labels stay.
    # The strikes go in the write that closes the batch.
    store.close_batch(batch_id, now, {"strikes": _strikes_for(failed, reply.ended, len(reply.rows), len(item_ids))})
    return {"batch_id": batch_id, "kind": "label", "accepted": len(kept), "missing": missing,
            "set_aside": _set_aside_among(record["pool"], missing),
            "skipped": [], "errors": reply.errors, "warnings": []}


def _ingest_gen(batch_id: str, record: dict, text: str, generator: str) -> dict:
    rows = {row["cell_id"]: row for row in store.read_records(record["cells"])}
    cells = [cell_from_dict(rows[cell_id]) for cell_id in record["cell_ids"]]
    reply = parse_gen_reply(text, batch_id, cells)
    if reply.fatal:
        raise _refused(batch_id, reply.fatal)
    complete = [cell_id for cell_id in record["cell_ids"] if cell_id not in reply.incomplete_cells]
    if not complete and len(cells) > 1:
        raise _refused(batch_id, f"no cell in the reply is complete; the first error is {_first_error(reply.errors)}")
    # A crash between the append and the close leaves the chats in the pool and the batch open. So a cell
    # whose chats are in the pool already is done: it counts as accepted whatever this reply says, keeps
    # those chats and takes no strike, whether this is the same reply ingested again or another one, and
    # the four versions of a cell always come from one reply. A cell set aside before this reply came
    # (skipped while its batch was open) is not accepted, and none of its chats is stored.
    pool, errors = record["pool"], list(reply.errors)
    earlier = _chats_by_cell(store.read_pool(pool, missing_ok=True))
    aside = set_aside().get(record["cells"], {})
    accepted = [c for c in record["cell_ids"] if c in earlier or (c in complete and c not in aside)]
    mine = _chats_by_cell(chats_to_items(reply.chats, cells))
    new = []
    for cell_id in accepted:
        if cell_id not in earlier:
            new += mine.get(cell_id, {}).values()
        elif earlier[cell_id] != mine.get(cell_id, {}):
            errors.append(f"{cell_id}: its chats are in {pool} already, from an earlier reply, and differ from "
                          "this reply's; the pool keeps the earlier ones")
    store.append_pool_items(pool, new)
    # Only the cells whose versions this reply stores keep its SKIP lines and length warnings: not a
    # set-aside cell, whose chats are not stored, nor a cell whose chats an earlier reply put in the pool.
    # A length warning names its cell first.
    own = {cell_id for cell_id in accepted if cell_id not in earlier}
    skips = [[cell_id, platform] for cell_id, platform in reply.skips if cell_id in own]
    failed = [cell_id for cell_id in reply.incomplete_cells if cell_id not in earlier]
    missing = [cell_id for cell_id in record["cell_ids"] if cell_id not in accepted]
    warnings = [w for w in reply.warnings if w.split(" ", 1)[0] in own]
    store.close_batch(batch_id, _now(), {"accepted_cell_ids": accepted, "skips": skips, "generator": generator,
                                         "strikes": _strikes_for(failed, reply.ended, len(complete), len(cells))})
    return {"batch_id": batch_id, "kind": "gen", "accepted": len(accepted), "added": len(new),
            "missing": missing, "set_aside": _set_aside_among(record["cells"], missing),
            "skipped": skips, "errors": errors, "warnings": warnings}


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
    item pool, or a generator batch's cells pool. An item or cell is never in two open batches at once,
    so the batches that hold it close in the order they were made, and the list is in the order its
    strikes came, which set_aside's count of strikes since an unskip relies on."""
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
    pool, since they are a selection on the frozen test samples; data/set_aside.jsonl alone misses the
    ones that two strikes set aside, which live on the closed batch records.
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
    batch, the n-th CELL of a generator batch. Works on an open, abandoned or closed batch; a reply to
    an open batch then stores nothing for it.

    For a batch the chatbot refuses because of one item: skip the item, abandon the batch, then make the
    next one. Returns {"id", "pool", "open"}, open telling whether the batch still needs abandoning.
    Raises KeyError for an unknown batch, and ValueError for an n outside the batch or for a cell whose
    chats are stored: those are skipped as items, in a label batch.
    """
    record = store.load_manifest(batch_id)
    gen = record["kind"] == "gen"
    ids = record["cell_ids"] if gen else record["item_ids"]
    if not 1 <= n <= len(ids):
        raise ValueError(f"{batch_id} has {len(ids)} {'cells' if gen else 'items'}, numbered 1 to {len(ids)}; "
                         f"there is no {n}")
    pool, set_id = (record["cells"] if gen else record["pool"]), ids[n - 1]
    stored = _stored_chats(pool, record["pool"], set_id) if gen else None
    if stored:
        raise ValueError(f"{stored}: skip their items in a label batch instead")
    store.append_set_aside([{"pool": pool, "id": set_id, "set_aside": True,
                             "strikes": len(_strikes().get((pool, set_id), [])), "batch_id": batch_id, "n": n,
                             "at": _now()}])
    return {"id": set_id, "pool": pool,
            "open": record.get("ingested_at") is None and record.get("abandoned_at") is None}


def _stored_chats(cells: str, pool: str, cell_id: str) -> str | None:
    """Why the cell's chats are stored, or None: a closed batch accepted the cell, or a crash between
    storing a reply's chats and closing its batch left them in the item pool."""
    for batch_id in (b for b in store.batch_ids() if b.startswith("G")):
        record = store.load_manifest(batch_id)
        if record["cells"] == cells and cell_id in record.get("accepted_cell_ids", []):
            return f"{cell_id} was accepted in {batch_id}, so its chats are stored in {pool}"
    if cell_id in _chats_by_cell(store.read_pool(pool, missing_ok=True)):
        return f"{cell_id}'s chats are stored in {pool} already, from a reply whose batch did not close"
    return None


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

def current_phase() -> str | None:
    """The name of the first phase that is not complete, or None when every phase is."""
    states = _states(load_phases(), store.read_labels(), set_aside(), _open_records())
    return next((state.phase["name"] for state in states if not state.complete), None)


def status() -> str:
    """Each phase's progress, the open batches, what is set aside, the labeller's agreement with itself
    on the repeats, and how often a synthetic chat's labelled topic group is the one it was written for."""
    phases = load_phases()
    labels = store.read_labels()
    aside = set_aside()
    open_records = _open_records()
    states = list(_states(phases, labels, aside, open_records))
    current = next((s.phase["name"] for s in states if not s.complete), None)
    lines = [f"Current phase: {current}" if current else "Every phase is complete."]
    lines += [_progress_line(state) for state in states]
    lines += _open_lines(open_records)
    first = {label.item_id for label in labels if not label.is_repeat}
    return "\n".join(lines + _aside_lines(aside, first) + _agreement(labels) + _intended(states, labels))


def _set_aside_count(n: int) -> str:
    return f" ({n} set aside)" if n else ""


def _progress_line(state: _LabelPhase | _GenPhase) -> str:
    name = state.phase["name"]
    if isinstance(state, _GenPhase):
        pool = state.phase["pool"]
        chats = len(store.read_pool(pool, missing_ok=True))
        done = len(state.done & {row["cell_id"] for row in state.cells})
        return (f"{name}: {done} of {len(state.cells)} cells done{_set_aside_count(len(state.aside))}; {chats} chats "
                f"and {state.skips} SKIP lines in {pool}")
    # Only the set-aside ids with no first label hold back a target; _aside_lines lists the others apart.
    targets = ", ".join(f"{p.name} {len(p.labelled)} of {f'all {len(p.items)}' if p.target == 'all' else p.target}"
                        f"{_set_aside_count(len(set(p.aside) - p.labelled))}" for p in state.pools)
    repeated = sum(p.repeated for p in state.pools)
    waiting = sum(len(p.waiting) for p in state.pools)
    return f"{name}: labelled {targets}; repeats {repeated} done, {waiting} waiting"


def _open_lines(open_records: list[tuple[str, dict]]) -> list[str]:
    if not open_records:
        return ["Open batches: none"]
    lines = [f"Open batches: {len(open_records)}"]
    for batch_id, record in open_records:
        n, what = (len(record["cell_ids"]), "cell") if record["kind"] == "gen" else (len(record["item_ids"]), "item")
        lines.append(f"  {batch_id}: {record['kind']} batch of {record['phase']}, {n} {what}{'' if n == 1 else 's'}, "
                     f"made {record['created_at']}")
    return lines


def _aside_lines(aside: dict[str, dict[str, str]], labelled: set[str]) -> list[str]:
    """What is set aside, per pool. Ids with a first label hold back no target, so they are listed apart."""
    if not aside:
        return ["Set aside: none"]
    lines = [f"Set aside: {sum(len(ids) for ids in aside.values())} (./bin/paste unskip ID puts one back)"]
    for pool, ids in sorted(aside.items()):
        unlabelled = {set_id: why for set_id, why in ids.items() if set_id not in labelled}
        if unlabelled:
            lines.append(f"  {pool} {len(unlabelled)}: {_listed(unlabelled)}")
        if len(unlabelled) < len(ids):
            earlier = {set_id: why for set_id, why in ids.items() if set_id in labelled}
            lines.append(f"  {pool} {len(earlier)} labelled before being set aside: {_listed(earlier)}")
    return lines


def _listed(ids: dict[str, str]) -> str:
    return ", ".join(f"{set_id} ({why})" for set_id, why in sorted(ids.items()))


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
