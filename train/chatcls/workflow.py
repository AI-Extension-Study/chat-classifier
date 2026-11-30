"""The paste loop: the next batch to paste into ChatGPT, its reply read into the store, and progress.

The phases in train/config/phases.json ($CHATCLS_PHASES if set) run in order; a phase starts once the
ones before it are complete. A gen phase has ChatGPT write chats for the cells of a frozen cells pool,
GEN_CELLS_PER_BATCH cells a batch, and appends them to an item pool; it is complete when closed batches
have accepted every cell. A label phase labels each of its pools up to its target ("all" is every item
in the pool), plus the repeats: the ids of store.repeat_set that get a second label in a later batch.
It is complete when every target is met and no repeat is waiting. One batch is open at a time.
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
from chatcls.gen_replies import chats_to_items, parse_gen_reply
from chatcls.items import Item
from chatcls.stats import cohen_kappa
from chatcls.taxonomy import GROUP_OF, PROMPT_OPENINGS, REPO_ROOT, load_prompt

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
    waiting: list[str]      # repeat-set ids labelled once, in pool order: the repeats still to come
    repeated: int           # ids with their second label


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

    @property
    def left(self) -> list[dict]:
        return [row for row in self.cells if row["cell_id"] not in self.done]

    @property
    def complete(self) -> bool:
        return not self.left


def _state(phase: dict, phases: list[dict], labels: list[store.LabelRecord]) -> _LabelPhase | _GenPhase:
    if phase["kind"] == "gen":
        # Done cells come from the batch records, not from the pool: a cell given four SKIP lines
        # has no chats, and would otherwise be sent again forever.
        records = [store.load_manifest(batch_id) for batch_id in store.batch_ids() if batch_id.startswith("G")]
        closed = [r for r in records if r.get("cells") == phase["cells"] and r.get("ingested_at") is not None]
        done = {cell_id for record in closed for cell_id in record["accepted_cell_ids"]}
        return _GenPhase(phase, store.read_records(phase["cells"]), done, sum(len(r["skips"]) for r in closed))
    # A gen phase's item pool has no file before its first generator batch, and reads as empty then.
    appendable = {other["pool"] for other in phases if other["kind"] == "gen"}
    next_seq = _number(store.next_batch_id("label"))
    pools = []
    for name, target in phase["pools"].items():
        items = store.read_pool(name, missing_ok=name in appendable)
        ids = {item.item_id for item in items}
        labelled = {label.item_id for label in labels if not label.is_repeat and label.item_id in ids}
        repeated = {label.item_id for label in labels if label.is_repeat and label.item_id in ids}
        wanted = len(items) if target == "all" else target
        # With gap 0 every repeat-set id labelled once is due, since its first label's batch is closed
        # and so numbered below the next batch.
        waiting = store.due_repeats(items, labels, next_seq, gap=0)
        pools.append(_LabelPool(name, target, items, labelled, max(wanted - len(labelled), 0), waiting,
                                len(repeated)))
    return _LabelPhase(phase, pools)


def _states(phases: list[dict], labels: list[store.LabelRecord]) -> Iterator[_LabelPhase | _GenPhase]:
    """Each phase's state, in order. A generator, so next_batch reads no pool past the current phase."""
    return (_state(phase, phases, labels) for phase in phases)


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
    if phase is None:
        state = next((s for s in _states(phases, labels) if not s.complete), None)
        if state is None:
            raise AllDone("every phase is complete")
    else:
        state = _state(phases[names.index(phase)], phases, labels)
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
    repeats = [by_id[i] for i in store.due_repeats(pool.items, labels, _number(batch_id), gap)]
    repeats = repeats[:limits["max_items"]]
    fresh = [item for item in pool.items if item.item_id not in pool.labelled]
    fresh = fresh[:min(pool.remaining, limits["max_items"] - len(repeats))]
    if not repeats and not fresh:
        raise ValueError(f"pool {pool.name} has no unlabelled items left, but only {len(pool.labelled)} "
                         f"of its target {pool.target} are labelled")
    template = load_prompt(LABEL_TEMPLATE)
    # Which items fit, repeats first, so the size cap never puts off a due repeat for a new item.
    _, fit = label_batches.build_label_batch(batch_id, repeats + fresh, template, **limits)
    repeats = repeats[:len(fit)]
    fresh = fresh[:len(fit) - len(repeats)]
    # The repeats go to random places among the new items, which keep pool order. The draw is seeded by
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

    Returns {"batch_id", "kind", "accepted", "missing", "skipped", "errors", "warnings"}. accepted
    counts the labels stored (a label batch) or the cells accepted (a generator batch); missing lists
    the item or cell ids that go back into the queue; skipped the [cell_id, platform] SKIP lines.

    Nothing is saved for text that is a prompt, is empty or has no BATCH, line (ValueError), or names
    a batch that is unknown (KeyError), abandoned (ValueError) or ingested (store.AlreadyIngested).
    Otherwise the raw reply is saved first, as the only record of the paste. A reply the parser
    refuses raises ValueError and leaves the batch open, so the batch can be pasted again; the next
    reply then replaces it, and the refused one is kept as <id>.replaced-<k>.txt.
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


def _ingest_label(batch_id: str, record: dict, text: str, labeller: str) -> dict:
    item_ids = record["item_ids"]
    reply = label_batches.parse_label_reply(text, batch_id, len(item_ids))
    if reply.fatal:
        raise _refused(batch_id, reply.fatal)
    now = _now()
    repeats = set(record["repeat_ids"])
    store.append_labels([
        store.LabelRecord(item_ids[n - 1], batch_id, n, row.work, row.intent, row.topic, GROUP_OF[row.topic],
                          labeller, now, item_ids[n - 1] in repeats)
        for n, row in sorted(reply.rows.items())])
    # Stored, then closed: a failure between the two leaves an open batch whose next ingest is refused
    # by append_labels, never labels stored twice.
    store.close_batch(batch_id, now)
    return {"batch_id": batch_id, "kind": "label", "accepted": len(reply.rows),
            "missing": [item_id for n, item_id in enumerate(item_ids, 1) if n not in reply.rows],
            "skipped": [], "errors": reply.errors, "warnings": []}


def _ingest_gen(batch_id: str, record: dict, text: str) -> dict:
    rows = {row["cell_id"]: row for row in store.read_records(record["cells"])}
    cells = [cell_from_dict(rows[cell_id]) for cell_id in record["cell_ids"]]
    reply = parse_gen_reply(text, batch_id, cells)
    if reply.fatal:
        raise _refused(batch_id, reply.fatal)
    store.append_pool_items(record["pool"], chats_to_items(reply.chats, cells))
    accepted = [cell_id for cell_id in record["cell_ids"] if cell_id not in reply.incomplete_cells]
    skips = [[cell_id, platform] for cell_id, platform in reply.skips]
    store.close_batch(batch_id, _now(), {"accepted_cell_ids": accepted, "skips": skips})
    return {"batch_id": batch_id, "kind": "gen", "accepted": len(accepted), "missing": reply.incomplete_cells,
            "skipped": skips, "errors": reply.errors, "warnings": reply.warnings}


def abandon(batch_id: str) -> None:
    """Give up an open batch: its items or cells go back into the queue, and a reply to it is refused."""
    store.abandon_batch(batch_id)


def read_clipboard() -> str:
    """The clipboard's text, from pbpaste."""
    out = subprocess.run(["pbpaste"], capture_output=True, check=True, env={**os.environ, **CLIPBOARD_ENV})
    return out.stdout.decode("utf-8")


# Progress

def status() -> str:
    """Each phase's progress, the open batch, the labeller's agreement with itself on the repeats, and
    how often a synthetic chat's labelled topic group is the one it was written for."""
    phases = load_phases()
    labels = store.read_labels()
    states = list(_states(phases, labels))
    current = next((s.phase["name"] for s in states if not s.complete), None)
    lines = [f"Current phase: {current}" if current else "Every phase is complete."]
    lines += [_progress_line(state) for state in states]
    open_ids = store.open_batches()
    lines.append(f"Open batch: {open_ids[0]}: ingest its reply, or abandon it" if open_ids else "Open batch: none")
    return "\n".join(lines + _agreement(labels) + _intended(states, labels))


def _progress_line(state: _LabelPhase | _GenPhase) -> str:
    name = state.phase["name"]
    if isinstance(state, _GenPhase):
        pool = state.phase["pool"]
        chats = len(store.read_pool(pool, missing_ok=True))
        done = len(state.cells) - len(state.left)
        return f"{name}: {done} of {len(state.cells)} cells done; {chats} chats and {state.skips} SKIP lines in {pool}"
    targets = ", ".join(f"{p.name} {len(p.labelled)} of {f'all {len(p.items)}' if p.target == 'all' else p.target}"
                        for p in state.pools)
    repeated = sum(p.repeated for p in state.pools)
    waiting = sum(len(p.waiting) for p in state.pools)
    return f"{name}: labelled {targets}; repeats {repeated} done, {waiting} waiting"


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
