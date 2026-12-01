"""Rounds: the paste loop run elsewhere, one folder of batches out and one file of replies back.

`export` writes a folder that holds every batch it can make now: the open batches, unchanged, and a new
batch for every piece of free work whose inputs exist, across all phases (the phase order does not gate
an export, and max_open_batches does not apply). The user runs those batches on claude.ai, each in its
own new chat, and brings back one text file with every reply. `import` splits that file at its BATCH,
lines and ingests each reply with workflow.ingest and all its checks.

data/rounds.jsonl logs both, in order: an "export" line per round and an "import" line per file. From it
come the next round's number; the open batches still out with the user (exported since the latest
import), which an export leaves out, since their replies are still to come; and the batches whose reply
was refused at two imports, which the next export abandons, so that their work goes back in the queue.
"""

import json
import os
import re
import secrets
import shutil
import string
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from chatcls import store, workflow
from chatcls.taxonomy import REPO_ROOT

INSTRUCTIONS_FILE = REPO_ROOT / "train" / "config" / "export-instructions.md"
REFUSALS_TO_ABANDON = 2     # imports that refused a batch's reply before the next export abandons it
_SIZES = ("max_label_items", "max_paste_chars", "gen_cells_per_batch")
# A BATCH, REFUSED or MODEL line counts once spaces and backticks are stripped from both ends, so one
# written as inline code, or glued to a code fence, still counts.
_STRIP = string.whitespace + "`"
_BATCH_LINE = re.compile(r"BATCH,\s*(\S+)")
_REFUSED_LINE = re.compile(r"REFUSED,\s*(\S+)")
_MODEL_LINE = re.compile(r"MODEL\s*:\s*(.*)", re.IGNORECASE)


# Export

def export(out: Path | None = None) -> dict:
    """Write the next round's folder, data/exports/round-<k>/ or out, and log it in data/rounds.jsonl.

    First the open batches refused at two imports are abandoned, so that their work can go in a new
    batch of this round. Then every phase, in phases.json order, makes batches until it has nothing more
    to hand out now. The folder gets every open batch except those still out with the user, generator
    batches first: INSTRUCTIONS.md (train/config/export-instructions.md, filled), ALL.md (each paste
    between ===== BEGIN <id> ===== and ===== END <id> ===== lines), batches/<id>.txt (byte copies of
    data/batches/<id>.txt) and round.json. Each batch's record gets "round", the round that first
    exported it.

    Returns {"round", "folder", "batch_ids", "counts", "chars", "abandoned", "waiting", "complete",
    "current"}: counts lists (phase, kind, batches, of them from earlier rounds) in phases.json order,
    and chars the pastes' total characters. When there is nothing to export, folder and round are None
    and no folder is written; waiting then maps each round whose batches are still out with the user to
    their ids, complete tells whether every phase is complete, and current names the first phase that is
    not. Raises FileExistsError for a folder that exists, before anything is written.
    """
    phases = workflow.load_phases()
    limits = workflow.load_batching()
    template = INSTRUCTIONS_FILE.read_text(encoding="utf-8")
    _instructions(template, 0, 0, 0)        # a bad template is refused before anything is written
    events = store.read_round_events()
    k = 1 + max((event["round"] for event in events if event["event"] == "export"), default=0)
    folder = Path(out).absolute() if out is not None else store.data_dir() / "exports" / f"round-{k}"
    if folder.exists():
        raise FileExistsError(f"{folder} exists, and a round's folder is never overwritten. If an export stopped "
                              "before it logged the round, remove the folder and export again.")
    abandoned = _abandon_refused(events)
    for phase in phases:
        _make_all(phase["name"])
    sent = _sent(events)
    ids = [batch_id for batch_id in store.open_batches() if batch_id not in sent]
    if not ids:
        waiting: dict[int, list[str]] = {}
        for batch_id in store.open_batches():
            waiting.setdefault(sent[batch_id], []).append(batch_id)
        current = workflow.current_phase()
        return {"round": None, "folder": None, "batch_ids": {"gen": [], "label": []}, "counts": [], "chars": 0,
                "abandoned": abandoned, "waiting": waiting, "complete": current is None, "current": current}
    records = {batch_id: store.load_manifest(batch_id) for batch_id in ids}
    batch_ids = {kind: [b for b in ids if records[b]["kind"] == kind] for kind in ("gen", "label")}
    meta = {"round": k, "created_at": _now(), "batch_ids": batch_ids,
            "batch_sizes": {key: limits[key] for key in _SIZES}}
    filled = _instructions(template, k, len(batch_ids["gen"]), len(batch_ids["label"]))
    # store.open_batches() lists G before L, oldest first, so ids is in ALL.md's order already.
    chars = _write_folder(folder, ids, filled, meta)
    for batch_id in ids:
        store.note_round(batch_id, k)
    # Logged last: an export that stops before this line leaves a folder that the next export refuses to
    # overwrite, never a logged round without its folder.
    store.append_round_event({"event": "export", **meta, "folder": str(folder), "abandoned": abandoned})
    return {"round": k, "folder": folder, "batch_ids": batch_ids, "counts": _counts(phases, records), "chars": chars,
            "abandoned": abandoned, "waiting": {}, "complete": False, "current": None}


def _instructions(template: str, k: int, n_gen: int, n_label: int) -> str:
    """INSTRUCTIONS.md: the template with its four placeholders filled. Raises ValueError if any other
    {{...}} is left, such as a misspelt placeholder."""
    filled = (template.replace("{{ROUND}}", str(k)).replace("{{N_BATCHES}}", str(n_gen + n_label))
              .replace("{{N_GEN}}", str(n_gen)).replace("{{N_LABEL}}", str(n_label)))
    if "{{" in filled:
        raise ValueError(f"{INSTRUCTIONS_FILE} has a placeholder other than {{{{ROUND}}}}, {{{{N_BATCHES}}}}, "
                         "{{N_GEN}} and {{N_LABEL}}")
    return filled


def _abandon_refused(events: list[dict]) -> list[str]:
    """Abandon the open batches whose reply REFUSALS_TO_ABANDON imports refused, and return their ids."""
    refusals = Counter(batch_id for event in events if event["event"] == "import" for batch_id in event["refused"])
    abandoned = [batch_id for batch_id in store.open_batches() if refusals[batch_id] >= REFUSALS_TO_ABANDON]
    for batch_id in abandoned:
        workflow.abandon(batch_id)
    return abandoned


def _make_all(phase: str) -> None:
    """Make batches of the phase, whatever max_open_batches says, until it has nothing more to hand out:
    the rest of its work is in open batches, waits for a gen phase or a repeat gap, or the phase is
    complete. Each batch takes at least one item or cell that nothing else holds, so this ends."""
    while True:
        try:
            workflow.next_batch(phase=phase, cap_open=False)
        except (workflow.WaitForOpen, workflow.PhaseComplete):
            return


def _sent(events: list[dict]) -> dict[str, int]:
    """The batches exported since the latest import, with the round that last exported each: their
    replies are still to come, so an export leaves them out while they stay open."""
    sent: dict[str, int] = {}
    for event in events:
        if event["event"] == "import":
            sent = {}
        else:
            sent.update({batch_id: event["round"] for ids in event["batch_ids"].values() for batch_id in ids})
    return sent


def _write_folder(folder: Path, ids: list[str], instructions: str, meta: dict) -> int:
    """Write the round's folder beside it under a temporary name, then rename it into place, so a folder
    under the round's name is always whole. Returns the pastes' total characters."""
    folder.parent.mkdir(parents=True, exist_ok=True)
    tmp = folder.with_name(f".{folder.name}.{secrets.token_hex(4)}.tmp")
    try:
        (tmp / "batches").mkdir(parents=True)
        parts, chars = [], 0
        for batch_id in ids:
            paste = store.paste_path(batch_id).read_bytes()
            (tmp / "batches" / f"{batch_id}.txt").write_bytes(paste)
            chars += len(paste.decode("utf-8"))
            # Every paste ends with a newline, since the templates do; one without gets one, so that its END
            # line stays a line of its own.
            parts.append(f"===== BEGIN {batch_id} =====\n".encode("utf-8") + paste + (b"" if paste.endswith(b"\n") else b"\n")
                         + f"===== END {batch_id} =====\n\n".encode("utf-8"))
        (tmp / "ALL.md").write_bytes(b"".join(parts))
        (tmp / "INSTRUCTIONS.md").write_bytes(instructions.encode("utf-8"))
        (tmp / "round.json").write_bytes((json.dumps(meta, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))
        os.rename(tmp, folder)
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)
    return chars


def _counts(phases: list[dict], records: dict[str, dict]) -> list[tuple[str, str, int, int]]:
    """(phase, kind, batches, of them from earlier rounds), in phases.json order and generator batches first."""
    found: dict[tuple[str, str], list[int]] = {}
    for record in records.values():
        entry = found.setdefault((record["phase"], record["kind"]), [0, 0])
        entry[0] += 1
        entry[1] += "round" in record      # read before this round's note_round
    order = {phase["name"]: n for n, phase in enumerate(phases)}
    keys = sorted(found, key=lambda key: (order.get(key[0], len(order)), key[1] != "gen", key[0]))
    return [(phase, kind, *found[(phase, kind)]) for phase, kind in keys]


# Import

def import_file(path: Path, labeller: str | None = None) -> dict:
    """Store the replies in one file from a round, and log the import in data/rounds.jsonl.

    The labeller is "claude.ai <name>" from the file's first non-blank line, MODEL: <name>, or labeller
    when given; a file with neither is refused. The file is split at every line that is exactly
    BATCH,<id> once spaces and backticks are stripped from both ends: each piece runs from its BATCH
    line to the next one or to the end of the file, and text before the first is ignored. A line
    REFUSED,<id> is the user's note that the chatbot refused that batch: it is reported, and the batch
    stays open. Each piece goes to workflow.ingest. When an id has several pieces, they are tried from
    the last to the first, and the first that ingests wins. Unknown ids, closed or abandoned batches and
    refused replies are reported, and the import goes on.

    Returns {"labeller", "source", "copy", "outcomes", "absent"}: copy is the byte copy kept in
    data/imports/, outcomes one dict per batch the file names (see _outcome), known batches G before L
    and then unknown ids, and absent the open batches an export sent out that the file does not name.
    Refuses (ValueError), writing nothing, a file that is not UTF-8, has no model name, or holds no
    BATCH, or REFUSED, line.
    """
    path = Path(path)
    data = path.read_bytes()
    try:
        # utf-8-sig drops a byte order mark, which some editors write first and which would hide MODEL:.
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not UTF-8 text: {error}") from error
    lines = text.splitlines(keepends=True)
    if labeller is not None:
        if not labeller.strip():
            raise ValueError("the labeller name is blank: give the model's name as the chatbot's model menu shows it "
                             "(--labeller NAME)")
        labeller, source = labeller.strip(), "--labeller"
    else:
        name = _model_name(lines)
        if name is None:
            raise ValueError("the file has no MODEL: line; add it or pass --labeller")
        labeller, source = f"claude.ai {name}", "the file's MODEL: line"
    pieces, refused_lines = _split(lines)
    if not pieces and not refused_lines:
        raise ValueError(f"{path} has no BATCH, line and no REFUSED, line, so it holds no reply")
    copy = store.keep_import(path.name, data)
    found = {batch_id: _ingest_copies(batch_id, copies, labeller) for batch_id, copies in pieces.items()}
    for batch_id in refused_lines:
        if batch_id not in found:
            state = _state_of(batch_id)
            found[batch_id] = _outcome(batch_id, "chatbot_refused" if state == "open" else state)
    exported = {batch_id for event in store.read_round_events() if event["event"] == "export"
                for ids in event["batch_ids"].values() for batch_id in ids}
    absent = [batch_id for batch_id in store.open_batches() if batch_id in exported and batch_id not in found]
    known = sorted((o for o in found.values() if o["outcome"] != "unknown"),
                   key=lambda o: (o["batch_id"][0] != "G", int(o["batch_id"][1:])))
    outcomes = known + [o for o in found.values() if o["outcome"] == "unknown"]

    def ids(kind: str) -> list[str]:
        return [o["batch_id"] for o in outcomes if o["outcome"] == kind]

    def whys(kind: str) -> dict[str, list[str]]:
        return {o["batch_id"]: [f["why"] for f in o["failed"]] for o in outcomes if o["outcome"] == kind}

    store.append_round_event({
        "event": "import", "at": _now(), "file": str(path.absolute()), "copy": str(copy), "labeller": labeller,
        "stored": ids("stored"), "refused": whys("refused"), "not_stored": whys("not_stored"),
        "chatbot_refused": ids("chatbot_refused"), "absent": absent, "unknown": ids("unknown"),
        "closed": ids("closed"), "abandoned": ids("abandoned")})
    return {"labeller": labeller, "source": source, "copy": copy, "outcomes": outcomes, "absent": absent}


def _model_name(lines: list[str]) -> str | None:
    """The name on the MODEL: line, if the first line that is not blank is one and names something."""
    first = next((line for line in lines if line.strip()), None)
    match = _MODEL_LINE.fullmatch(first.strip(_STRIP)) if first is not None else None
    return (match.group(1).strip(_STRIP) or None) if match else None


def _split(lines: list[str]) -> tuple[dict[str, list[str]], list[str]]:
    """The file's replies, {batch id: [piece, ...]} in the order the file gives them, and the ids its
    REFUSED lines name. Each piece starts with a clean BATCH,<id> line, which keeps the line's own
    ending, so the parsers find it; REFUSED lines are taken out of the pieces."""
    pieces: dict[str, list[list[str]]] = {}
    refused: list[str] = []
    current: list[str] | None = None
    for line in lines:
        bare = line.strip(_STRIP)
        batch, refusal = _BATCH_LINE.fullmatch(bare), _REFUSED_LINE.fullmatch(bare)
        if batch:
            current = [f"BATCH,{batch.group(1)}{line[len(line.splitlines()[0]):]}"]
            pieces.setdefault(batch.group(1), []).append(current)
        elif refusal:
            refused.append(refusal.group(1))
        elif current is not None:
            current.append(line)
    return {batch_id: ["".join(piece) for piece in found] for batch_id, found in pieces.items()}, list(dict.fromkeys(refused))


def _outcome(batch_id: str, outcome: str, copies: int = 0) -> dict:
    """What the import did with one batch. outcome is "stored", "refused" (every copy failed the reply
    checks), "not_stored" (a copy failed for another reason), "chatbot_refused" (a REFUSED line only),
    "unknown", "closed" or "abandoned". report is ingest's report for the copy stored, used that copy's
    number (counting from 1 in file order), and failed one {"copy", "why", "refused"} per copy tried and
    not stored, in the order tried."""
    return {"batch_id": batch_id, "outcome": outcome, "copies": copies, "used": None, "report": None, "failed": []}


def _state_of(batch_id: str) -> str:
    """"unknown", "abandoned", "closed" (ingested) or "open"."""
    try:
        record = store.load_manifest(batch_id)
    except store.UnknownBatch:
        return "unknown"
    if record.get("abandoned_at") is not None:
        return "abandoned"
    return "closed" if record.get("ingested_at") is not None else "open"


def _ingest_copies(batch_id: str, copies: list[str], labeller: str) -> dict:
    state = _state_of(batch_id)
    outcome = _outcome(batch_id, state, len(copies))
    if state != "open":
        return outcome
    # The last copy first: a user who pasted a batch again usually added the new reply after the old one.
    for n in range(len(copies), 0, -1):
        try:
            report = workflow.ingest(copies[n - 1], labeller)
        except store.PoolChanged:
            raise           # a frozen pool changed on disk: no reply is to blame, so the import stops
        except workflow.ReplyRefused as error:
            outcome["failed"].append({"copy": n, "why": error.why, "refused": True})
        except ValueError as error:
            outcome["failed"].append({"copy": n, "why": str(error), "refused": False})
        else:
            return {**outcome, "outcome": "stored", "used": n, "report": report}
    # Only a reply that failed its checks counts toward abandoning the batch, never a store error.
    return {**outcome, "outcome": "refused" if all(f["refused"] for f in outcome["failed"]) else "not_stored"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
