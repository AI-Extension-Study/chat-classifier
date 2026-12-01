"""Rounds: the paste loop run elsewhere, one folder of batches out and one file of replies back.

`export` writes a folder that holds every batch it can make now: the open batches, unchanged, and a new
batch for every piece of free work whose inputs exist, across all phases (the phase order does not gate
an export, and max_open_batches does not apply). A Claude Code session with Claude in Chrome runs those
batches through ChatGPT's Instant model, each in a new temporary chat, as the folder's INSTRUCTIONS.md says,
and the folder's run.sh collects every reply in one file, replies.md. `import` splits that file at its
BATCH, lines and ingests each reply with workflow.ingest and all its checks.

data/rounds.jsonl logs both, in order: an "export" line per round and an "import" line per file, with
the file's sha256, so the same file is never imported twice. From it come the next round's number; the
open batches still out with the user (exported since the latest import that counted, one naming at
least one of them), which an export leaves out, since their replies are still to come; and the batches
refused at two imports that counted, by a reply that failed its checks or by a REFUSED,<id> line, which
the next export abandons, so that their work goes back in the queue. A line REFUSED,<id>,<n> names the
item or cell the chatbot would not do: the import sets it aside and abandons the batch at once.
"""

import hashlib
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
RUNNER_FILE = REPO_ROOT / "train" / "config" / "round-run.sh"   # copied into each round folder as run.sh
REFUSALS_TO_ABANDON = 2     # imports that refused a batch's reply before the next export abandons it
_SIZES = ("max_label_items", "max_paste_chars", "gen_cells_per_batch")
# A BATCH, REFUSED or MODEL line counts once spaces and backticks are stripped from both ends, so one
# written as inline code, or glued to a code fence, still counts.
_STRIP = string.whitespace + "`"
_BATCH_LINE = re.compile(r"BATCH,\s*(\S+)")
# REFUSED,<id>, or REFUSED,<id>,<n> with n the <<<ITEM n>>> number of a label batch or the n-th CELL of
# a generator batch. Whatever follows the second comma is kept, so a line whose n is no number is still
# a REFUSED line, and is reported.
_REFUSED_LINE = re.compile(r"REFUSED,\s*([^\s,]+)\s*(?:,\s*(.*))?")
_NUMBER = re.compile("[0-9]+")
_MODEL_LINE = re.compile(r"MODEL\s*:\s*(.*)", re.IGNORECASE)


# Export

def export(out: Path | None = None) -> dict:
    """Write the next round's folder, data/exports/round-<k>/ or out, and log it in data/rounds.jsonl.

    First the open batches refused at two imports are abandoned, so that their work can go in a new
    batch of this round. Then every phase, in phases.json order, makes batches until it has nothing more
    to hand out now. The folder gets every open batch except those still out with the user, generator
    batches first: INSTRUCTIONS.md (train/config/export-instructions.md, filled), run.sh (a copy of
    train/config/round-run.sh, executable), ALL.md (each paste between ===== BEGIN <id> ===== and
    ===== END <id> ===== lines), batches/<id>.txt (byte copies of data/batches/<id>.txt) and round.json.
    Each batch's record gets "round", the round that first exported it.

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
    runner = RUNNER_FILE.read_bytes()
    _instructions(template, 0, 0, 0, Path("/"))     # a bad template is refused before anything is written
    events = store.read_round_events()
    k = 1 + max((event["round"] for event in events if event["event"] == "export"), default=0)
    folder = Path(out).absolute() if out is not None else store.data_dir() / "exports" / f"round-{k}"
    if folder.exists():
        raise FileExistsError(f"{folder} exists, and a round's folder is never overwritten. If an export stopped "
                              "before it logged the round, remove the folder and export again.")
    abandoned = _abandon_refused(events)
    # Passes over the phases until one makes no batch. The repeat gap counts label batch numbers, so the
    # batches of a later phase can make an earlier phase's repeat due after that phase's turn has passed.
    made = True
    while made:
        made = False
        for phase in phases:
            made = _make_all(phase["name"]) or made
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
    filled = _instructions(template, k, len(batch_ids["gen"]), len(batch_ids["label"]), folder)
    # store.open_batches() lists G before L, oldest first, so ids is in ALL.md's order already.
    chars = _write_folder(folder, ids, filled, runner, meta)
    for batch_id in ids:
        store.note_round(batch_id, k)
    # Logged last: an export that stops before this line leaves a folder that the next export refuses to
    # overwrite, never a logged round without its folder.
    store.append_round_event({"event": "export", **meta, "folder": str(folder), "abandoned": abandoned})
    return {"round": k, "folder": folder, "batch_ids": batch_ids, "counts": _counts(phases, records), "chars": chars,
            "abandoned": abandoned, "waiting": {}, "complete": False, "current": None}


def _instructions(template: str, k: int, n_gen: int, n_label: int, folder: Path) -> str:
    """INSTRUCTIONS.md: the template with its five placeholders filled, FOLDER with the round folder's
    absolute path (the runner is handed the file's text, not its place). Raises ValueError if any other
    {{...}} is left, such as a misspelt placeholder."""
    filled = (template.replace("{{ROUND}}", str(k)).replace("{{N_BATCHES}}", str(n_gen + n_label))
              .replace("{{N_GEN}}", str(n_gen)).replace("{{N_LABEL}}", str(n_label)).replace("{{FOLDER}}", str(folder)))
    if "{{" in filled:
        raise ValueError(f"{INSTRUCTIONS_FILE} has a placeholder other than {{{{ROUND}}}}, {{{{N_BATCHES}}}}, "
                         "{{N_GEN}}, {{N_LABEL}} and {{FOLDER}}")
    return filled


def _abandon_refused(events: list[dict]) -> list[str]:
    """Abandon the open batches refused at REFUSALS_TO_ABANDON imports that counted, and return their ids.
    An import refuses a batch when its reply there failed the checks, or when a bare REFUSED line (or a
    numbered one that cannot apply) names it; it counts once per import either way."""
    refusals = Counter(batch_id for event in events if event["event"] == "import" and event["counts"]
                       for batch_id in set(event["refused"]) | set(event["chatbot_refused"]))
    abandoned = [batch_id for batch_id in store.open_batches() if refusals[batch_id] >= REFUSALS_TO_ABANDON]
    for batch_id in abandoned:
        workflow.abandon(batch_id)
    return abandoned


def _make_all(phase: str) -> bool:
    """Make batches of the phase, whatever max_open_batches says, until it has nothing more to hand out:
    the rest of its work is in open batches, waits for a gen phase or a repeat gap, or the phase is
    complete. Returns whether it made any. Each batch takes at least one item or cell that nothing else
    holds, so this ends, and so do export's passes."""
    made = False
    while True:
        try:
            workflow.next_batch(phase=phase, cap_open=False)
        except (workflow.WaitForOpen, workflow.PhaseComplete):
            return made
        made = True


def _sent(events: list[dict]) -> dict[str, int]:
    """The batches out with the user: exported since the latest import that counted, with the round that
    last exported each. Their replies are still to come, so an export leaves them out while they stay
    open. An import counts when it names at least one of them; one that names none (a second file for a
    round that came back, or the wrong file) leaves them out."""
    sent: dict[str, int] = {}
    for event in events:
        if event["event"] == "export":
            sent.update({batch_id: event["round"] for ids in event["batch_ids"].values() for batch_id in ids})
        elif event["counts"]:
            sent = {}
    return sent


def _write_folder(folder: Path, ids: list[str], instructions: str, runner: bytes, meta: dict) -> int:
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
            ending = b"" if paste.endswith(b"\n") else b"\n"
            parts.append(f"===== BEGIN {batch_id} =====\n".encode("utf-8") + paste + ending
                         + f"===== END {batch_id} =====\n\n".encode("utf-8"))
        (tmp / "ALL.md").write_bytes(b"".join(parts))
        (tmp / "INSTRUCTIONS.md").write_bytes(instructions.encode("utf-8"))
        (tmp / "run.sh").write_bytes(runner)
        (tmp / "run.sh").chmod(0o755)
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

    The labeller is <name> from the file's first non-blank line, MODEL: <name> (run.sh writes
    "chatgpt.com <the model menu's name>"), or labeller when given; a file with neither is refused. The file is split at every line that is exactly
    BATCH,<id> once spaces and backticks are stripped from both ends: each piece runs from its BATCH
    line to the next one or to the end of the file, and text before the first is ignored. Each piece
    goes to workflow.ingest. When an id has several pieces, they are tried from the last to the first,
    and the first that ingests wins. Unknown ids, closed or abandoned batches and refused replies are
    reported, and the import goes on.

    REFUSED lines are the user's notes that the chatbot refused a batch; they apply to a batch that is
    open and that no reply in the file stored. A bare REFUSED,<id> leaves it open and counts as a refusal
    toward the export's two-import rule. REFUSED,<id>,<n> sets item or cell n aside, as workflow.skip
    does, and abandons the batch, so the next export re-batches the rest; one whose n cannot apply (out
    of range, or no number) is reported, sets nothing aside and counts as a bare line. A REFUSED line
    for a batch that is not open is reported and changes nothing.

    The import counts as its round coming back only if it names a batch that is out (exported since the
    latest import that counted). One that names none, such as a second file for a round that came back
    or the wrong file, leaves the batches out where they are, and no refusal in it counts.

    Returns {"labeller", "source", "copy", "outcomes", "absent", "counts"}: copy is the byte copy kept
    in data/imports/, outcomes one dict per batch the file names (see _outcome), known batches G before L
    and then unknown ids, and absent the open batches an export sent out that the file does not name.
    Refuses (ValueError), writing nothing, a file whose bytes a completed import read already (the log
    keeps each import's sha256), a file that is not UTF-8, has no model name, or holds no BATCH, or
    REFUSED, line.
    """
    path = Path(path)
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    events = store.read_round_events()
    # Only a completed import is logged, so one that stopped halfway can be run again.
    earlier = next((e for e in events if e["event"] == "import" and e["sha256"] == digest), None)
    if earlier is not None:
        raise ValueError(f"{path} was imported already, at {earlier['at']} (kept as {earlier['copy']}): importing it "
                         "again would count it twice")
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
        labeller, source = name, "the file's MODEL: line"
    pieces, refusals = _split(lines)
    if not pieces and not refusals:
        raise ValueError(f"{path} has no BATCH, line and no REFUSED, line, so it holds no reply")
    # The import counts as its round coming back only if it names a batch that is out.
    counts = bool(set(_sent(events)) & (set(pieces) | set(refusals)))
    copy = store.keep_import(path.name, data)
    found = {batch_id: _ingest_copies(batch_id, copies, labeller) for batch_id, copies in pieces.items()}
    # The REFUSED lines after the replies, so that they apply only to a batch no reply in the file stored.
    for batch_id, marks in refusals.items():
        found[batch_id] = _apply_refused(batch_id, marks, found.get(batch_id))
    exported = {batch_id for event in events if event["event"] == "export"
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
        "event": "import", "at": _now(), "file": str(path.absolute()), "copy": str(copy), "sha256": digest,
        "labeller": labeller, "counts": counts,
        "stored": ids("stored"), "refused": whys("refused"), "not_stored": whys("not_stored"),
        "chatbot_refused": [o["batch_id"] for o in outcomes if o["refused_line"]],
        "set_aside": {o["batch_id"]: o["set_aside"] for o in outcomes if o["outcome"] == "set_aside"},
        "notes": {o["batch_id"]: o["notes"] for o in outcomes if o["notes"]},
        "absent": absent, "unknown": ids("unknown"), "closed": ids("closed"), "abandoned": ids("abandoned")})
    return {"labeller": labeller, "source": source, "copy": copy, "outcomes": outcomes, "absent": absent,
            "counts": counts}


def _model_name(lines: list[str]) -> str | None:
    """The name on the MODEL: line, if the first line that is not blank is one and names something."""
    first = next((line for line in lines if line.strip()), None)
    match = _MODEL_LINE.fullmatch(first.strip(_STRIP)) if first is not None else None
    return (match.group(1).strip(_STRIP) or None) if match else None


def _split(lines: list[str]) -> tuple[dict[str, list[str]], dict[str, list[str | None]]]:
    """The file's replies, {batch id: [piece, ...]} in the order the file gives them, and its REFUSED
    lines, {batch id: [what follows the second comma, or None for a bare line, ...]} without repeats.
    Each piece starts with a clean BATCH,<id> line, which keeps the line's own ending, so the parsers
    find it; REFUSED lines are taken out of the pieces."""
    pieces: dict[str, list[list[str]]] = {}
    refusals: dict[str, list[str | None]] = {}
    current: list[str] | None = None
    for line in lines:
        bare = line.strip(_STRIP)
        batch, refusal = _BATCH_LINE.fullmatch(bare), _REFUSED_LINE.fullmatch(bare)
        if batch:
            current = [f"BATCH,{batch.group(1)}{line[len(line.splitlines()[0]):]}"]
            pieces.setdefault(batch.group(1), []).append(current)
        elif refusal:
            marks = refusals.setdefault(refusal.group(1), [])
            mark = (refusal.group(2) or "").strip() or None
            if mark not in marks:
                marks.append(mark)
        elif current is not None:
            current.append(line)
    return {batch_id: ["".join(piece) for piece in found] for batch_id, found in pieces.items()}, refusals


def _outcome(batch_id: str, outcome: str, copies: int = 0) -> dict:
    """What the import did with one batch. outcome is "stored", "refused" (every copy failed the reply
    checks), "not_stored" (a copy failed for another reason), "chatbot_refused" (REFUSED lines and no
    reply), "set_aside" (a numbered REFUSED line set its item or cell aside and abandoned it), "unknown",
    "closed" or "abandoned". report is ingest's report for the copy stored, used that copy's number
    (counting from 1 in file order), failed one {"copy", "why", "refused"} per copy tried and not stored,
    in the order tried, set_aside one {"n", "id"} per item or cell set aside, and notes the REFUSED lines
    that could not do what they asked, with why. refused_line is true when a bare REFUSED line, or a
    numbered one that cannot apply, names the batch while it stays open: it counts as a refusal.
    labels_stored is true for a label batch whose labels an interrupted ingest or import stored."""
    return {"batch_id": batch_id, "outcome": outcome, "copies": copies, "used": None, "report": None, "failed": [],
            "set_aside": [], "notes": [], "refused_line": False, "labels_stored": False}


def _apply_refused(batch_id: str, marks: list[str | None], outcome: dict | None) -> dict:
    """What the file's REFUSED lines do to one batch, given the outcome of its replies in the file, if any."""
    if outcome is None:
        state = _state_of(batch_id)
        if state != "open":
            return _outcome(batch_id, state)    # reported as unknown, closed or abandoned; nothing changes
        outcome = _outcome(batch_id, "chatbot_refused")
    elif outcome["outcome"] not in ("refused", "not_stored"):
        if outcome["outcome"] == "stored":
            outcome["notes"] += [f"{_refused_line(batch_id, mark)}: a reply in the file was stored, so it changes "
                                 "nothing" for mark in marks]
        return outcome
    # A numbered line whose number cannot apply still says the chatbot refused the batch: it sets nothing
    # aside and counts as a bare line.
    bare = None in marks
    for mark in (mark for mark in marks if mark is not None):
        line = _refused_line(batch_id, mark)
        if not _NUMBER.fullmatch(mark):
            outcome["notes"].append(f"{line}: {mark!r} is not a number; it sets nothing aside")
            bare = True
            continue
        try:
            done = workflow.skip(batch_id, int(mark))
        except ValueError as error:           # n out of range, or a cell whose chats are stored
            outcome["notes"].append(f"{line}: {error}; it sets nothing aside")
            bare = True
            continue
        outcome["set_aside"].append({"n": int(mark), "id": done["id"]})
    if outcome["set_aside"]:
        workflow.abandon(batch_id)
        return {**outcome, "outcome": "set_aside"}
    return {**outcome, "refused_line": bare}


def _refused_line(batch_id: str, mark: str | None) -> str:
    return f"REFUSED,{batch_id}" + ("" if mark is None else f",{mark}")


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
    if all(f["refused"] for f in outcome["failed"]):
        return {**outcome, "outcome": "refused"}
    # A label batch whose labels are stored already: an ingest or import stopped between storing them and
    # closing the batch, and abandoning it is the way out (its labels stay).
    stored = any(label.batch_id == batch_id for label in store.read_labels())
    return {**outcome, "outcome": "not_stored", "labels_stored": stored}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
