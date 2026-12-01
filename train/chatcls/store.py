"""The data directory: pools, labels, batches, raw replies, set-aside records, the rounds log, imported
files and MANIFEST.json. Also the reports folder, and each version's record in it.

Every file is written to a temporary file beside it and then renamed over it with os.replace, so a
crash or an encoding error leaves the old file or the new one, never part of one. An append writes
the old bytes unchanged plus the new lines the same way. A frozen pool is written once and
MANIFEST.json records its sha256, which every read checks; the synthetic item pools are append-only
and have no hash.
"""

import hashlib
import json
import math
import os
import re
import secrets
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

from chatcls.items import Item, items_from_text, write_items
from chatcls.taxonomy import GROUP_OF, INTENTS, REPO_ROOT, WORK_CODES

_POOL_NAME = re.compile("[a-z0-9]+(-[a-z0-9]+)*")
# The ids next_batch_id writes: four digits, then no leading zero from 10000 on, so that no two ids
# share a sequence number. Checking every id also keeps pasted text from naming a path outside data/.
_BATCH_ID = re.compile("([LG])([0-9]{4}|[1-9][0-9]{4,})")
_PREFIX = {"label": "L", "gen": "G"}


class PoolExists(Exception):
    """The pool is frozen: its file exists, or MANIFEST.json records it with other contents."""


class AlreadyIngested(Exception):
    """The batch already has a reply, or was already ingested."""


class UnknownBatch(KeyError):
    """No batch with this id was saved in this data directory. A KeyError, so that callers catching
    KeyError still see it, while the CLI can catch it by name and leave other KeyErrors as bugs."""


class PoolChanged(ValueError):
    """A frozen pool's file no longer hashes to the sha256 MANIFEST.json records for it."""


def data_dir() -> Path:
    """$CHATCLS_DATA if set and not empty (the tests point it at a temporary directory), else <repo>/data."""
    env = os.environ.get("CHATCLS_DATA")
    return Path(env) if env else REPO_ROOT / "data"


def reports_dir() -> Path:
    """$CHATCLS_REPORTS if set and not empty (the tests point it at a temporary directory), else <repo>/reports, where
    model-eval writes reports/v<N>/."""
    env = os.environ.get("CHATCLS_REPORTS")
    return Path(env) if env else REPO_ROOT / "reports"


def recorded_sha256(version: int) -> str | None:
    """Version N's record: the model sha256 in reports/v<N>/metrics.json, which model-eval wrote for the file it
    evaluated as version N and which git keeps (data/models/ it ignores). None when there is no such file.

    A model changes only with its version, so training refuses other bytes for a recorded version and model-eval
    refuses another file's report. Raises ValueError for a metrics.json that names no model sha256, so that a broken
    record never reads as no record.
    """
    path = reports_dir() / f"v{version}" / "metrics.json"
    if not path.exists():
        return None
    try:
        sha256 = json.loads(path.read_text(encoding="utf-8"))["model"]["sha256"]
    except (ValueError, KeyError, TypeError):
        sha256 = None
    if not isinstance(sha256, str):
        raise ValueError(f"{path} names no model sha256, so version {version}'s record cannot be read")
    return sha256


# Writing

@contextmanager
def _replacing(path: Path) -> Iterator[Path]:
    """Yield a temporary path beside path. If the block finishes, that file replaces path; if it
    raises, the temporary file is removed and path is left as it was."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A leading dot and a .tmp suffix, so no name the store looks for can match a leftover.
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        yield tmp
        fd = os.open(tmp, os.O_RDONLY)
        try:
            os.fsync(fd)    # the bytes reach the disk before the rename that makes them the file
        finally:
            os.close(fd)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_bytes(path: Path, data: bytes) -> None:
    with _replacing(path) as tmp:
        tmp.write_bytes(data)


def _write_json(path: Path, value: dict, sort_keys: bool = False) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=sort_keys) + "\n"
    _write_bytes(path, text.encode("utf-8"))


def _old_bytes(path: Path) -> bytes:
    """The file's bytes, b"" if there is none. A last line without its newline is refused, since the
    next line written would join it."""
    old = path.read_bytes() if path.exists() else b""
    if old and not old.endswith(b"\n"):
        raise ValueError(f"{path} does not end with a newline; fix it by hand before adding lines")
    return old


def _some(ids: Sequence[str], k: int = 5) -> str:
    """The first k ids, for a message that stays one line."""
    return ", ".join(ids[:k]) + (f" and {len(ids) - k} more" if len(ids) > k else "")


def _repeated(ids: Sequence[str]) -> list[str]:
    return sorted(i for i, count in Counter(ids).items() if count > 1)


# MANIFEST.json

def _manifest_path() -> Path:
    return data_dir() / "MANIFEST.json"


def _read_manifest() -> dict:
    path = _manifest_path()
    if not path.exists():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return manifest


def _write_manifest(manifest: dict) -> None:
    # Sorted keys, so a diff of the committed file shows only what changed.
    _write_json(_manifest_path(), manifest, sort_keys=True)


def record_manifest(key: str, value: dict) -> None:
    """Merge value's fields into MANIFEST.json[key]. Other keys, and fields value leaves out, stay.

    "pools" is refused: only freeze_pool and freeze_records write it, so nothing else can change the
    sha256 recorded for a frozen pool.
    """
    if key == "pools":
        raise ValueError("MANIFEST.json's pools are recorded only by freeze_pool and freeze_records")
    manifest = _read_manifest()
    manifest[key] = {**manifest.get(key, {}), **value}
    _write_manifest(manifest)


# Pools

def _pool_path(name: str) -> Path:
    if not _POOL_NAME.fullmatch(name):
        raise ValueError(f"pool name {name!r}: use lowercase letters and digits, joined by dashes")
    return data_dir() / "pools" / f"{name}.jsonl"


def _freeze(name: str, n: int, write: Callable[[Path], None], ids: Sequence[str] = ()) -> Path:
    path = _pool_path(name)
    if path.exists():
        raise PoolExists(f"{path} exists, and a frozen pool is never rewritten")
    if n == 0:
        raise ValueError(f"pool {name} has nothing to freeze")
    repeated = _repeated(ids)
    if repeated:
        raise ValueError(f"pool {name}: ids appear more than once: {_some(repeated)}")
    with _replacing(path) as tmp:
        write(tmp)
        digest = hashlib.sha256(tmp.read_bytes()).hexdigest()
        manifest = _read_manifest()
        recorded = manifest.get("pools", {}).get(name)
        if recorded is not None and recorded.get("sha256") != digest:
            raise PoolExists(f"MANIFEST.json records pool {name} with sha256 {recorded.get('sha256')}, "
                             f"but this one hashes to {digest}. A frozen pool is never rewritten; if the "
                             f"change is deliberate, remove pools.{name} from MANIFEST.json first.")
        # The hash goes in before the file appears. If the rename then fails, freezing the same
        # contents again succeeds and anything else is refused.
        manifest.setdefault("pools", {})[name] = {"sha256": digest, "n": n}
        _write_manifest(manifest)
    return path


def freeze_pool(name: str, items: Sequence[Item]) -> Path:
    """Write data/pools/<name>.jsonl once, and record its sha256 and size under pools.<name> in
    MANIFEST.json.

    Raises PoolExists if the file exists, or if MANIFEST.json records the pool with other contents
    (the file was lost and is being rebuilt differently). Raises ValueError for an empty pool or an
    id that appears twice.
    """
    items = list(items)
    return _freeze(name, len(items), lambda tmp: write_items(tmp, items), [item.item_id for item in items])


def _pool_bytes(name: str) -> bytes:
    """The bytes of data/pools/<name>.jsonl. A frozen pool's bytes must hash to the sha256 that
    MANIFEST.json records, or PoolChanged is raised: an editor or a sync tool may have touched the
    file. An append-only pool is not frozen and is not checked."""
    path = _pool_path(name)
    recorded = _read_manifest().get("pools", {}).get(name)
    data = path.read_bytes()
    if recorded is not None:
        digest = hashlib.sha256(data).hexdigest()
        if digest != recorded.get("sha256"):
            raise PoolChanged(f"{path} hashes to {digest}, but MANIFEST.json records {recorded.get('sha256')} for "
                              f"pool {name}. A frozen pool is never rewritten: restore the file, or find what changed it.")
    return data


def read_pool(name: str, missing_ok: bool = False) -> list[Item]:
    """The pool's items. With missing_ok, a pool that has no file and is not frozen (an append-only
    pool before its first append) reads as empty; a frozen pool whose file is missing still raises.
    A frozen pool whose bytes changed raises PoolChanged."""
    path = _pool_path(name)
    if missing_ok and not path.exists() and name not in _read_manifest().get("pools", {}):
        return []
    return items_from_text(_pool_bytes(name).decode("utf-8"))


def append_pool_items(name: str, items: Sequence[Item]) -> None:
    """Add items to the end of an append-only pool (the synthetic chats), creating it if needed.

    The bytes already in the file stay as they are. Raises PoolExists for a frozen pool, and
    ValueError for an id already in the pool or repeated among items; then nothing is written.
    """
    items = list(items)
    path = _pool_path(name)
    if name in _read_manifest().get("pools", {}):
        raise PoolExists(f"pool {name} is frozen, so nothing can be added to it")
    old = _old_bytes(path)
    present = {json.loads(line)["item_id"] for line in old.decode("utf-8").split("\n") if line}
    ids = [item.item_id for item in items]
    already = sorted(present.intersection(ids))
    if already:
        raise ValueError(f"pool {name} already has {_some(already)}")
    repeated = _repeated(ids)
    if repeated:
        raise ValueError(f"ids appear more than once among the items for pool {name}: {_some(repeated)}")
    if not items:
        return
    with _replacing(path) as tmp:
        write_items(tmp, items)    # the new lines, in items.py's format
        tmp.write_bytes(old + tmp.read_bytes())


def freeze_records(name: str, rows: Sequence[dict]) -> Path:
    """freeze_pool for plain JSON rows, such as the synthetic cells, with the same rules."""
    rows = list(rows)

    def write(tmp: Path) -> None:
        # One row per line: json.dumps escapes newlines inside strings, as in items.write_items.
        tmp.write_bytes("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8"))

    return _freeze(name, len(rows), write)


def read_records(name: str) -> list[dict]:
    """The rows freeze_records wrote. A frozen file whose bytes changed raises PoolChanged."""
    # Split on "\n" only, as items.read_items does: ensure_ascii=False leaves U+2028 and the like as is.
    text = _pool_bytes(name).decode("utf-8")
    return [json.loads(line) for line in text.split("\n") if line]


# Labels

@dataclass(frozen=True)
class LabelRecord:
    item_id: str
    batch_id: str       # a label batch: L0001, L0002, ...
    position: int       # the item's number in that batch
    work: str           # "work" or "non_work"
    intent: str         # one of taxonomy.INTENTS
    topic: str          # one of the 24 categories
    topic_group: str    # taxonomy.GROUP_OF[topic]
    labeller: str       # the model that labelled it, as ingest was told (workflow.DEFAULT_LABELLER by default)
    labelled_at: str
    is_repeat: bool     # the item's second label, for test-retest agreement


def _labels_path() -> Path:
    return data_dir() / "labels.jsonl"


def _parse_labels(data: bytes) -> list[LabelRecord]:
    return [LabelRecord(**json.loads(line)) for line in data.decode("utf-8").split("\n") if line]


def _label_problems(record: LabelRecord) -> list[str]:
    problems = []
    if record.work not in WORK_CODES.values():
        problems.append(f"work {record.work!r}")
    if record.intent not in INTENTS:
        problems.append(f"intent {record.intent!r}")
    if record.topic not in GROUP_OF:
        problems.append(f"topic {record.topic!r}")
    elif record.topic_group != GROUP_OF[record.topic]:
        problems.append(f"topic_group {record.topic_group!r}, where Table 3 puts {record.topic} "
                        f"in {GROUP_OF[record.topic]}")
    match = _BATCH_ID.fullmatch(record.batch_id)
    if not match or match.group(1) != "L":
        problems.append(f"batch_id {record.batch_id!r} is not a label batch")
    if not isinstance(record.is_repeat, bool):
        problems.append(f"is_repeat {record.is_repeat!r} is not True or False")
    return problems


def append_labels(records: Sequence[LabelRecord]) -> None:
    """Add records to data/labels.jsonl. The bytes already there stay as they are.

    Every record is checked before anything is written, and one bad record means none is. Raises
    ValueError for a value outside the label sets, a topic_group other than Table 3's group for the
    topic, a batch id that is not a label batch's, or a second label for an item from one batch.
    """
    records = list(records)
    path = _labels_path()
    old = _old_bytes(path)
    seen = {(label.item_id, label.batch_id) for label in _parse_labels(old)}
    for record in records:
        problems = _label_problems(record)
        if problems:
            raise ValueError(f"label of {record.item_id} in {record.batch_id}: {'; '.join(problems)}")
        if (record.item_id, record.batch_id) in seen:
            raise ValueError(f"{record.item_id} already has a label from batch {record.batch_id}")
        seen.add((record.item_id, record.batch_id))
    if not records:
        return
    new = "".join(json.dumps(asdict(record), ensure_ascii=False) + "\n" for record in records)
    _write_bytes(path, old + new.encode("utf-8"))


def read_labels() -> list[LabelRecord]:
    """Every label in data/labels.jsonl, in the order written; [] before the first."""
    path = _labels_path()
    return _parse_labels(path.read_bytes()) if path.exists() else []


def first_labels(records: Iterable[LabelRecord]) -> dict[str, LabelRecord]:
    """Each item's reference label, by item id: its first record that is not is_repeat, in the order given (read_labels
    gives the order written). A later first label of the same item does not replace it."""
    first: dict[str, LabelRecord] = {}
    for record in records:
        if not record.is_repeat:
            first.setdefault(record.item_id, record)
    return first


# Batches and replies

def _batch_path(batch_id: str, folder: str, suffix: str) -> Path:
    if not _BATCH_ID.fullmatch(batch_id):
        raise ValueError(f"{batch_id!r} is not a batch id like L0001 or G0001")
    return data_dir() / folder / f"{batch_id}{suffix}"


def _seq(batch_id: str) -> int:
    """The batch's sequence number, the number in its id: L0004 is 4."""
    match = _BATCH_ID.fullmatch(batch_id)
    if not match:
        raise ValueError(f"{batch_id!r} is not a batch id like L0001 or G0001")
    return int(match.group(2))


def next_batch_id(kind: str) -> str:
    """The next id of kind "label" (L0001, L0002, ...) or "gen" (G0001, ...).

    Every saved batch counts, abandoned ones too, so an id is never given out twice and a late reply
    to an abandoned batch cannot match a new one.
    """
    if kind not in _PREFIX:
        raise ValueError(f"unknown batch kind {kind!r}; expected one of: {', '.join(_PREFIX)}")
    prefix = _PREFIX[kind]
    folder = data_dir() / "batches"
    paths = list(folder.iterdir()) if folder.is_dir() else []
    stems = {path.stem for path in paths if path.suffix in (".txt", ".json")}
    numbers = [_seq(stem) for stem in stems if _BATCH_ID.fullmatch(stem) and stem.startswith(prefix)]
    return f"{prefix}{max(numbers, default=0) + 1:04d}"


def paste_path(batch_id: str) -> Path:
    """data/batches/<id>.txt, where save_batch writes the batch's paste."""
    return _batch_path(batch_id, "batches", ".txt")


def save_batch(batch_id: str, paste_text: str, manifest: dict) -> None:
    """Write the paste to data/batches/<id>.txt and the batch's record to <id>.json.

    Raises FileExistsError if either exists: a reply's rows are matched to items through the record,
    so a batch is never overwritten.
    """
    paste = paste_path(batch_id)
    record = _batch_path(batch_id, "batches", ".json")
    if paste.exists() or record.exists():
        raise FileExistsError(f"batch {batch_id} already exists in {paste.parent}")
    _write_bytes(paste, paste_text.encode("utf-8"))
    _write_json(record, manifest)    # last, so a batch with a record always has its paste


def load_manifest(batch_id: str) -> dict:
    """The record saved with the batch. Raises UnknownBatch, a KeyError, for an unknown batch."""
    if not _BATCH_ID.fullmatch(batch_id):
        raise UnknownBatch(f"unknown batch {batch_id}")
    path = _batch_path(batch_id, "batches", ".json")
    if not path.exists():
        raise UnknownBatch(f"unknown batch {batch_id}")
    return json.loads(path.read_text(encoding="utf-8"))


def batch_ids() -> list[str]:
    """Ids of every saved batch, abandoned and ingested ones too: G before L, oldest first."""
    folder = data_dir() / "batches"
    if not folder.is_dir():
        return []
    return sorted((path.stem for path in folder.glob("*.json") if _BATCH_ID.fullmatch(path.stem)),
                  key=lambda batch_id: (batch_id[0], _seq(batch_id)))


def open_batches() -> list[str]:
    """Ids of saved batches with no ingested_at and no abandoned_at: G before L, oldest first."""
    return [batch_id for batch_id in batch_ids() if _is_open(load_manifest(batch_id))]


def _is_open(record: dict) -> bool:
    return record.get("ingested_at") is None and record.get("abandoned_at") is None


def _end_batch(batch_id: str, field: str, when: str, fields: dict | None = None) -> None:
    record = load_manifest(batch_id)
    if record.get("ingested_at") is not None:
        raise AlreadyIngested(f"batch {batch_id} was ingested at {record['ingested_at']}")
    if record.get("abandoned_at") is not None:
        raise ValueError(f"batch {batch_id} was abandoned at {record['abandoned_at']}")
    fields = fields or {}
    clash = sorted(set(fields) & (set(record) | {"ingested_at", "abandoned_at"}))
    if clash:
        raise ValueError(f"batch {batch_id}: closing it cannot set {', '.join(clash)}")
    _write_json(_batch_path(batch_id, "batches", ".json"), {**record, **fields, field: when})


def close_batch(batch_id: str, ingested_at: str, fields: dict | None = None) -> None:
    """Mark an open batch ingested, adding fields (a generator batch's accepted cells and skips) to its
    record in the same write, so a closed batch always carries them.

    Raises AlreadyIngested if it was ingested, ValueError if it was abandoned or if a field is one
    the record already has.
    """
    _end_batch(batch_id, "ingested_at", ingested_at, fields)


def abandon_batch(batch_id: str) -> None:
    """Mark an open batch abandoned, so its items go back into the queue. Its id is never reused.

    Raises AlreadyIngested if the batch was ingested (its labels are stored), ValueError if it was
    abandoned already.
    """
    _end_batch(batch_id, "abandoned_at", datetime.now(timezone.utc).isoformat(timespec="seconds"))


def note_round(batch_id: str, round_no: int) -> None:
    """Add "round", the number of the round that first exported the batch, to its record. A record that
    has one keeps it, so a batch exported again keeps its first round."""
    record = load_manifest(batch_id)
    if "round" not in record:
        _write_json(_batch_path(batch_id, "batches", ".json"), {**record, "round": round_no})


def save_reply(batch_id: str, text: str, replace: bool = False) -> Path:
    """Write the raw reply to data/replies/<id>.txt.

    Raises AlreadyIngested if the batch already has a reply, unless replace. A replaced reply is
    kept as <id>.replaced-<k>.txt, since the raw replies are the only record of the user's pastes.
    """
    path = _batch_path(batch_id, "replies", ".txt")
    if path.exists():
        if not replace:
            raise AlreadyIngested(f"batch {batch_id} already has a reply in {path}")
        k = 1
        while path.with_name(f"{batch_id}.replaced-{k}.txt").exists():
            k += 1
        _write_bytes(path.with_name(f"{batch_id}.replaced-{k}.txt"), path.read_bytes())
    _write_bytes(path, text.encode("utf-8"))
    return path


# Set-aside items and cells

_SET_ASIDE_KEYS = {"pool", "id", "set_aside", "strikes", "batch_id", "n", "at"}


def _set_aside_path() -> Path:
    return data_dir() / "set_aside.jsonl"


def _set_aside_problems(record: dict) -> list[str]:
    if set(record) != _SET_ASIDE_KEYS:
        return [f"its keys must be {', '.join(sorted(_SET_ASIDE_KEYS))}"]
    problems = []
    if not isinstance(record["pool"], str) or not _POOL_NAME.fullmatch(record["pool"]):
        problems.append(f"pool {record['pool']!r}")
    if not isinstance(record["id"], str) or not record["id"]:
        problems.append(f"id {record['id']!r}")
    if not isinstance(record["set_aside"], bool):
        problems.append(f"set_aside {record['set_aside']!r} is not True or False")
    if type(record["strikes"]) is not int or record["strikes"] < 0:
        problems.append(f"strikes {record['strikes']!r} is not a count")
    if record["batch_id"] is not None and not (isinstance(record["batch_id"], str) and _BATCH_ID.fullmatch(record["batch_id"])):
        problems.append(f"batch_id {record['batch_id']!r}")
    return problems


def append_set_aside(records: Sequence[dict]) -> None:
    """Add records to data/set_aside.jsonl, which only ever grows: the latest record for a pool and id
    is the one that counts.

    A record is {"pool", "id", "set_aside", "strikes", "batch_id", "n", "at"}: set_aside True sets the
    item or cell aside by hand (`skip`, which names the batch and the number n in its paste), False puts
    it back (`unskip`). strikes is how many strikes it had when the record was written, so strikes from
    before an unskip no longer count. Every record is checked before anything is written; one bad
    record (ValueError) means none is.
    """
    records = list(records)
    for record in records:
        problems = _set_aside_problems(record)
        if problems:
            raise ValueError(f"set-aside record {record!r}: {'; '.join(problems)}")
    if not records:
        return
    path = _set_aside_path()
    old = _old_bytes(path)
    new = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    _write_bytes(path, old + new.encode("utf-8"))


def read_set_aside() -> list[dict]:
    """Every record in data/set_aside.jsonl, in the order written; [] before the first."""
    path = _set_aside_path()
    return [json.loads(line) for line in path.read_bytes().decode("utf-8").split("\n") if line] if path.exists() else []


# Rounds

_ROUND_EVENTS = ("export", "import")


def _rounds_path() -> Path:
    return data_dir() / "rounds.jsonl"


def append_round_event(event: dict) -> None:
    """Add a line to data/rounds.jsonl, which only ever grows: an "export" line for each round's folder
    and an "import" line for each file of replies. The order of the lines is the order of the events,
    which rounds.py reads to tell a batch still out with the user from one to export again."""
    if event.get("event") not in _ROUND_EVENTS:
        raise ValueError(f"round event {event!r}: its event must be one of {', '.join(_ROUND_EVENTS)}")
    path = _rounds_path()
    old = _old_bytes(path)
    _write_bytes(path, old + (json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))


def read_round_events() -> list[dict]:
    """Every line of data/rounds.jsonl, in the order written; [] before the first export."""
    path = _rounds_path()
    return [json.loads(line) for line in path.read_bytes().decode("utf-8").split("\n") if line] if path.exists() else []


def keep_import(name: str, data: bytes) -> Path:
    """Write data, an imported file's bytes, to data/imports/<UTC timestamp>-<name> and return the path.
    A name taken already, by a second import of the same name in the same second, gets -2, -3, ... after
    the timestamp: nothing there is overwritten."""
    folder = data_dir() / "imports"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path, k = folder / f"{stamp}-{name}", 2
    while path.exists():
        path, k = folder / f"{stamp}-{k}-{name}", k + 1
    _write_bytes(path, data)
    return path


# Repeats

def _id_order(item_id: str) -> tuple[str, str]:
    return hashlib.sha256(item_id.encode("utf-8")).hexdigest(), item_id


def repeat_set(items: Sequence[Item], share: float = 0.05) -> set[str]:
    """The ids that get a second label: the first ceil(share * n) of the pool's n ids by sha256.

    The order depends on the ids alone, so the set does not change with the order of the pool.
    """
    if not 0 <= share <= 1:
        raise ValueError(f"share {share} is not between 0 and 1")
    ids = sorted({item.item_id for item in items}, key=_id_order)
    # Fraction(str(share)) is exact: in floats 0.07 * 100 is 7.000000000000001, whose ceil is 8.
    return set(ids[:math.ceil(Fraction(str(share)) * len(ids))])


def due_repeats(pool_items: Sequence[Item], labels: Sequence[LabelRecord], current_seq: int,
                gap: int = 3) -> list[str]:
    """Ids in the pool's repeat set that are due their second label, in pool order.

    An id is due when it has exactly one label, that label is not a repeat, and its batch's sequence
    number is at most current_seq - gap, so a repeat comes at least gap batches after the first label.
    """
    chosen = repeat_set(pool_items)
    found: dict[str, list[LabelRecord]] = {}
    for label in labels:
        if label.item_id in chosen:
            found.setdefault(label.item_id, []).append(label)
    due = []
    for item in pool_items:
        own = found.get(item.item_id, [])
        if len(own) == 1 and not own[0].is_repeat and _seq(own[0].batch_id) <= current_seq - gap:
            due.append(item.item_id)
    return due
