"""Run a round's batches through DeepSeek's API (user, 2026-12-01: deepseek-flash, the cheapest model).

`run` sends each batch's paste, unchanged, as the one user message of its own request, with thinking off (the
counterpart of ChatGPT's Instant). Each reply is checked with the import's own parsers; a reply the import would
not store whole is sent once more in a fresh request (TRIES), and every reply goes in the file, the one the
import would store the most of last, since the import tries the last first. A batch with no reply text after its
tries gets a REFUSED line. Each reply is kept in <folder>/api/<id>.<try>.txt as it arrives, with its tokens and
cost in <folder>/api/log.jsonl, so a run that stops goes on where it left off without paying twice. When every
batch is finished, the run writes <folder>/round-<k>-replies-api.md in the import's format.

`send_all` is the engine under it, for any list of jobs, any of the PRICES models, thinking on or off; the
labeller pilot (relabel.py) uses it too.

Money: each request is reserved at its worst case (every byte of the paste a token, plus 64, and max_tokens out)
before it is sent, and a run never lets its spending plus its reservations pass the budget. Before each POST the
request's intent, with its reserve, goes to intents.jsonl; its log entry or its HTTP status settles it. A request
that got no response may still have been served and billed, so it stays unsettled and its reserve stays counted:
for the rest of the run here, and in the ledger of v3's job folders (chatcls/v3/jobs.py). A fatal API error (a bad
key, no balance) stops the run, keeping what came back.

Only the round's pastes leave the machine: WildChat chats, which are public, and the synthetic chats.
"""

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path
from threading import Event, Lock
from typing import Callable

from chatcls import store
from chatcls.cells import cell_from_dict
from chatcls.gen_replies import parse_gen_reply
from chatcls.label_batches import parse_label_reply

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"
KEYCHAIN_SERVICE = "chat-classifier-deepseek"
TRIES = 2
MAX_TOKENS = {"label": 4096, "gen": 16384}     # a label reply is ~15 tokens a row; a generator reply ~600 a cell
THINKING_MAX_TOKENS = 32768                    # reasoning and answer together, with thinking on
# USD per million tokens at peak, from api-docs.deepseek.com/quick_start/pricing (read 2026-12-01). Off-peak is
# half; peak is 01:00-04:00 and 06:00-10:00 UTC, Monday to Friday (Chinese holidays, off-peak in full, are
# priced as peak here, which only overstates the cost).
PRICES = {"deepseek-flash": {"hit": 0.006, "miss": 0.30, "out": 1.20},
          "deepseek-v4-pro": {"hit": 0.044, "miss": 1.32, "out": 3.96}}
PEAK_HOURS = ((1, 4), (6, 10))
ATTEMPTS = 6                                   # sends of one try through transient errors (429, 5xx, timeouts)

Check = Callable[[str], tuple[bool, str, int]]   # a reply's text -> (stored whole, why not, how much is usable; -1 none)


class ApiError(Exception):
    """An error from the API. fatal: retrying cannot help (a bad request or key, no balance)."""

    def __init__(self, status: int | None, message: str, fatal: bool):
        super().__init__(f"DeepSeek API error {status if status is not None else '(no response)'}: {message}")
        self.status, self.fatal = status, fatal


def api_key() -> str:
    """$DEEPSEEK_API_KEY, else the macOS Keychain item chat-classifier-deepseek. Never written to a file or a log."""
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if key:
        return key
    found = subprocess.run(["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"], capture_output=True, text=True)
    if found.returncode == 0 and found.stdout.strip():
        return found.stdout.strip()
    raise ValueError("no DeepSeek API key: set DEEPSEEK_API_KEY, or store it with "
                     f"security add-generic-password -a chat-classifier -s {KEYCHAIN_SERVICE} -w KEY")


def key_source() -> str:
    """Where api_key() takes the key from, for a run to say before it sends: never the key itself."""
    return "from $DEEPSEEK_API_KEY" if os.environ.get("DEEPSEEK_API_KEY", "").strip() else "from the Keychain"


def payload(paste: str, kind: str, model: str = MODEL, thinking: bool = False) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": paste}],
            "thinking": {"type": "enabled" if thinking else "disabled"},
            "max_tokens": THINKING_MAX_TOKENS if thinking else MAX_TOKENS[kind], "stream": False}


def is_peak(when: datetime) -> bool:
    when = when.astimezone(timezone.utc)
    return when.weekday() < 5 and any(start <= when.hour < end for start, end in PEAK_HOURS)


def cost(usage: dict, when: datetime, model: str = MODEL) -> float:
    """Dollars for one response's usage, at the model's price at the time it was sent. Reasoning tokens are part
    of completion_tokens."""
    price = PRICES[model]
    hit = usage.get("prompt_cache_hit_tokens", 0)
    miss = usage.get("prompt_cache_miss_tokens", usage.get("prompt_tokens", 0) - hit)
    per_million = hit * price["hit"] + miss * price["miss"] + usage.get("completion_tokens", 0) * price["out"]
    return per_million / 1e6 * (1.0 if is_peak(when) else 0.5)


def post(body: dict, key: str, timeout: float = 900) -> dict:
    request = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), method="POST",
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise ApiError(error.code, detail, fatal=error.code in (400, 401, 402, 403, 422)) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError, json.JSONDecodeError) as error:
        raise ApiError(None, str(error), fatal=False) from None


def round_folder(k: int | None = None) -> Path:
    """The folder of exported round k, the latest by default."""
    exports = [event for event in store.read_round_events() if event["event"] == "export"]
    event = (exports[-1] if exports else None) if k is None else next((e for e in exports if e["round"] == k), None)
    if event is None:
        raise ValueError("no round has been exported yet" if k is None else f"round {k} was never exported")
    return Path(event["folder"])


def read_log(path: Path) -> dict[str, list[dict]]:
    tries: dict[str, list[dict]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            tries.setdefault(entry["id"], []).append(entry)
    return tries


def finished(entries: list[dict]) -> bool:
    return any(entry["ok"] for entry in entries) or len(entries) >= TRIES


def append_jsonl(path: Path, record: dict) -> None:
    """Add record to path as one JSON line, on disk before this returns: an intent must be there before its request
    goes out. A file whose last line has no newline (a run stopped mid-write) is refused, since the line would join
    it."""
    with open(path, "ab+") as f:
        if f.seek(0, os.SEEK_END) > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                raise ValueError(f"{path} does not end with a newline (a run stopped while writing it?); fix its last "
                                 "line by hand before running again")
        f.write((json.dumps(record) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())


def read_intents(path: Path) -> dict[str, dict]:
    """Each request's intent in intents.jsonl, by request id, in the order written: the fields of its first line
    ("kind", "ids", "reserve", "at", and "try" for a single request), plus "batch_id", "settled" and "lost_at" (when a
    batch create gave up with no answer that settles it) once lines with them follow."""
    intents: dict[str, dict] = {}
    if not path.exists():
        return intents
    for n, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line:
            continue
        try:
            record = json.loads(line)
        except ValueError:
            raise ValueError(f"{path} line {n} is not JSON (a run stopped while writing it?); fix it by hand") from None
        request = record.get("request")
        if "kind" in record:
            if request in intents:
                raise ValueError(f"{path} line {n} opens request {request} a second time")
            intents[request] = dict(record)
        elif request in intents and set(record) in ({"request", "batch_id"}, {"request", "settled"}, {"request", "lost_at"}):
            intents[request].update(record)
        else:
            raise ValueError(f"{path} line {n} is not an intent, or names a request no earlier line opens: {line[:200]}")
    return intents


def send_all(jobs: list[dict], out_dir: Path, budget: float, model: str = MODEL, thinking: bool = False, post=post,
             key: str | None = None, now=lambda: datetime.now(timezone.utc), sleep=time.sleep, workers: int = 16) -> dict:
    """Send each job {"id", "paste", "kind", "check"} that is not finished, at most `workers` at a time, within
    `budget` dollars of new spending. A try's reply goes to out_dir/<id>.<try>.txt and its record to
    out_dir/log.jsonl (never the key); a job is finished when a try passes its check, or after TRIES tries.

    Each POST attempt first appends its intent to out_dir/intents.jsonl: {"request": a uuid4 hex, "kind": "request",
    "ids": [id], "try", "reserve", "at"}. The log entry of its response names the request; an HTTP error appends
    {"request", "settled": "http <status>"}. A timeout or a dropped connection appends nothing: the request may have
    been served, so its reserve stays counted, for the rest of this run as in the ledger.

    Returns {"cost", "unfinished", "tries"}: this run's spending, the jobs still to send (budget, or the API kept
    failing), and every job's tries so far. Raises ApiError, after the requests in flight end, on a fatal error.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, intents_path = out_dir / "log.jsonl", out_dir / "intents.jsonl"
    tries = read_log(log_path)
    key = key if key is not None else api_key()
    lock, stop = Lock(), Event()
    # spent: what the responses cost; reserved: the requests in flight; unanswered: the requests that got no response.
    money = {"spent": 0.0, "reserved": 0.0, "unanswered": 0.0}
    unfinished: list[str] = []
    fatal: list[ApiError] = []

    def one(job: dict) -> None:
        job_id = job["id"]
        body = payload(job["paste"], job["kind"], model, thinking)
        # Every byte a token: bytes are at least the characters, and at least the tokens of a byte-level BPE
        # tokenizer, and a WildChat paste can hold CJK text or emoji. 64 more for what wraps the message.
        tokens_in = len(job["paste"].encode("utf-8")) + 64
        while not finished(tries.get(job_id, [])):
            n = len(tries.get(job_id, [])) + 1
            response = None
            for attempt in range(ATTEMPTS):
                if stop.is_set():          # a fatal error or an interrupt elsewhere: no new attempt
                    unfinished.append(job_id)
                    return
                when = now()
                reserve = cost({"prompt_cache_miss_tokens": tokens_in, "completion_tokens": body["max_tokens"]}, when, model)
                request = uuid.uuid4().hex
                with lock:
                    if money["spent"] + money["reserved"] + money["unanswered"] + reserve > budget:
                        unfinished.append(job_id)
                        return
                    money["reserved"] += reserve
                    append_jsonl(intents_path, {"request": request, "kind": "request", "ids": [job_id], "try": n,
                                                "reserve": reserve, "at": when.isoformat(timespec="seconds")})
                try:
                    response = post(body, key)
                    break
                except ApiError as error:
                    with lock:
                        money["reserved"] -= reserve
                        if error.status is None:
                            money["unanswered"] += reserve
                        else:
                            append_jsonl(intents_path, {"request": request, "settled": f"http {error.status}"})
                    if error.fatal:
                        fatal.append(error)
                        stop.set()
                        unfinished.append(job_id)
                        return
                    if attempt < ATTEMPTS - 1:
                        sleep(min(60, 2 ** attempt * 2))
            if response is None:
                unfinished.append(job_id)
                return
            choice = (response.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            spent = cost(response.get("usage") or {}, when, model)
            ok, why, _ = job["check"](text)
            (out_dir / f"{job_id}.{n}.txt").write_text(text, encoding="utf-8")
            entry = {"id": job_id, "try": n, "ok": ok, "why": why, "finish_reason": choice.get("finish_reason"),
                     "model": response.get("model"), "usage": response.get("usage"), "cost": spent, "request": request,
                     "at": when.isoformat(timespec="seconds")}
            with lock:
                money["reserved"] -= reserve
                money["spent"] += spent
                tries.setdefault(job_id, []).append(entry)
                with log_path.open("a", encoding="utf-8") as log:
                    log.write(json.dumps(entry) + "\n")

    def guarded(job: dict) -> None:
        # An exception in a worker (an interrupt raised during its send included) sets stop in that worker, before it
        # can take the next job, so no worker starts a request after the run has failed.
        try:
            one(job)
        except BaseException:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(guarded, job) for job in jobs if not finished(tries.get(job["id"], []))]
        try:
            done, _ = wait(futures, return_when=FIRST_EXCEPTION)
            for future in done:
                if future.exception() is not None:
                    raise future.exception()
        except BaseException:
            # The same for an interrupt here (Ctrl-C lands in this thread), before the pool waits for the workers in
            # flight: they finish the request they are on and start no other. So nothing goes out after the caller
            # lets go of the line's lock.
            stop.set()
            raise
    if fatal:
        raise fatal[0]
    order = {job["id"]: k for k, job in enumerate(jobs)}
    return {"cost": money["spent"], "unfinished": sorted(set(unfinished), key=order.get), "tries": tries}


def best_last(texts: list[str], check: Check) -> list[str]:
    """The non-empty replies, the one the import would store the most of last."""
    return sorted((text for text in texts if text.strip()), key=lambda text: check(text)[2])


def _checker():
    cells: dict[str, dict] = {}
    lock = Lock()

    def check(batch_id: str, record: dict, text: str) -> tuple[bool, str, int]:
        """Whether the import would store the reply whole, why not, and how much of it the import would store (a
        label reply's valid rows, a generator reply's complete cells; -1 when it would store nothing)."""
        if not text.strip():
            return False, "empty reply", -1
        if record["kind"] == "label":
            reply = parse_label_reply(text, batch_id, len(record["item_ids"]))
            if reply.fatal:
                return False, reply.fatal, -1
            missing = len(record["item_ids"]) - len(reply.rows)
            return missing == 0, f"{missing} items without a valid row" if missing else "", len(reply.rows)
        with lock:
            if record["cells"] not in cells:
                cells[record["cells"]] = {row["cell_id"]: row for row in store.read_records(record["cells"])}
        reply = parse_gen_reply(text, batch_id, [cell_from_dict(cells[record["cells"]][c]) for c in record["cell_ids"]])
        if reply.fatal:
            return False, reply.fatal, -1
        incomplete = len(reply.incomplete_cells)
        return not incomplete, f"{incomplete} cells incomplete" if incomplete else "", len(record["cell_ids"]) - incomplete

    return check


def run(folder: Path, budget: float, post=post, key: str | None = None, now=lambda: datetime.now(timezone.utc),
        sleep=time.sleep, workers: int = 16, only: list[str] | None = None) -> dict:
    """Send the round's unfinished batches, at most `workers` at a time, within `budget` dollars of new spending.

    Returns {"file", "cost", "unfinished", "failed", "sent", "ok_first", "retried"}: file is the replies file,
    written only when every batch is finished and `only` is not given (else None); cost is this run's spending;
    unfinished lists the batches still to send (budget or errors); failed, the finished batches with no try the
    import would store whole. Raises ApiError, after the requests in flight end, on a fatal error.
    """
    folder = Path(folder)
    meta = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    ids = meta["batch_ids"]["gen"] + meta["batch_ids"]["label"]
    for batch_id in only or []:
        if batch_id not in ids:
            raise ValueError(f"{batch_id} is not a batch of this round")
    todo = [batch_id for batch_id in ids if not only or batch_id in only]
    check = _checker()
    records = {batch_id: store.load_manifest(batch_id) for batch_id in todo}
    jobs = [{"id": b, "kind": records[b]["kind"], "paste": (folder / "batches" / f"{b}.txt").read_text(encoding="utf-8"),
             "check": (lambda text, b=b: check(b, records[b], text))} for b in todo]
    api_dir = folder / "api"
    sent = send_all(jobs, api_dir, budget, post=post, key=key, now=now, sleep=sleep, workers=workers)
    tries = sent["tries"]
    failed = [b for b in todo if finished(tries.get(b, [])) and not any(entry["ok"] for entry in tries[b])]
    file = None
    if not only and not sent["unfinished"] and all(finished(tries.get(b, [])) for b in ids):
        file = _write_file(folder, meta["round"], ids, tries, api_dir, check)
    this_run = [e for b in todo for e in tries.get(b, [])]
    return {"file": file, "cost": sent["cost"], "unfinished": sent["unfinished"], "failed": failed,
            "sent": sum(len(tries.get(b, [])) for b in todo), "ok_first": sum(1 for e in this_run if e["try"] == 1 and e["ok"]),
            "retried": sum(1 for b in todo if len(tries.get(b, [])) > 1)}


def _write_file(folder: Path, k: int, ids: list[str], tries: dict[str, list[dict]], api_dir: Path, check) -> Path:
    """The replies file: MODEL line, then each batch's replies, the one the import would store the most of last (the
    import tries a batch's copies from the last, and stores the first it can read), or REFUSED,<id> when none had
    text. The replies are judged again here, so a parser that has learnt more since they came back counts."""
    models = Counter(entry["model"] for b in ids for entry in tries[b] if entry.get("model"))
    parts = [f"MODEL: api.deepseek.com {models.most_common(1)[0][0] if models else MODEL}\n\n"]
    for batch_id in ids:
        record = store.load_manifest(batch_id)
        texts = [(api_dir / f"{batch_id}.{entry['try']}.txt").read_text(encoding="utf-8") for entry in tries[batch_id]]
        texts = [text.rstrip("\n") for text in best_last(texts, lambda text: check(batch_id, record, text))]
        parts += [f"{text}\n\n" for text in texts] if texts else [f"REFUSED,{batch_id}\n\n"]
    path = folder / f"round-{k}-replies-api.md"
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text("".join(parts), encoding="utf-8")
    os.replace(tmp, path)
    return path


def estimate(folder: Path, when: datetime) -> float:
    """A typical cost for the round's unfinished batches: every 4 paste characters a token, and ~15 tokens a label
    row or ~600 a generator cell out."""
    meta = json.loads((Path(folder) / "round.json").read_text(encoding="utf-8"))
    tries = read_log(Path(folder) / "api" / "log.jsonl")
    total = 0.0
    for batch_id in meta["batch_ids"]["gen"] + meta["batch_ids"]["label"]:
        if finished(tries.get(batch_id, [])):
            continue
        record = store.load_manifest(batch_id)
        chars = len((Path(folder) / "batches" / f"{batch_id}.txt").read_text(encoding="utf-8"))
        out = 15 * len(record["item_ids"]) if record["kind"] == "label" else 600 * len(record["cell_ids"])
        total += cost({"prompt_cache_miss_tokens": chars // 4, "completion_tokens": out}, when)
    return total
