"""v3's job folders: one model's work on a list of pastes, paid from one budget line. Their logs are the ledger of
the budget lines (budget.py).

data/v3/jobs/<job>/ holds:
- job.json: job, line, provider, model, kind, template, template_sha256, created_at;
- pastes.json, written once: each paste {"id", "kind", "paste"}, plus item_ids (label) or cells (gen, as dicts);
- tokens.json (Anthropic): each paste's input tokens as count_tokens counts them, for its worst case;
- intents.jsonl: each request or batch with its reserve, written before it goes out, and what settled it;
- log.jsonl: one entry per try (id, try, ok, why, cost, usage, model, request, at, and stop_reason and batch_id, or
  DeepSeek's finish_reason), and <id>.<try>.txt, each reply;
- results.jsonl: what the generator and label jobs parse out of the replies (Tasks 4 and 5).

The ledger (job_spent) is every cost the log holds plus the reserve of every intent not settled. A request that got
no response, a batch whose results were not all logged, and a batch whose create got no answer may each still be
billed, so each counts at its worst case until something settles it. DeepSeek jobs run through api_run.send_all,
Anthropic jobs through anthropic_run.send_batches.
"""

import functools
import json
import os
import re
import secrets
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from chatcls import api_run, store, taxonomy
from chatcls.v3 import anthropic_run
from chatcls.v3 import budget as caps

PROVIDERS = {"deepseek": tuple(api_run.PRICES), "anthropic": tuple(anthropic_run.PRICES)}
KINDS = ("label", "gen")
_JOB_NAME = re.compile("[a-z0-9]+(-[a-z0-9]+)*")
_FIELDS = ("line", "provider", "model", "kind", "template", "template_sha256")

Check = Callable[[dict, str], tuple[bool, str, int]]   # (paste, reply) -> (stored whole, why not, how much is usable; -1 none)


class PeakHours(Exception):
    """A DeepSeek job at DeepSeek's peak hours, when its prices are twice the off-peak ones."""


def jobs_root() -> Path:
    return store.data_dir() / "v3" / "jobs"


def _folder(name: str) -> Path:
    # Checking the name also keeps it from naming a path outside data/v3/jobs/.
    if not isinstance(name, str) or not _JOB_NAME.fullmatch(name):
        raise ValueError(f"job name {name!r}: use lowercase letters and digits, joined by dashes")
    return jobs_root() / name


def create_job(name: str, *, line: int, provider: str, model: str, kind: str, template: str, pastes: list[dict]) -> Path:
    """Make the job's folder with job.json and pastes.json, and return it. The folder appears whole or not at all.

    A folder that exists already is returned as it is when it holds the same line, provider, model, kind, template
    (and its pin) and pastes; anything else is refused, since a job folder is never rewritten. Also refused (all
    ValueError): a line whose account is not the provider, a model the provider does not sell, a template with no pin
    in taxonomy.PINNED, and pastes that are not a list of unique, well-formed paste records of the job's kind.
    """
    folder = _folder(name)
    if provider not in PROVIDERS:
        raise ValueError(f"provider {provider!r}: use {' or '.join(PROVIDERS)}")
    if isinstance(line, bool) or line not in caps.LINES:
        raise ValueError(f"no budget line {line}: the lines are {', '.join(map(str, caps.LINES))}")
    account = caps.LINES[line]["account"]
    if account != provider:
        raise ValueError(f"line {line} is {account}'s ({caps.LINES[line]['job']}), so a {provider} job cannot spend from it")
    if model not in PROVIDERS[provider]:
        raise ValueError(f"model {model!r} is not one of {provider}'s priced models: {', '.join(PROVIDERS[provider])}")
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r}: use {' or '.join(KINDS)}")
    if template not in taxonomy.PINNED:
        raise ValueError(f"template {template!r} has no pin in chatcls.taxonomy.PINNED")
    _check_pastes(name, kind, pastes)
    pastes = json.loads(json.dumps(pastes))      # as pastes.json will hold them: tuples become lists
    job = {"job": name, "line": line, "provider": provider, "model": model, "kind": kind, "template": template,
           "template_sha256": taxonomy.PINNED[template]}
    if not folder.exists():
        folder.parent.mkdir(parents=True, exist_ok=True)
        tmp = folder.with_name(f".{name}.{secrets.token_hex(4)}.tmp")
        tmp.mkdir()
        try:
            _write_json(tmp / "pastes.json", pastes)
            created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            _write_json(tmp / "job.json", {**job, "created_at": created_at}, indent=2)
            os.rename(tmp, folder)                # fails if another process made the folder meanwhile
            return folder
        except OSError:
            if not (folder / "job.json").exists():
                raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    if not (folder / "job.json").exists():
        raise ValueError(f"{folder} exists but holds no job.json; remove it if it is not a job")
    existing = read_job(name)
    differs = [field for field in _FIELDS if existing.get(field) != job[field]]
    differs += ["pastes"] if existing["pastes"] != pastes else []
    if differs:
        raise ValueError(f"job {name} exists in {folder} with another {_and(differs)}; a job folder is never "
                         "rewritten, so give the new job another name")
    return folder


def _check_pastes(name: str, kind: str, pastes: list[dict]) -> None:
    if not isinstance(pastes, list) or not pastes:
        raise ValueError(f"job {name} has no pastes")
    seen: set[str] = set()
    for paste in pastes:
        if not isinstance(paste, dict):
            raise ValueError(f"job {name}: a paste is {type(paste).__name__}, not a paste record")
        anthropic_run.check_paste_id(paste.get("id"))
        paste_id = paste["id"]
        if paste_id in seen:
            raise ValueError(f"job {name}: paste id {paste_id} appears twice")
        seen.add(paste_id)
        if paste.get("kind") != kind:
            raise ValueError(f"job {name}: paste {paste_id}'s kind is {paste.get('kind')!r}, the job's is {kind}")
        if not isinstance(paste.get("paste"), str) or not paste["paste"]:
            raise ValueError(f"job {name}: paste {paste_id} has no text")
        field = "item_ids" if kind == "label" else "cells"
        if not isinstance(paste.get(field), list) or not paste[field]:
            raise ValueError(f"job {name}: {kind} paste {paste_id} needs its {field}, a non-empty list")


def _write_json(path: Path, value, indent: int | None = None) -> None:
    with store._replacing(path) as tmp:
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def _and(words: list[str]) -> str:
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def read_job(name: str, pastes: bool = True) -> dict:
    """job.json's fields, plus "pastes" from pastes.json unless pastes is False (a vote job's pastes.json can run to
    tens of megabytes, and the ledger does not need it)."""
    folder = _folder(name)
    path = folder / "job.json"
    if not path.exists():
        raise ValueError(f"no job {name} in {jobs_root()}")
    job = json.loads(path.read_text(encoding="utf-8"))
    if pastes:
        job["pastes"] = json.loads((folder / "pastes.json").read_text(encoding="utf-8"))
    return job


def job_names() -> list[str]:
    root = jobs_root()
    if not root.is_dir():
        return []
    return sorted(path.name for path in root.iterdir() if _JOB_NAME.fullmatch(path.name) and (path / "job.json").exists())


def ledger(name: str) -> dict:
    """The job's ledger: {"logged": the costs in its log, "held": the reserves of its unsettled intents, "unsettled":
    how many there are, "spent": logged plus held}. An intent is settled by a line {"request", "settled"}, or, for a
    single DeepSeek request, by a log entry that names it."""
    read_job(name, pastes=False)
    folder = _folder(name)
    entries = [entry for entries in api_run.read_log(folder / "log.jsonl").values() for entry in entries]
    answered = {entry.get("request") for entry in entries}
    held = [intent["reserve"] for request, intent in api_run.read_intents(folder / "intents.jsonl").items()
            if "settled" not in intent and not (intent["kind"] == "request" and request in answered)]
    logged = sum(entry["cost"] for entry in entries)
    return {"logged": logged, "held": sum(held), "unsettled": len(held), "spent": logged + sum(held)}


def job_spent(name: str) -> float:
    return ledger(name)["spent"]


# A vote job's pastes.json and log are read once for all its pastes, not once per paste: Task 5 asks for each paste's
# best try in turn. The keys hold the file's size, mtime and inode, so a file that changes is read again.
@functools.lru_cache(maxsize=2)
def _pastes_by_id(path: str, stamp: tuple) -> dict[str, dict]:
    return {paste["id"]: paste for paste in json.loads(Path(path).read_text(encoding="utf-8"))}


@functools.lru_cache(maxsize=2)
def _log_by_id(path: str, stamp: tuple) -> dict[str, list[dict]]:
    return api_run.read_log(Path(path))


def _stamp(path: Path) -> tuple:
    if not path.exists():
        return ()
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_ino


def best_text(name: str, paste_id: str, check: Check) -> str | None:
    """The paste's reply that check says the most of is usable (api_run.best_last's last), or None when no try has
    anything usable. Raises ValueError for a paste the job does not have."""
    folder = _folder(name)
    pastes_path, log_path = folder / "pastes.json", folder / "log.jsonl"
    if not pastes_path.exists():
        raise ValueError(f"no job {name} in {jobs_root()}")
    paste = _pastes_by_id(str(pastes_path), _stamp(pastes_path)).get(paste_id)
    if paste is None:
        raise ValueError(f"{paste_id} is not a paste of job {name}")
    entries = _log_by_id(str(log_path), _stamp(log_path)).get(paste_id, []) if log_path.exists() else []
    # A try a person logged by hand (a billed request whose result never came) has no reply file, and no text.
    texts = [path.read_text(encoding="utf-8") if path.exists() else ""
             for path in (folder / f"{paste_id}.{entry['try']}.txt" for entry in entries)]
    best = api_run.best_last(texts, lambda text: check(paste, text))
    return best[-1] if best and check(paste, best[-1])[2] >= 0 else None


def run_job(name: str, budget: float, check: Check, *, peak_ok: bool = False, workers: int = 16, client=None,
            post=api_run.post, key: str | None = None, now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
            sleep: Callable[[float], None] = time.sleep, poll_seconds: int = 60, only: list[str] | None = None) -> dict:
    """Send the job's unfinished pastes (only those named in `only`, if given), within `budget` dollars and what its
    line has left, holding the line's lock for the whole run. A DeepSeek job goes through api_run.send_all (key:
    DeepSeek's, from $DEEPSEEK_API_KEY or the Keychain unless given); an Anthropic job through
    anthropic_run.send_batches (client: made from key, or from Anthropic's key, unless given). Before it sends, the run
    prints where its key came from, never the key.

    Returns {"cost", "unfinished", "failed", "line", "line_spent", "line_left"}: this run's spending; the pastes still
    to send; the finished pastes with no try that passed check; and the line's spending and what is left after the
    run. Raises ValueError for an `only` that names no paste (an empty list never means every paste), PeakHours for a
    DeepSeek job at DeepSeek's peak unless peak_ok, LineBusy, and OverBudget when the line has $0.001 or less left,
    unless the job has batches out or creates open: then the run collects or resolves them and sends nothing new.
    """
    job = read_job(name)
    folder = _folder(name)
    ids = [paste["id"] for paste in job["pastes"]]
    if only is not None:
        if not only:
            raise ValueError(f"only names no paste of job {name}: name the pastes to send, or leave it out to send them all")
        for paste_id in only:
            if paste_id not in ids:
                raise ValueError(f"{paste_id} is not a paste of job {name}")
    if job["provider"] == "deepseek" and not peak_ok and api_run.is_peak(now()):
        raise PeakHours("it is DeepSeek's peak (01:00-04:00 and 06:00-10:00 UTC, Monday to Friday), when its prices "
                        f"are twice the off-peak ones; run job {name} off-peak, or pass --peak-ok")
    line = job["line"]
    todo = [paste for paste in job["pastes"] if only is None or paste["id"] in only]
    sends = [{"id": paste["id"], "kind": paste["kind"], "paste": paste["paste"],
              "check": (lambda text, paste=paste: check(paste, text))} for paste in todo]
    with caps.line_lock(line):
        try:
            allowed = caps.budget_for(line, budget)
        except caps.OverBudget:
            if not _batches_out(folder):
                raise
            allowed = 0.0                  # collect or resolve what is out, which may free money; send nothing new
        if job["provider"] == "deepseek":
            source = "passed in by the caller"
            if key is None:
                source, key = api_run.key_source(), api_run.api_key()
            print(f"DeepSeek key: {source}.", flush=True)
            sent = api_run.send_all(sends, folder, allowed, model=job["model"], post=post, key=key, now=now, sleep=sleep,
                                    workers=workers)
        else:
            if client is None:
                source = "passed in by the caller"
                if key is None:
                    source, key = anthropic_run.key_source(), anthropic_run.api_key()
                client = anthropic_run.make_client(key)
            else:
                source = "the client passed in by the caller"
            print(f"Anthropic key: {source}.", flush=True)
            sent = anthropic_run.send_batches(sends, folder, allowed, job["model"], client=client, now=now, sleep=sleep,
                                              poll_seconds=poll_seconds, elsewhere=lambda: _elsewhere(name))
        line_spent = caps.line_spent(line)
    tries = sent["tries"]
    failed = [paste["id"] for paste in todo
              if api_run.finished(tries.get(paste["id"], [])) and not any(entry["ok"] for entry in tries[paste["id"]])]
    return {"cost": sent["cost"], "unfinished": sent["unfinished"], "failed": failed, "line": line,
            "line_spent": line_spent, "line_left": caps.LINES[line]["cap"] - line_spent}


def _batches_out(folder: Path) -> bool:
    """Whether an earlier run left a batch out (its results not all logged) or a create open (it may have made one)."""
    intents = api_run.read_intents(folder / "intents.jsonl")
    return any(intent["kind"] == "batch" and "settled" not in intent for intent in intents.values())


def _elsewhere(name: str) -> tuple[set[str], list[dict]]:
    """What the other jobs' intents hold, read afresh: the batch ids they name, which are never taken for this job's
    open create; and their open creates (batch intents with no batch id, not settled), each with its "job" and
    "request", which stop this job's open create from taking a batch while their windows overlap."""
    claimed, open_creates = set(), []
    for other in job_names():
        if other == name:
            continue
        for request, intent in api_run.read_intents(_folder(other) / "intents.jsonl").items():
            if "batch_id" in intent:
                claimed.add(intent["batch_id"])
            elif intent["kind"] == "batch" and "settled" not in intent:
                open_creates.append({"job": other, "request": request, **intent})
    return claimed, open_creates
