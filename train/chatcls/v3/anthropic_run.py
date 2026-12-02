"""Send pastes through Anthropic's Message Batches API, at half the standard price, within a budget (v3: Claude Haiku
5.5 votes and writes the synthetic test chats, Claude Sonnet 5.5 decides split votes, Claude Opus 5.5 labels the check
sets).

send_batches is api_run.send_all's counterpart, with the same jobs, log entries, reply files and tries: each paste is
the one user message of its own request, sent with its model's pinned settings (request_params), and a try that the
check does not pass goes once more (api_run.TRIES). Money works the same way too. Each paste is reserved at its worst
case: its input tokens as count_tokens counts them (kept in tokens.json), padded by 5% and 16, and max_tokens out. A
run never lets what it has spent plus what it has reserved pass its budget. One batch is out at a time. Its intent,
with its reserve, goes to intents.jsonl before the batch is created, its batch id right after, and "settled" once
every result is logged. A batch whose results were not all logged, or whose create got no answer, stays counted at
its reserve, and the next run first collects what earlier runs left out (v3/jobs.py reads the ledger).

Only WildChat chats, public search queries and synthetic chats go in a paste. The key comes from $ANTHROPIC_API_KEY or
the Keychain and goes to the client alone: never to a file, a log or an error message.
"""

import copy
import hashlib
import json
import math
import os
import re
import subprocess
import uuid
from pathlib import Path
from typing import Callable

from chatcls import api_run, store

KEYCHAIN_SERVICE = "chat-classifier-anthropic"
KEYCHAIN_ACCOUNT = "chat-classifier"
API_URL = "https://api.anthropic.com"
# USD per million tokens at standard rates, from Anthropic's model table as of 2026-11-03. Check the pricing page
# before the first paid run, and update the prices and this date. Haiku's long card applies to a prompt of more than
# LONG_PROMPT input tokens.
PRICES_AS_OF = "2026-11-03"
PRICES = {"claude-haiku-5-5": {"in": 0.10, "out": 0.50, "long_in": 0.50, "long_out": 2.50},
          "claude-sonnet-5-5": {"in": 2.00, "out": 10.00},
          "claude-opus-5-5": {"in": 4.00, "out": 20.00}}
LONG_PROMPT = 100_000
BATCH_SHARE = 0.5                          # the Message Batches API bills half the standard price
MAX_TOKENS = {"label": 2048, "gen": 16384}
OPUS_MAX_TOKENS = 16000                    # Opus always thinks, and its thinking counts toward max_tokens
MAX_REQUESTS = 1000                        # pastes in one batch
CUSTOM_ID = re.compile("[A-Za-z0-9_-]{1,64}")    # the Message Batches API's rule for a custom_id

# Each model's settings beyond model, max_tokens and messages, as the v3 plan pins them; none sets temperature, top_p
# or top_k, which these models refuse. Haiku 5.5 turns thinking off at effort high or below. Sonnet 5.5 refuses
# "disabled": "between_tools", with no other field, is its thinking-off setting. Opus 5.5 cannot turn thinking off,
# so it gets no thinking key, the lowest effort, and room to think.
_SETTINGS = {"claude-haiku-5-5": {"thinking": {"type": "disabled"}, "output_config": {"effort": "medium"}},
             "claude-sonnet-5-5": {"thinking": {"type": "between_tools"}, "output_config": {"effort": "high"}},
             "claude-opus-5-5": {"output_config": {"effort": "low"}, "max_tokens": OPUS_MAX_TOKENS}}
_PASTE_ID = re.compile("[A-Za-z0-9_-]+")
_CUSTOM_ID_PARTS = re.compile("(?P<id>.+)-t(?P<try>[0-9]+)")
_USAGE = ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
_RETRYABLE = (408, 409, 429)               # 4xx statuses that can pass; any other 4xx is fatal


class ApiError(Exception):
    """An error from Anthropic's API. fatal: retrying cannot help (a bad request or key, no credit). The message is
    the status and the API's own message, never a header."""

    def __init__(self, status: int | None, message: str, fatal: bool):
        super().__init__(f"Anthropic API error {status if status is not None else '(no response)'}: {message}")
        self.status, self.fatal = status, fatal


def api_key() -> str:
    """$ANTHROPIC_API_KEY, else the Keychain item of account chat-classifier and service chat-classifier-anthropic."""
    key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if key:
        return key
    try:
        found = subprocess.run(["security", "find-generic-password", "-a", KEYCHAIN_ACCOUNT, "-s", KEYCHAIN_SERVICE, "-w"],
                               capture_output=True, text=True)
    except OSError:
        found = None                       # no security command: not a Mac
    if found is not None and found.returncode == 0 and found.stdout.strip():
        return found.stdout.strip()
    raise ValueError("no Anthropic API key: set ANTHROPIC_API_KEY, or store it in the Keychain with "
                     f"security add-generic-password -a {KEYCHAIN_ACCOUNT} -s {KEYCHAIN_SERVICE} -w "
                     "(with -w last, it asks for the key, which then stays out of the shell's history)")


def make_client(key: str):
    """The SDK's client for key, which retries its reads up to 5 times. Only this key is used, and only at
    api.anthropic.com. Given a key, the SDK reads no other credential ($ANTHROPIC_AUTH_TOKEN, an `ant` profile). The
    base URL is set here, so $ANTHROPIC_BASE_URL cannot send the key and the pastes elsewhere. $ANTHROPIC_CUSTOM_HEADERS
    is refused: the SDK puts its headers on every request after the key's, where they could replace it."""
    import anthropic    # here, not at the top: importing the SDK takes about a second, which every command would pay

    if not key:
        raise ValueError("the Anthropic API key is empty")
    if os.environ.get("ANTHROPIC_CUSTOM_HEADERS", "").strip():
        raise ValueError("ANTHROPIC_CUSTOM_HEADERS is set, and the SDK adds those headers to every request after the "
                         "key's, so they could carry another credential; unset it for v3's runs")
    return anthropic.Anthropic(api_key=key, max_retries=5, base_url=API_URL)


def request_params(model: str, kind: str, paste: str) -> dict:
    """One request's params: the paste as the one user message, with the model's pinned settings."""
    if model not in _SETTINGS:
        raise ValueError(f"model {model!r}: v3 sends only {', '.join(_SETTINGS)}")
    if kind not in MAX_TOKENS:
        raise ValueError(f"kind {kind!r}: use {' or '.join(MAX_TOKENS)}")
    params = {"model": model, "max_tokens": MAX_TOKENS[kind], "messages": [{"role": "user", "content": paste}]}
    params.update(copy.deepcopy(_SETTINGS[model]))
    return params


def cost(usage: dict, model: str) -> float:
    """Dollars for one result's usage at batch prices: BATCH_SHARE times input at the input price plus output at the
    output price. Cache tokens (none expected: no cache_control is sent) cost twice the standard input price, above
    any cache price in Anthropic's table. Haiku's long card applies past LONG_PROMPT input tokens, cache included."""
    price = PRICES[model]
    fresh = usage.get("input_tokens") or 0
    cached = (usage.get("cache_creation_input_tokens") or 0) + (usage.get("cache_read_input_tokens") or 0)
    out = usage.get("output_tokens") or 0
    long_card = "long_in" in price and fresh + cached > LONG_PROMPT
    per_in, per_out = (price["long_in"], price["long_out"]) if long_card else (price["in"], price["out"])
    return (BATCH_SHARE * (fresh * per_in + out * per_out) + cached * 2 * per_in) / 1e6


def worst_case(model: str, kind: str, input_tokens: int) -> float:
    """The most one request can cost: its counted input tokens padded by 5% and 16, and max_tokens out. (In floats,
    ceil(1.05 * n) is the exact ceiling for every n up to 2,000,000, past any model's context window.)"""
    out = request_params(model, kind, "")["max_tokens"]
    return cost({"input_tokens": math.ceil(1.05 * input_tokens) + 16, "output_tokens": out}, model)


def custom_id(paste_id: str, n: int) -> str:
    return f"{paste_id}-t{n}"


def check_paste_id(paste_id: str) -> None:
    """Refuse a paste id that cannot name a batch request: <id>-t<try> must fit the batch API's custom_id rule
    (letters, digits, - and _, at most 64 characters) up to the last try. The rule also keeps the reply files'
    names, <id>.<try>.txt, inside the job folder."""
    if not (isinstance(paste_id, str) and _PASTE_ID.fullmatch(paste_id)
            and CUSTOM_ID.fullmatch(custom_id(paste_id, api_run.TRIES))):
        longest = 64 - len(custom_id("", api_run.TRIES))
        raise ValueError(f"paste id {paste_id!r}: use letters, digits, - and _, at most {longest} characters, so that "
                         "<id>-t<try> is a custom_id the batch API takes")


def send_batches(jobs: list[dict], out_dir: Path, budget: float, model: str, *, client, now: Callable, sleep: Callable,
                 poll_seconds: int = 60) -> dict:
    """Send each job {"id", "paste", "kind", "check"} that is not finished, in batches, within `budget` dollars:
    first collect every batch an earlier run left out, then, one batch at a time, take in job order the pastes still
    to send whose worst cases fit what the budget has left, at most MAX_REQUESTS, and wait for the batch to end
    (retrieve every poll_seconds). Results are matched to pastes by custom_id, never by position, and each result
    uses a try.

    Returns {"cost", "unfinished", "tries"}, as send_all does; cost counts the results this run logged, those of
    collected batches included. Raises ApiError when a create fails with a status retrying cannot help, when it
    gets no answer (its batch may exist, so its reserve stays counted), and, fatal, when a result is an
    invalid_request error, after its batch's results are logged.
    """
    import anthropic

    if model not in PRICES:
        raise ValueError(f"model {model!r}: v3 sends only {', '.join(PRICES)}")
    if not (isinstance(budget, (int, float)) and math.isfinite(budget) and budget >= 0):
        raise ValueError(f"budget {budget!r}: give the most this run may spend, in dollars")
    by_id: dict[str, dict] = {}
    for job in jobs:
        check_paste_id(job["id"])
        if job["id"] in by_id:
            raise ValueError(f"paste {job['id']} is given twice")
        by_id[job["id"]] = job
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path, intents_path, tokens_path = out_dir / "log.jsonl", out_dir / "intents.jsonl", out_dir / "tokens.json"
    tries = api_run.read_log(log_path)
    counts, recounted = _read_tokens(tokens_path), []
    # spent: the results this run logged; held: the reserves of this run's batches that did not settle.
    money = {"spent": 0.0, "held": 0.0}

    def stamp() -> str:
        return now().isoformat(timespec="seconds")

    def call(method, *args, **kwargs):
        try:
            return method(*args, **kwargs)
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as error:
            raise _api_error(error) from None

    def results(batch_id: str):
        try:
            yield from client.messages.batches.results(batch_id)
        except (anthropic.APIStatusError, anthropic.APIConnectionError) as error:
            raise _api_error(error) from None

    def log(paste_id: str, n: int, request: str, batch_id: str | None, outcome: dict, ok: bool, why: str, spent: float) -> None:
        (out_dir / f"{paste_id}.{n}.txt").write_text(outcome["text"], encoding="utf-8")
        entry = {"id": paste_id, "try": n, "ok": ok, "why": why, "cost": spent, "usage": outcome["usage"],
                 "model": outcome["model"], "request": request, "at": stamp(), "stop_reason": outcome["stop_reason"],
                 "batch_id": batch_id}
        api_run.append_jsonl(log_path, entry)
        tries.setdefault(paste_id, []).append(entry)
        money["spent"] += spent

    def logged(request: str) -> set[str]:
        return {entry["id"] for entries in tries.values() for entry in entries if entry.get("request") == request}

    def wait(batch):
        while batch.processing_status != "ended":
            sleep(poll_seconds)
            batch = call(client.messages.batches.retrieve, batch.id)
        return batch

    def collect(request: str, ids: list[str], batch_id: str) -> tuple[bool, list[str]]:
        """Log the batch's results not logged yet; settle the intent once every paste of it has its result logged.
        Returns whether it settled, and the invalid_request errors."""
        done, invalid = logged(request), []
        for line in results(batch_id):
            match = _CUSTOM_ID_PARTS.fullmatch(line.custom_id or "")
            if match is None or match["id"] not in ids or match["id"] in done or match["id"] not in by_id:
                continue                   # a paste this run cannot check stays for a run that has it
            paste_id, n = match["id"], int(match["try"])
            outcome = _outcome(line.result)
            if outcome["usage"] is None:
                ok, why, spent = False, outcome["why"], 0.0
            else:
                ok, why, _ = by_id[paste_id]["check"](outcome["text"])
                spent = cost(outcome["usage"], model)
            if outcome["invalid"]:
                invalid.append(f"{paste_id}: {outcome['message']}")
            log(paste_id, n, request, batch_id, outcome, ok, why, spent)
            done.add(paste_id)
        settled = set(ids) <= done
        if settled:
            api_run.append_jsonl(intents_path, {"request": request, "settled": "results"})
        return settled, invalid

    def refuse_invalid(invalid: list[str]) -> None:
        if invalid:
            raise ApiError(400, f"the API refused {len(invalid)} of the batch's requests as invalid, which retrying "
                                f"cannot help; the first: {invalid[0]}", fatal=True)

    def count(job: dict) -> int:
        sha256 = hashlib.sha256(job["paste"].encode("utf-8")).hexdigest()
        kept = counts.get(job["id"])
        if kept and kept.get("model") == model and kept.get("sha256") == sha256:
            return kept["input_tokens"]
        params = request_params(model, job["kind"], job["paste"])
        del params["max_tokens"]           # count_tokens counts the input only, and takes no max_tokens
        tokens = call(client.messages.count_tokens, **params).input_tokens
        if not isinstance(tokens, int) or tokens < 0:
            raise ValueError(f"count_tokens gave {tokens!r} for paste {job['id']}")
        counts[job["id"]] = {"model": model, "sha256": sha256, "input_tokens": tokens}
        recounted.append(job["id"])
        return tokens

    def save_counts() -> None:
        if recounted:
            with store._replacing(tokens_path) as tmp:
                tmp.write_text(json.dumps(counts, indent=1) + "\n", encoding="utf-8")
            recounted.clear()

    def create(requests: list[dict], ids: list[str], reserve: float):
        # The SDK would send a create again after a timeout, which could make a second batch that no intent names
        # and no reserve covers. So no SDK retries here: after a status the batch was not made, and this loop tries
        # again under a new intent; after no answer, it may exist, and the run stops.
        creator = client.with_options(max_retries=0)
        for attempt in range(api_run.ATTEMPTS):
            request = uuid.uuid4().hex
            api_run.append_jsonl(intents_path, {"request": request, "kind": "batch", "ids": ids, "reserve": reserve,
                                                "at": stamp()})
            try:
                created = creator.messages.batches.create(requests=requests)
            except anthropic.APIStatusError as error:
                api_run.append_jsonl(intents_path, {"request": request, "settled": f"http {error.status_code}"})
                failure = _api_error(error)
                if failure.fatal or attempt == api_run.ATTEMPTS - 1:
                    raise failure from None
                sleep(min(60, 2 ** attempt * 2))
                continue
            except anthropic.APIConnectionError as error:
                raise ApiError(None, f"{error.message} The batch may have been created, so its reserve of "
                                     f"${reserve:.4f} stays counted on its line, and the next run gives each of its "
                                     f"{len(ids)} pastes a failed try.", fatal=False) from None
            api_run.append_jsonl(intents_path, {"request": request, "batch_id": created.id})
            return request, created

    # First, what earlier runs left out.
    invalid: list[str] = []
    for request, intent in api_run.read_intents(intents_path).items():
        if intent["kind"] != "batch" or "settled" in intent:
            continue
        if "batch_id" in intent:
            batch = wait(call(client.messages.batches.retrieve, intent["batch_id"]))
            invalid += collect(request, intent["ids"], batch.id)[1]
            continue
        # Its create got no answer: the batch may exist and be billed, so its reserve stays counted, and each of its
        # pastes takes a failed try, once.
        done = logged(request)
        for paste_id in intent["ids"]:
            if paste_id not in done:
                log(paste_id, len(tries.get(paste_id, [])) + 1, request, None, _NO_RESULT, False, "orphaned", 0.0)
    refuse_invalid(invalid)

    while True:
        chosen, reserve = [], 0.0
        for job in jobs:
            if len(chosen) == MAX_REQUESTS:
                break
            if api_run.finished(tries.get(job["id"], [])):
                continue
            used = money["spent"] + money["held"] + reserve
            if used + worst_case(model, job["kind"], 0) > budget:
                continue                   # not even an empty paste fits: no need to count this one
            worst = worst_case(model, job["kind"], count(job))
            if used + worst <= budget:
                chosen.append((job, len(tries.get(job["id"], [])) + 1))
                reserve += worst
        save_counts()
        if not chosen:
            break
        ids = [job["id"] for job, _ in chosen]
        requests = [{"custom_id": custom_id(job["id"], n), "params": request_params(model, job["kind"], job["paste"])}
                    for job, n in chosen]
        request, batch = create(requests, ids, reserve)
        settled, invalid = collect(request, ids, wait(batch).id)
        if not settled:
            money["held"] += reserve       # results missing: the ledger keeps the reserve, and so does this run
        refuse_invalid(invalid)
    unfinished = [job["id"] for job in jobs if not api_run.finished(tries.get(job["id"], []))]
    return {"cost": money["spent"], "unfinished": unfinished, "tries": tries}


_NO_RESULT = {"text": "", "usage": None, "model": None, "stop_reason": None}


def _outcome(result) -> dict:
    """A batch result, read by its type. A succeeded result's text is its text blocks joined (thinking blocks are
    skipped); errored, canceled and expired results have no text, no usage and cost nothing."""
    kind = getattr(result, "type", None)
    if kind == "succeeded":
        message = result.message
        text = "".join(block.text for block in message.content if getattr(block, "type", None) == "text")
        usage = {name: getattr(message.usage, name, None) or 0 for name in _USAGE}
        return {"text": text, "usage": usage, "model": message.model, "stop_reason": message.stop_reason,
                "why": None, "invalid": False}
    if kind == "errored":
        # The SDK's ErrorResponse holds the error one level down (error.error.type is "invalid_request_error"); the
        # batch docs' examples read error.type ("invalid_request"). Either is taken.
        outer = result.error
        inner = getattr(outer, "error", None)
        error_type = getattr(inner, "type", None) or getattr(outer, "type", None) or "unknown"
        message = getattr(inner, "message", None) or getattr(outer, "message", None) or ""
        return {**_NO_RESULT, "why": f"errored: {error_type}: {message}",
                "invalid": error_type in ("invalid_request_error", "invalid_request"), "message": message}
    return {**_NO_RESULT, "why": str(kind), "invalid": False}


def _api_error(error) -> ApiError:
    """The SDK's error as ApiError: the status and the API's message, never the request or its headers."""
    import anthropic

    if isinstance(error, anthropic.APIStatusError):
        status = error.status_code
        return ApiError(status, error.api_message or error.type or "the response gave no message",
                        fatal=400 <= status < 500 and status not in _RETRYABLE)
    return ApiError(None, error.message, fatal=False)


def _read_tokens(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        raise ValueError(f"{path} is not JSON; delete it, and the next run counts the pastes' tokens again") from None
