# test_v3_anthropic_run.py: v3's Message Batches runner. Anthropic's client is faked: FakeClient answers with the
# SDK's own types, built here, so the runner reads the attribute names the SDK gives it. conftest.py points
# CHATCLS_DATA at tmp_path. No test reaches the network or the Keychain.
import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from anthropic.types import MessageTokensCount
from anthropic.types.messages import MessageBatch, MessageBatchIndividualResponse

from chatcls import api_run, store
from chatcls.v3 import anthropic_run, budget, jobs
from chatcls.v3.labels import LABEL_TEMPLATE

HAIKU, SONNET, OPUS = "claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"
# Anthropic jobs ignore DeepSeek's peak hours, so the runs here happen at one: a Tuesday, 07:30 UTC.
PEAK = datetime(2026, 12, 1, 7, 30, tzinfo=timezone.utc)
URL = "https://api.anthropic.com/v1/messages/batches"
REAL_MAKE_CLIENT = anthropic_run.make_client
# What FakeClient can answer besides a reply's text (or a list of text blocks).
REFUSAL = {"text": "", "stop_reason": "refusal"}
EXPIRED, CANCELED = ("expired",), ("canceled",)
OVERLOADED = ("errored", "overloaded_error", "Overloaded")


class Stop(Exception):
    """Stands for the process dying in the middle of a run (a crash, a closed laptop)."""


def stop(seconds):
    raise Stop


@pytest.fixture(autouse=True)
def _no_keychain_or_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the Keychain, the network or a real API client")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(anthropic_run.subprocess, "run", refuse)
    monkeypatch.setattr(api_run.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(anthropic_run, "make_client", refuse)


def batch(batch_id, status, created_at, count):
    """A batch of `count` requests as the API describes it: the counts add up to its requests."""
    ended = status == "ended"
    return MessageBatch.model_validate({
        "id": batch_id, "type": "message_batch", "processing_status": status,
        "created_at": created_at.isoformat(), "expires_at": (created_at + timedelta(days=1)).isoformat(),
        "ended_at": (created_at + timedelta(minutes=5)).isoformat() if ended else None,
        "results_url": f"{URL}/{batch_id}/results" if ended else None,
        "request_counts": {"processing": 0 if ended else count, "succeeded": count if ended else 0, "errored": 0,
                           "canceled": 0, "expired": 0}})


def result(custom_id, answer, model, usage):
    """One line of a batch's results, as the API sends it, read into the SDK's type."""
    if answer in (EXPIRED, CANCELED):
        body = {"type": answer[0]}
    elif isinstance(answer, tuple):
        _, kind, message = answer
        body = {"type": "errored", "error": {"type": "error", "error": {"type": kind, "message": message}}}
    else:
        if isinstance(answer, dict):
            texts, stop_reason = [answer["text"]] if answer["text"] else [], answer["stop_reason"]
        else:
            texts, stop_reason = [answer] if isinstance(answer, str) else list(answer), "end_turn"
        content = [{"type": "thinking", "thinking": "thinking it over", "signature": "sig"}]    # not part of the reply
        content += [{"type": "text", "text": t} for t in texts]
        body = {"type": "succeeded", "message": {
            "id": f"msg_{custom_id}", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop_reason, "stop_sequence": None, "usage": {"input_tokens": usage[0], "output_tokens": usage[1]}}}
    return MessageBatchIndividualResponse.model_validate({"custom_id": custom_id, "result": body})


class FakeClient:
    """Anthropic's client, faked. A request is answered when its batch is created, with the next of replies[paste id],
    else 'ok <paste id>'. Results come back in reverse order, without those whose custom_id is in `missing`. A batch
    has ended at its `polls`-th retrieve, and was made at clock(), Anthropic's time. The next creates raise
    create_errors, in turn (no batch is made); a create with an exception in lose_answers makes its batch, then raises
    it, as when the answer is lost on the way back. list() gives every batch in the account, newest first, those that
    add_batch put there for another job or another user of the account included."""

    def __init__(self, replies=None, *, tokens=1000, usage=(1000, 500), polls=1, on_create=None, missing=()):
        self.replies = {paste_id: list(answers) for paste_id, answers in (replies or {}).items()}
        self.tokens, self.usage, self.polls, self.on_create, self.missing = tokens, usage, polls, on_create, set(missing)
        self.creates, self.counted, self.retrieved, self.listed, self.batches = [], [], [], [], {}
        self.create_errors, self.lose_answers, self.attempts, self.stale_list = [], [], 0, False
        self.clock = lambda: PEAK + timedelta(seconds=2)
        self.messages = self._messages({})

    def _messages(self, options):
        return SimpleNamespace(count_tokens=self.count_tokens, batches=SimpleNamespace(
            create=lambda **kwargs: self.create(options, **kwargs), retrieve=self.retrieve, results=self.results,
            list=self.list))

    def with_options(self, **options):
        return SimpleNamespace(messages=self._messages(options))

    def count_tokens(self, **params):
        self.counted.append(params)
        return MessageTokensCount(input_tokens=self.tokens)

    def create(self, options, *, requests):
        # No test needs more than a few batches: more means the runner is sending the same pastes again and again.
        assert len(self.creates) < 10, "the runner keeps creating batches"
        self.attempts += 1
        if self.on_create:
            self.on_create(requests)
        if self.create_errors:
            raise self.create_errors.pop(0)
        answers = [self._answer(request) for request in requests if request["custom_id"] not in self.missing]
        batch_id = self._add(answers, len(requests), self.clock())
        self.creates.append({"id": batch_id, "options": options, "requests": requests})
        if self.lose_answers:
            raise self.lose_answers.pop(0)
        return self._batch(batch_id)

    def add_batch(self, custom_ids, created_at, model=OPUS):
        """A batch someone else made in the account: its requests answered 'ok <paste id>' by `model`."""
        answers = [result(custom_id, f"ok {custom_id.rsplit('-t', 1)[0]}", model, self.usage) for custom_id in custom_ids]
        return self._add(answers, len(custom_ids), created_at)

    def _add(self, answers, count, created_at):
        batch_id = f"msgbatch_{len(self.batches) + 1:04d}"
        self.batches[batch_id] = {"polls": 0, "results": answers[::-1], "count": count, "created_at": created_at}
        return batch_id

    def _batch(self, batch_id):
        state = self.batches[batch_id]
        return batch(batch_id, "ended" if state["polls"] >= self.polls else "in_progress", state["created_at"], state["count"])

    def retrieve(self, batch_id):
        self.retrieved.append(batch_id)
        self.batches[batch_id]["polls"] += 1
        return self._batch(batch_id)

    def list(self, **params):
        assert len(self.listed) < 20, "the runner keeps listing the batches"
        self.listed.append(params)
        ids = sorted(self.batches, key=lambda batch_id: self.batches[batch_id]["created_at"], reverse=True)
        if self.stale_list:                # a list that lags behind retrieve: every batch still running
            return iter([batch(batch_id, "in_progress", self.batches[batch_id]["created_at"], self.batches[batch_id]["count"])
                         for batch_id in ids])
        return iter([self._batch(batch_id) for batch_id in ids])

    def results(self, batch_id):
        state = self.batches[batch_id]
        assert state["polls"] >= self.polls, "results asked for before the batch ended"
        return iter(state["results"])

    def _answer(self, request):
        custom_id = request["custom_id"]
        paste_id = custom_id.rsplit("-t", 1)[0]
        queue = self.replies.get(paste_id)
        return result(custom_id, queue.pop(0) if queue else f"ok {paste_id}", request["params"]["model"], self.usage)


def status_error(cls, status, kind, message, headers=None):
    """The SDK's error for an HTTP status, with the API's error body."""
    body = {"type": "error", "error": {"type": kind, "message": message}}
    request = httpx2.Request("POST", URL, headers=headers or {})
    return cls(f"Error code: {status} - {body}", response=httpx2.Response(status, request=request, json=body), body=body)


def check_text(paste_id, text):
    ok = text == f"ok {paste_id}"
    return ok, "" if ok else "not this paste's reply", 1 if ok else -1


def label_job(paste_id):
    return {"id": paste_id, "kind": "label", "paste": f"label batch {paste_id}", "check": lambda text: check_text(paste_id, text)}


def label_jobs(n):
    return [label_job(f"P{k:04d}") for k in range(1, n + 1)]


def send(jobs_, out_dir, budget_, client, model=HAIKU, sleep=lambda s: None):
    return anthropic_run.send_batches(jobs_, out_dir, budget_, model, client=client, now=lambda: PEAK, sleep=sleep, poll_seconds=60)


def paste_records(n):
    return [{"id": f"P{k:04d}", "kind": "label", "paste": f"label batch P{k:04d}", "item_ids": [f"wc{k}"]} for k in range(1, n + 1)]


def check(paste, text):
    return check_text(paste["id"], text)


def make_job(name="vote-haiku", line=5, model=HAIKU, n=3):
    return jobs.create_job(name, line=line, provider="anthropic", model=model, kind="label", template=LABEL_TEMPLATE,
                           pastes=paste_records(n))


def run(name, client, at=PEAK, **kwargs):
    return jobs.run_job(name, kwargs.pop("budget", 5.0), check, client=client, now=lambda: at,
                        sleep=kwargs.pop("sleep", lambda s: None), **kwargs)


def lost(kind=anthropic.APIConnectionError):
    """A create's answer lost on the way: a dropped connection, or a timeout."""
    return kind(request=httpx2.Request("POST", URL))


def spent_on(usage, model=HAIKU):
    return anthropic_run.cost({"input_tokens": usage[0], "output_tokens": usage[1]}, model)


def test_requests_carry_each_models_pinned_settings():
    message = [{"role": "user", "content": "the paste\n"}]
    assert anthropic_run.request_params(HAIKU, "label", "the paste\n") == {
        "model": HAIKU, "max_tokens": 2048, "messages": message,
        "thinking": {"type": "disabled"}, "output_config": {"effort": "medium"}}
    assert anthropic_run.request_params(SONNET, "label", "the paste\n") == {
        "model": SONNET, "max_tokens": 2048, "messages": message,
        "thinking": {"type": "between_tools"}, "output_config": {"effort": "high"}}
    assert anthropic_run.request_params(OPUS, "label", "the paste\n") == {
        "model": OPUS, "max_tokens": 16000, "messages": message, "output_config": {"effort": "low"}}
    assert anthropic_run.MAX_TOKENS == {"label": 2048, "gen": 16384} and anthropic_run.OPUS_MAX_TOKENS == 16000
    assert anthropic_run.request_params(HAIKU, "gen", "x")["max_tokens"] == 16384
    for model in (HAIKU, SONNET, OPUS):
        for kind in ("label", "gen"):
            assert not {"temperature", "top_p", "top_k"} & set(anthropic_run.request_params(model, kind, "x"))
    # Each call gets dicts of its own, so changing one cannot change the next request.
    first = anthropic_run.request_params(HAIKU, "label", "x")
    first["thinking"]["type"] = "adaptive"
    assert anthropic_run.request_params(HAIKU, "label", "x")["thinking"] == {"type": "disabled"}
    with pytest.raises(ValueError, match="claude-haiku-4-5"):
        anthropic_run.request_params("claude-haiku-4-5", "label", "x")
    with pytest.raises(ValueError, match="kind"):
        anthropic_run.request_params(HAIKU, "chat", "x")


def test_cost_is_half_the_standard_price_and_haiku_switches_cards_past_100k():
    million = {"input_tokens": 1_000_000, "output_tokens": 1_000_000}
    assert anthropic_run.BATCH_SHARE == 0.5
    assert anthropic_run.cost(million, SONNET) == pytest.approx(6.0)
    assert anthropic_run.cost(million, OPUS) == pytest.approx(12.0)
    # Haiku's standard card: a million in and a million out, in prompts of at most 100,000 tokens, cost $0.30. One
    # prompt of a million tokens is past 100,000, so it is on the long card, output included.
    assert 10 * anthropic_run.cost({"input_tokens": 100_000, "output_tokens": 100_000}, HAIKU) == pytest.approx(0.30)
    assert anthropic_run.cost(million, HAIKU) == pytest.approx((0.50 + 2.50) * 0.5)
    assert anthropic_run.cost({"input_tokens": 150_000, "output_tokens": 1_000}, HAIKU) == \
        pytest.approx((150_000 * 0.50 + 1_000 * 2.50) / 1e6 * 0.5)
    # The card changes past 100,000 input tokens, not at it.
    assert anthropic_run.cost({"input_tokens": 100_000, "output_tokens": 0}, HAIKU) == pytest.approx(100_000 * 0.10 / 1e6 * 0.5)
    assert anthropic_run.cost({"input_tokens": 100_001, "output_tokens": 0}, HAIKU) == pytest.approx(100_001 * 0.50 / 1e6 * 0.5)
    # Cache tokens (none expected) cost twice the standard input price, without the batch half, and count toward the
    # 100,000. Counts the SDK leaves out or null are zero.
    assert anthropic_run.cost({"cache_read_input_tokens": 1_000_000}, SONNET) == pytest.approx(4.0)
    assert anthropic_run.cost({"input_tokens": 60_000, "cache_creation_input_tokens": 60_000, "cache_read_input_tokens": None,
                               "output_tokens": 0}, HAIKU) == pytest.approx((60_000 * 0.50 * 0.5 + 60_000 * 2 * 0.50) / 1e6)
    # The worst case pads the counted tokens by 5% and 16 tokens, and takes max_tokens out.
    assert anthropic_run.worst_case(HAIKU, "label", 1000) == pytest.approx(spent_on((1066, 2048)))
    assert anthropic_run.worst_case(OPUS, "label", 1000) == pytest.approx(spent_on((1066, 16000), OPUS))
    assert anthropic_run.worst_case(SONNET, "gen", 999) == pytest.approx(spent_on((1065, 16384), SONNET))
    assert anthropic_run.worst_case(HAIKU, "label", 95_300) == pytest.approx((100_081 * 0.50 + 2048 * 2.50) / 1e6 * 0.5)


def test_a_run_never_lets_spent_plus_reserved_pass_the_budget(tmp_path):
    out_dir = tmp_path / "job"
    worst = anthropic_run.worst_case(HAIKU, "label", 1000)
    allowed = 2.5 * worst
    seen = []

    def on_create(requests):
        log = api_run.read_log(out_dir / "log.jsonl")
        spent = sum(entry["cost"] for entries in log.values() for entry in entries)
        intent = list(api_run.read_intents(out_dir / "intents.jsonl").values())[-1]
        seen.append((spent, intent["reserve"], [request["custom_id"] for request in requests]))

    fake = FakeClient(usage=(1000, 1000), on_create=on_create)
    out = send(label_jobs(5), out_dir, allowed, fake)
    # A reply costs a little more than half a worst case: the first batch takes two pastes, the second one more, and
    # what is then left fits none.
    assert [ids for _, _, ids in seen] == [["P0001-t1", "P0002-t1"], ["P0003-t1"]]
    for spent, reserve, ids in seen:
        assert reserve == pytest.approx(len(ids) * worst) and spent + reserve <= allowed
    assert out["unfinished"] == ["P0004", "P0005"]
    assert out["cost"] == pytest.approx(3 * spent_on((1000, 1000))) and out["cost"] <= allowed
    assert set(out["tries"]) == {"P0001", "P0002", "P0003"}


def test_results_are_matched_by_custom_id_not_order(tmp_path):
    fake = FakeClient({"P0002": [["ok ", "P0002"]]})          # P0002's reply comes in two text blocks
    out = send(label_jobs(4), tmp_path, 1.0, fake)
    (created,) = fake.creates
    assert [line.custom_id for line in fake.batches[created["id"]]["results"]] == ["P0004-t1", "P0003-t1", "P0002-t1", "P0001-t1"]
    log = api_run.read_log(tmp_path / "log.jsonl")
    (intent,) = api_run.read_intents(tmp_path / "intents.jsonl").values()
    for k in range(1, 5):
        paste_id = f"P{k:04d}"
        assert (tmp_path / f"{paste_id}.1.txt").read_text(encoding="utf-8") == f"ok {paste_id}"
        (entry,) = log[paste_id]
        assert set(entry) == {"id", "try", "ok", "why", "cost", "usage", "model", "request", "at", "stop_reason", "batch_id"}
        assert (entry["ok"], entry["try"], entry["why"], entry["model"], entry["stop_reason"]) == (True, 1, "", HAIKU, "end_turn")
        assert (entry["request"], entry["batch_id"]) == (intent["request"], created["id"])
        assert entry["usage"] == {"input_tokens": 1000, "output_tokens": 500, "cache_creation_input_tokens": 0,
                                  "cache_read_input_tokens": 0}
        assert entry["cost"] == pytest.approx(spent_on((1000, 500)))
    assert out["unfinished"] == [] and intent["settled"] == "results"


def test_a_reply_that_is_not_whole_goes_again_once_and_refusals_and_expiries_use_a_try(tmp_path):
    fake = FakeClient({"P0001": ["half a reply"], "P0002": [REFUSAL, REFUSAL], "P0003": [EXPIRED],
                       "P0004": [OVERLOADED, OVERLOADED], "P0005": [CANCELED]})
    out = send(label_jobs(5), tmp_path, 1.0, fake)
    assert [[r["custom_id"] for r in c["requests"]] for c in fake.creates] == \
        [[f"P000{k}-t1" for k in range(1, 6)], [f"P000{k}-t2" for k in range(1, 6)]]
    tries = out["tries"]
    assert {paste_id: [e["ok"] for e in tries[paste_id]] for paste_id in tries} == {
        "P0001": [False, True], "P0002": [False, False], "P0003": [False, True], "P0004": [False, False], "P0005": [False, True]}
    assert out["unfinished"] == []                                 # two tries each: every paste is finished
    assert [e["stop_reason"] for e in tries["P0002"]] == ["refusal", "refusal"]
    assert tries["P0002"][0]["cost"] == pytest.approx(spent_on((1000, 500)))     # a refusal's tokens are billed
    for paste_id, why in (("P0003", "expired"), ("P0004", "errored: overloaded_error: Overloaded"), ("P0005", "canceled")):
        first = tries[paste_id][0]
        assert (first["why"], first["cost"], first["usage"], first["model"]) == (why, 0, None, None)
        assert (tmp_path / f"{paste_id}.1.txt").read_text(encoding="utf-8") == ""
    assert tries["P0001"][0]["why"] == "not this paste's reply"


def test_an_invalid_request_stops_the_run_after_logging_the_batch(tmp_path):
    fake = FakeClient({"P0002": [("errored", "invalid_request_error", "prompt is too long")]})
    with pytest.raises(anthropic_run.ApiError, match="prompt is too long") as raised:
        send(label_jobs(3), tmp_path, 1.0, fake)
    assert raised.value.fatal and raised.value.status == 400 and "P0002" in str(raised.value)
    assert len(fake.creates) == 1
    log = api_run.read_log(tmp_path / "log.jsonl")
    assert [e["ok"] for paste_id in ("P0001", "P0002", "P0003") for e in log[paste_id]] == [True, False, True]
    assert log["P0002"][0]["why"] == "errored: invalid_request_error: prompt is too long"
    (intent,) = api_run.read_intents(tmp_path / "intents.jsonl").values()
    assert intent["settled"] == "results"


def test_an_unsettled_batch_counts_at_its_reserve_until_resumed():
    folder = make_job(n=3)
    fake = FakeClient()
    with pytest.raises(Stop):                                      # the run dies while it waits on its batch
        run("vote-haiku", fake, sleep=stop)
    assert len(fake.creates) == 1 and not (store.data_dir() / "v3" / "locks" / "line-5.lock").exists()
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    assert intent["batch_id"] == fake.creates[0]["id"] and "settled" not in intent and intent["ids"] == ["P0001", "P0002", "P0003"]
    reserve = 3 * anthropic_run.worst_case(HAIKU, "label", 1000)
    assert intent["reserve"] == pytest.approx(reserve)
    assert jobs.job_spent("vote-haiku") == pytest.approx(reserve) and budget.line_spent(5) == pytest.approx(reserve)
    assert not (folder / "log.jsonl").exists()
    # The next run collects that batch instead of sending its pastes again.
    out = run("vote-haiku", fake)
    assert len(fake.creates) == 1 and fake.retrieved == [intent["batch_id"]]
    log = api_run.read_log(folder / "log.jsonl")
    assert {paste_id: [(e["try"], e["ok"], e["request"]) for e in entries] for paste_id, entries in log.items()} == \
        {paste_id: [(1, True, intent["request"])] for paste_id in ("P0001", "P0002", "P0003")}
    assert api_run.read_intents(folder / "intents.jsonl")[intent["request"]]["settled"] == "results"
    assert out["unfinished"] == [] and out["failed"] == [] and out["cost"] == pytest.approx(3 * spent_on((1000, 500)))
    assert jobs.job_spent("vote-haiku") == pytest.approx(3 * spent_on((1000, 500)))
    assert out["line_spent"] == pytest.approx(3 * spent_on((1000, 500))) and out["line"] == 5
    # And a run after that has nothing to collect or send, and logs nothing twice.
    before = (folder / "log.jsonl").read_bytes()
    run("vote-haiku", fake)
    assert len(fake.creates) == 1 and len(fake.retrieved) == 1 and (folder / "log.jsonl").read_bytes() == before


def test_a_batch_whose_results_are_not_all_logged_stays_unsettled(tmp_path):
    folder = make_job(n=3)
    fake = FakeClient()
    with pytest.raises(Stop):
        run("vote-haiku", fake, sleep=stop)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    # A run that can check only P0001 logs that result and leaves the others for a run that has their pastes: the
    # batch stays unsettled, counted at its whole reserve besides the cost logged.
    out = run("vote-haiku", fake, only=["P0001"])
    assert len(fake.creates) == 1 and out["unfinished"] == [] and list(api_run.read_log(folder / "log.jsonl")) == ["P0001"]
    assert "settled" not in api_run.read_intents(folder / "intents.jsonl")[intent["request"]]
    assert jobs.job_spent("vote-haiku") == pytest.approx(intent["reserve"] + spent_on((1000, 500)))
    run("vote-haiku", fake)
    assert sorted(api_run.read_log(folder / "log.jsonl")) == ["P0001", "P0002", "P0003"] and len(fake.creates) == 1
    assert api_run.read_intents(folder / "intents.jsonl")[intent["request"]]["settled"] == "results"
    assert jobs.job_spent("vote-haiku") == pytest.approx(3 * spent_on((1000, 500)))


def test_a_batch_that_ends_without_every_result_stops_the_run(tmp_path):
    fake = FakeClient(missing={"P0002-t1"})
    for _ in range(2):                      # the run that made it, then a run that collects it again
        with pytest.raises(anthropic_run.IncompleteBatch) as raised:
            send(label_jobs(3), tmp_path, 1.0, fake)
        message = str(raised.value)
        batch_id = fake.creates[0]["id"]
        assert batch_id in message and "P0002-t1" in message and "P0001" not in message
        # P0002 is not sent again: its batch stays open, counted at its whole reserve, until a person looks.
        assert len(fake.creates) == 1
        (intent,) = api_run.read_intents(tmp_path / "intents.jsonl").values()
        assert "settled" not in intent
        assert sorted(api_run.read_log(tmp_path / "log.jsonl")) == ["P0001", "P0003"]
    # The message gives both ways out: settle by hand only when the Console shows those requests were not billed,
    # and otherwise log what they cost, in a line of this exact shape.
    settle = json.dumps({"request": intent["request"], "settled": "by hand"})
    entry = json.dumps({"id": "P0002", "try": 1, "ok": False, "why": "billed, no result", "cost": 0.0, "usage": None,
                        "model": None, "request": intent["request"], "at": PEAK.isoformat(timespec="seconds"),
                        "stop_reason": None, "batch_id": batch_id}).replace('"cost": 0.0', '"cost": DOLLARS')
    assert "not billed" in message and settle in message and entry in message
    assert str(tmp_path / "intents.jsonl") in message and str(tmp_path / "log.jsonl") in message
    # Following the second way: the next run finds every paste of the batch logged, settles it, and counts the cost.
    with (tmp_path / "log.jsonl").open("a", encoding="utf-8") as log:
        log.write(entry.replace("DOLLARS", "0.01") + "\n")
    out = send(label_jobs(3), tmp_path, 1.0, fake)
    assert api_run.read_intents(tmp_path / "intents.jsonl")[intent["request"]]["settled"] == "results"
    assert out["tries"]["P0002"][0]["cost"] == 0.01 and len(fake.creates) == 2      # P0002 goes again, as its try 2


@pytest.mark.parametrize("failure", [
    *(status_error(anthropic.InternalServerError, status, "api_error", "Internal server error") for status in (500, 502, 503, 504)),
    status_error(anthropic.ClientClosedRequestError, 499, "api_error", "Client closed request"),
    lost(), lost(anthropic.APITimeoutError)], ids=["500", "502", "503", "504", "499", "connection", "timeout"])
def test_a_create_answered_by_a_server_error_or_not_at_all_stays_open_and_stops_the_run(tmp_path, failure):
    # A server or a gateway can fail after the batch was made, a 499 says a proxy saw this client leave, and a lost
    # answer says nothing: the batch may exist and be billed. So the intent stays open at its reserve, it records when
    # the create gave up, and the run stops rather than make another.
    fake = FakeClient()
    fake.create_errors.append(failure)
    with pytest.raises(anthropic_run.ApiError, match="may have been created") as raised:
        send(label_jobs(2), tmp_path, 1.0, fake)
    assert raised.value.status == getattr(failure, "status_code", None) and not raised.value.fatal
    assert fake.attempts == 1 and fake.creates == []
    (intent,) = api_run.read_intents(tmp_path / "intents.jsonl").values()
    assert "batch_id" not in intent and "settled" not in intent and intent["lost_at"] == PEAK.isoformat()
    assert intent["reserve"] == pytest.approx(2 * anthropic_run.worst_case(HAIKU, "label", 1000))
    assert not (tmp_path / "log.jsonl").exists()


def test_an_open_create_is_attached_to_the_one_batch_it_made_and_collected():
    folder = make_job(n=3)
    fake = FakeClient()
    fake.lose_answers.append(lost())                         # the batch is made, and its answer lost
    fake.clock = lambda: PEAK - timedelta(seconds=30)        # Anthropic's clock is 30 seconds behind this machine's
    with pytest.raises(anthropic_run.ApiError, match="may have been created"):
        run("vote-haiku", fake)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    assert "batch_id" not in intent and jobs.job_spent("vote-haiku") == pytest.approx(intent["reserve"])
    other_size = fake.add_batch([f"Z{k:04d}-t1" for k in range(1, 6)], PEAK + timedelta(minutes=1))
    # Another job's open creates stop nothing here: one is of another size, the other's window closed hours before.
    pilot = make_job("pilot-haiku", line=3, n=5)
    with (pilot / "intents.jsonl").open("a", encoding="utf-8") as intents:
        for request, ids, at in (("a" * 32, 5, PEAK + timedelta(minutes=1)), ("b" * 32, 3, PEAK - timedelta(hours=3))):
            intents.write(json.dumps({"request": request, "kind": "batch", "ids": [f"P{k:04d}" for k in range(1, ids + 1)],
                                      "reserve": 0.01, "at": at.isoformat()}) + "\n")
            intents.write(json.dumps({"request": request, "lost_at": at.isoformat()}) + "\n")
    # Three minutes on, the batch is listed, but another could still show up within the window, so "exactly one" is not
    # known yet: the run stops and says when.
    with pytest.raises(anthropic_run.OpenCreate, match="Run again after 2026-12-01T07:40"):
        run("vote-haiku", fake, at=PEAK + timedelta(minutes=3))
    assert "batch_id" not in api_run.read_intents(folder / "intents.jsonl")[intent["request"]]
    # Once the window has closed, the run finds that batch among the account's (made within 10 minutes of the create
    # giving up, with 3 requests, its replies Haiku's; the 5-request batch is not a candidate), attaches it, and
    # collects it, making none.
    out = run("vote-haiku", fake, at=PEAK + timedelta(minutes=11))
    made = fake.creates[0]
    assert len(fake.creates) == 1 and made["id"] != other_size
    assert fake.listed and fake.attempts == 1
    intent = api_run.read_intents(folder / "intents.jsonl")[intent["request"]]
    assert intent["batch_id"] == made["id"] and intent["settled"] == "results"
    log = api_run.read_log(folder / "log.jsonl")
    assert {paste_id: [(e["try"], e["ok"], e["batch_id"]) for e in entries] for paste_id, entries in log.items()} == \
        {paste_id: [(1, True, made["id"])] for paste_id in ("P0001", "P0002", "P0003")}
    assert out["unfinished"] == [] and jobs.job_spent("vote-haiku") == pytest.approx(3 * spent_on((1000, 500)))


def test_an_open_create_whose_batch_never_shows_up_is_settled_after_10_minutes():
    folder = make_job(n=2)
    fake = FakeClient()
    fake.create_errors.append(lost(anthropic.APITimeoutError))     # no batch was made
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    # Five minutes on, its batch could still show up: the run stops and says when to run again.
    with pytest.raises(anthropic_run.OpenCreate, match="Run again after 2026-12-01T07:40"):
        run("vote-haiku", fake, at=PEAK + timedelta(minutes=5))
    assert fake.attempts == 1 and "settled" not in api_run.read_intents(folder / "intents.jsonl")[intent["request"]]
    # Eleven minutes on, none has: the intent is settled as not created, which frees its reserve, and its pastes go out
    # as their first try.
    out = run("vote-haiku", fake, at=PEAK + timedelta(minutes=11))
    assert api_run.read_intents(folder / "intents.jsonl")[intent["request"]]["settled"] == "not created"
    (made,) = fake.creates
    assert [r["custom_id"] for r in made["requests"]] == ["P0001-t1", "P0002-t1"] and out["unfinished"] == []
    assert jobs.job_spent("vote-haiku") == pytest.approx(2 * spent_on((1000, 500)))


def test_an_open_create_that_two_batches_could_match_stops_for_a_person():
    folder = make_job(n=2)
    fake = FakeClient()
    fake.lose_answers.append(lost())
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    # Someone else in the account made a batch of the same size within the same 10 minutes.
    other = fake.add_batch(["X0001-t1", "X0002-t1"], PEAK + timedelta(minutes=4))
    with pytest.raises(anthropic_run.OpenCreate) as raised:
        run("vote-haiku", fake, at=PEAK + timedelta(minutes=20))
    message = str(raised.value)
    assert intent["request"] in message and fake.creates[0]["id"] in message and other in message
    assert json.dumps({"request": intent["request"], "settled": "not created"}) in message
    assert "batch_id" not in api_run.read_intents(folder / "intents.jsonl")[intent["request"]]
    assert not (folder / "log.jsonl").exists() and fake.attempts == 1


def test_two_jobs_whose_creates_lost_their_answers_never_take_each_others_batch():
    # The review's probe: check1-opus makes a batch of P0001-t1 and P0002-t1 and loses the answer; vote-haiku's
    # create, a moment later, makes nothing. Their custom ids are the same; no intent names Opus's batch.
    fake = FakeClient()
    opus = make_job("check1-opus", line=7, model=OPUS, n=2)
    fake.lose_answers.append(lost())
    with pytest.raises(anthropic_run.ApiError):
        run("check1-opus", fake)
    (opus_intent,) = api_run.read_intents(opus / "intents.jsonl").values()
    opus_batch = fake.creates[0]["id"]
    haiku = make_job("vote-haiku", line=5, model=HAIKU, n=2)
    fake.create_errors.append(lost(anthropic.APITimeoutError))
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    (haiku_intent,) = api_run.read_intents(haiku / "intents.jsonl").values()
    # Neither takes a batch while their windows overlap with the same size: each stops and names both intents.
    for name, at in (("vote-haiku", 3), ("vote-haiku", 11), ("check1-opus", 11)):
        with pytest.raises(anthropic_run.OpenCreate) as raised:
            run(name, fake, at=PEAK + timedelta(minutes=at))
        if at == 11:
            assert opus_intent["request"] in str(raised.value) and haiku_intent["request"] in str(raised.value)
    assert "batch_id" not in api_run.read_intents(haiku / "intents.jsonl")[haiku_intent["request"]]
    assert "settled" not in api_run.read_intents(opus / "intents.jsonl")[opus_intent["request"]]
    assert not (haiku / "log.jsonl").exists() and not (opus / "log.jsonl").exists()
    # A person checks the Console (Haiku's create made nothing) and settles it, as the message says. Opus's run then
    # takes its own batch, and Haiku's run sends its pastes afresh.
    with (haiku / "intents.jsonl").open("a", encoding="utf-8") as intents:
        intents.write(json.dumps({"request": haiku_intent["request"], "settled": "not created"}) + "\n")
    run("check1-opus", fake, at=PEAK + timedelta(minutes=12))
    assert api_run.read_intents(opus / "intents.jsonl")[opus_intent["request"]]["batch_id"] == opus_batch
    run("vote-haiku", fake, at=PEAK + timedelta(minutes=12))
    assert {e["model"] for es in api_run.read_log(haiku / "log.jsonl").values() for e in es} == {HAIKU}
    assert opus_batch not in {e["batch_id"] for es in api_run.read_log(haiku / "log.jsonl").values() for e in es}


def test_a_batch_whose_replies_another_model_wrote_is_never_attached():
    folder = make_job(n=2)
    fake = FakeClient()
    fake.create_errors.append(lost(anthropic.APITimeoutError))     # vote-haiku's create made nothing
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    # A batch nobody's intent names, made in the window, with vote-haiku's very custom ids, but written by Opus.
    stranger = fake.add_batch(["P0001-t1", "P0002-t1"], PEAK + timedelta(minutes=1))
    with pytest.raises(anthropic_run.OpenCreate, match=stranger):
        run("vote-haiku", fake, at=PEAK + timedelta(minutes=11))
    assert not (folder / "log.jsonl").exists()


def test_a_dated_name_of_the_jobs_model_is_the_jobs_model():
    assert anthropic_run.same_model("claude-haiku-5-5", HAIKU) and anthropic_run.same_model("claude-haiku-5-5-20261001", HAIKU)
    for other in ("claude-opus-5-5", "claude-haiku-5-5-preview", "claude-haiku-5", "claude-haiku-5-5-2026", None, ""):
        assert not anthropic_run.same_model(other, HAIKU)


def test_a_create_that_gives_up_after_10_minutes_still_gets_a_full_window():
    folder = make_job(n=2)
    clock = {"now": PEAK}
    fake = FakeClient()
    fake.clock = lambda: PEAK + timedelta(minutes=11)               # the batch is made as the long upload ends
    fake.on_create = lambda requests: clock.update(now=PEAK + timedelta(minutes=12))
    fake.lose_answers.append(lost(anthropic.APITimeoutError))       # and the read times out a minute later
    with pytest.raises(anthropic_run.ApiError):
        jobs.run_job("vote-haiku", 5.0, check, client=fake, now=lambda: clock["now"], sleep=lambda s: None)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    assert intent["at"] == PEAK.isoformat() and intent["lost_at"] == (PEAK + timedelta(minutes=12)).isoformat()
    # The 10 minutes count from when the create gave up: 13 minutes after the intent the window is still open (the
    # batch, made at 11 minutes, is neither settled away nor taken for a late one).
    with pytest.raises(anthropic_run.OpenCreate, match="Run again after 2026-12-01T07:52"):
        run("vote-haiku", fake, at=PEAK + timedelta(minutes=13))
    assert "settled" not in api_run.read_intents(folder / "intents.jsonl")[intent["request"]]
    run("vote-haiku", fake, at=PEAK + timedelta(minutes=23))
    intent = api_run.read_intents(folder / "intents.jsonl")[intent["request"]]
    assert intent["batch_id"] == fake.creates[0]["id"] and intent["settled"] == "results"


def test_claims_and_open_creates_are_read_again_after_waiting_on_a_batch():
    folder = make_job(n=2)
    fake = FakeClient(polls=2)                 # the batch is still running when the next run lists it
    fake.lose_answers.append(lost())
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    # While this run waits on the batch, a run of another job on another line loses a create of the same size in the
    # same minutes. After the wait, this run reads the other jobs' intents again, and stops for a person.
    pilot = make_job("pilot-haiku", line=3, model=HAIKU, n=2)

    def meanwhile(seconds):
        if not (pilot / "intents.jsonl").exists():
            with (pilot / "intents.jsonl").open("a", encoding="utf-8") as intents:
                intents.write(json.dumps({"request": "f" * 32, "kind": "batch", "ids": ["P0001", "P0002"], "reserve": 0.01,
                                          "at": (PEAK + timedelta(minutes=1)).isoformat()}) + "\n")

    with pytest.raises(anthropic_run.OpenCreate, match="f" * 32):
        run("vote-haiku", fake, at=PEAK + timedelta(minutes=11), sleep=meanwhile)
    assert "batch_id" not in api_run.read_intents(folder / "intents.jsonl")[intent["request"]]


def test_a_list_that_lags_behind_does_not_keep_the_run_waiting():
    folder = make_job(n=2)
    fake = FakeClient()
    fake.lose_answers.append(lost())
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    fake.stale_list = True                 # the list says the batch is still running; retrieve says it has ended
    run("vote-haiku", fake, at=PEAK + timedelta(minutes=11))
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    assert intent["batch_id"] == fake.creates[0]["id"] and intent["settled"] == "results" and len(fake.listed) == 2


def test_a_batch_of_the_right_size_made_after_the_window_stops_for_a_person():
    folder = make_job(n=2)
    fake = FakeClient()
    fake.create_errors.append(lost(anthropic.APITimeoutError))
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    # A batch of its size, made 12 minutes after the intent: what a slow upload's batch looks like. Settling the
    # intent as not created could leave a billed batch on no intent, so a person decides.
    late = fake.add_batch(["P0001-t1", "P0002-t1"], PEAK + timedelta(minutes=12))
    with pytest.raises(anthropic_run.OpenCreate) as raised:
        run("vote-haiku", fake, at=PEAK + timedelta(minutes=30))
    assert late in str(raised.value) and "settled" not in api_run.read_intents(folder / "intents.jsonl")[intent["request"]]


def test_a_batch_another_intent_names_or_that_holds_other_requests_is_never_attached():
    # check1-opus made a batch of two requests, P0001-t1 and P0002-t1, within the window, and its intent names it.
    make_job("check1-opus", line=7, model=OPUS, n=2)
    fake = FakeClient()
    run("check1-opus", fake)
    folder = make_job(n=2)
    fake.create_errors.append(lost(anthropic.APITimeoutError))     # vote-haiku's create made nothing
    with pytest.raises(anthropic_run.ApiError):
        run("vote-haiku", fake)
    (intent,) = api_run.read_intents(folder / "intents.jsonl").values()
    # Its custom ids are the same as vote-haiku's would be, but its batch belongs to check1-opus: never a candidate.
    out = run("vote-haiku", fake, at=PEAK + timedelta(minutes=11))
    assert api_run.read_intents(folder / "intents.jsonl")[intent["request"]]["settled"] == "not created"
    assert out["unfinished"] == [] and all(e["model"] == HAIKU for es in api_run.read_log(folder / "log.jsonl").values() for e in es)
    # A batch nobody names, of the right size and in the window, whose requests are other pastes': not attached either.
    make_job("vote-sonnet", line=6, model=SONNET, n=2)
    fake.create_errors.append(lost(anthropic.APITimeoutError))
    with pytest.raises(anthropic_run.ApiError):
        run("vote-sonnet", fake, at=PEAK + timedelta(hours=1))
    stranger = fake.add_batch(["P0101-t1", "P0102-t1"], PEAK + timedelta(hours=1, minutes=1), model=SONNET)
    with pytest.raises(anthropic_run.OpenCreate, match=stranger):
        run("vote-sonnet", fake, at=PEAK + timedelta(hours=2))
    assert not (jobs.jobs_root() / "vote-sonnet" / "log.jsonl").exists()


def test_custom_ids_fit_the_batch_pattern(tmp_path):
    longest = "P" + "9" * 60                                       # 61 characters: with -t2, 64
    fake = FakeClient({"P0001": ["half a reply"]})
    send(label_jobs(2) + [label_job(longest), label_job("P-t1")], tmp_path, 1.0, fake)
    custom = [r["custom_id"] for c in fake.creates for r in c["requests"]]
    assert custom == ["P0001-t1", "P0002-t1", f"{longest}-t1", "P-t1-t1", "P0001-t2"]
    assert all(re.fullmatch("[a-zA-Z0-9_-]{1,64}", custom_id) for custom_id in custom)
    assert api_run.read_log(tmp_path / "log.jsonl")["P-t1"][0]["ok"]      # an id with -t<n> in it still maps back
    for bad in ("P 1", "P/1", "P.1", "P" * 62, ""):
        with pytest.raises(ValueError, match="paste id"):
            send([label_job(bad)], tmp_path / "bad", 1.0, fake)
        with pytest.raises(ValueError, match="paste id"):
            jobs.create_job("vote-haiku", line=5, provider="anthropic", model=HAIKU, kind="label", template=LABEL_TEMPLATE,
                            pastes=[{**paste_records(1)[0], "id": bad}])
    assert len(fake.creates) == 2 and not (tmp_path / "bad").exists() and jobs.job_names() == []


def test_the_key_comes_from_the_environment_or_the_keychain_and_never_reaches_a_file(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", " sk-ant-env \n")
    assert anthropic_run.api_key() == "sk-ant-env"
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    secret = "sk-ant-api03-keychain-only-0123456789"
    calls = []

    def keychain(args, **kwargs):
        calls.append(args)
        return SimpleNamespace(returncode=0, stdout=secret + "\n", stderr="")

    monkeypatch.setattr(anthropic_run.subprocess, "run", keychain)
    assert anthropic_run.api_key() == secret
    assert calls == [["security", "find-generic-password", "-a", "chat-classifier", "-s", "chat-classifier-anthropic", "-w"]]
    assert (anthropic_run.KEYCHAIN_ACCOUNT, anthropic_run.KEYCHAIN_SERVICE) == ("chat-classifier", "chat-classifier-anthropic")
    monkeypatch.setattr(anthropic_run.subprocess, "run", lambda args, **kwargs: SimpleNamespace(returncode=44, stdout="", stderr="x"))
    with pytest.raises(ValueError, match="security add-generic-password -a chat-classifier -s chat-classifier-anthropic -w"):
        anthropic_run.api_key()

    def no_security(args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "security")

    monkeypatch.setattr(anthropic_run.subprocess, "run", no_security)
    with pytest.raises(ValueError, match="no Anthropic API key"):
        anthropic_run.api_key()
    # A run given no client and no key reads the key from the Keychain and hands it to the client, and to nothing else.
    monkeypatch.setattr(anthropic_run.subprocess, "run", keychain)
    fake = FakeClient({"P0002": [OVERLOADED]})
    given = []
    monkeypatch.setattr(anthropic_run, "make_client", lambda key: given.append(key) or fake)
    make_job(n=3)
    out = jobs.run_job("vote-haiku", 5.0, check, now=lambda: PEAK, sleep=lambda s: None)
    assert given == [secret] and out["unfinished"] == [] and len(fake.creates) == 2
    files = [path for path in store.data_dir().rglob("*") if path.is_file()]
    assert len(files) > 5 and [path for path in files if secret.encode("utf-8") in path.read_bytes()] == []
    # Before it sends, the run says where the key came from, and never the key.
    captured = capsys.readouterr()
    assert "Anthropic key: from the Keychain" in captured.out and secret not in captured.out + captured.err
    from_env = "sk-ant-api03-from-the-env-9876543210"
    monkeypatch.setenv("ANTHROPIC_API_KEY", from_env)
    make_job("vote-sonnet", line=6, model=SONNET, n=1)
    jobs.run_job("vote-sonnet", 5.0, check, now=lambda: PEAK, sleep=lambda s: None)
    captured = capsys.readouterr()
    assert "Anthropic key: from $ANTHROPIC_API_KEY" in captured.out and from_env not in captured.out + captured.err
    assert given == [secret, from_env]


def test_batches_are_created_without_the_sdks_retries_and_a_refused_create_is_settled(tmp_path):
    slept = []
    fake = FakeClient()
    fake.create_errors += [status_error(anthropic.OverloadedError, 529, "overloaded_error", "Overloaded"),
                           status_error(anthropic.RateLimitError, 429, "rate_limit_error", "Too many requests")]
    out = send(label_jobs(2), tmp_path, 1.0, fake, sleep=slept.append)
    # The SDK sends a create again after a timeout, which could make a second batch that no intent names. So creates
    # go out with max_retries=0, and with a timeout set here: 10 minutes for each read or write, so an upload of any
    # length goes through while it moves. A 4xx or a 529 is a refusal, so no batch was made: its intent is settled at
    # once, and the runner tries again itself, under a new intent.
    (options,) = [c["options"] for c in fake.creates]
    assert options["max_retries"] == 0 and fake.attempts == 3
    assert (options["timeout"].read, options["timeout"].write, options["timeout"].connect) == (600.0, 600.0, 5.0)
    overloaded, limited, sent = api_run.read_intents(tmp_path / "intents.jsonl").values()
    assert (overloaded["settled"], limited["settled"]) == ("http 529", "http 429")
    assert "batch_id" not in overloaded and "batch_id" not in limited
    assert sent["batch_id"] == fake.creates[0]["id"] and sent["settled"] == "results"
    assert slept == [2, 4, 60] and out["unfinished"] == []
    # A status that trying again cannot help stops the run, settled; the message has the status and the API's
    # message, never the request's headers.
    key = "sk-ant-api03-in-a-header-0123456789"
    fake = FakeClient()
    fake.create_errors.append(status_error(anthropic.AuthenticationError, 401, "authentication_error", "invalid x-api-key",
                                           headers={"Authorization": f"Bearer {key}"}))
    with pytest.raises(anthropic_run.ApiError) as raised:
        send(label_jobs(2), tmp_path / "b", 1.0, fake)
    error = raised.value
    assert (error.status, error.fatal, fake.creates) == (401, True, [])
    assert str(error) == "Anthropic API error 401: invalid x-api-key"
    assert error.__cause__ is None and error.__suppress_context__
    (intent,) = api_run.read_intents(tmp_path / "b" / "intents.jsonl").values()
    assert intent["settled"] == "http 401"


def test_the_client_uses_only_the_key_it_is_given(monkeypatch):
    # Another credential, a profile or another host in the environment is ignored: only the given key is sent, and
    # only to api.anthropic.com.
    for name, value in (("ANTHROPIC_API_KEY", "sk-ant-env"), ("ANTHROPIC_AUTH_TOKEN", "sk-ant-oat-token"),
                        ("ANTHROPIC_PROFILE", "someone"), ("ANTHROPIC_BASE_URL", "https://elsewhere.example")):
        monkeypatch.setenv(name, value)
    client = REAL_MAKE_CLIENT("sk-ant-given")
    assert isinstance(client, anthropic.Anthropic)
    assert (client.api_key, client.auth_token, client.credentials) == ("sk-ant-given", None, None)
    assert client.max_retries == 5 and str(client.base_url).rstrip("/") == "https://api.anthropic.com"
    assert client.auth_headers == {"Authorization": "Bearer sk-ant-given"}
    creator = client.with_options(max_retries=0)
    assert (creator.api_key, creator.auth_token, creator.credentials, str(creator.base_url).rstrip("/"), creator.max_retries) == \
        ("sk-ant-given", None, None, "https://api.anthropic.com", 0)
    # The SDK puts the headers in ANTHROPIC_CUSTOM_HEADERS on every request, after the key's, so they could replace it.
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer sk-ant-other")
    with pytest.raises(ValueError, match="ANTHROPIC_CUSTOM_HEADERS"):
        REAL_MAKE_CLIENT("sk-ant-given")
    monkeypatch.delenv("ANTHROPIC_CUSTOM_HEADERS")
    with pytest.raises(ValueError, match="empty"):
        REAL_MAKE_CLIENT("")


def test_a_line_with_nothing_left_still_collects_its_batches():
    make_job("check1-opus", line=7, model=OPUS, n=2)
    # Two pastes of a million counted tokens: Opus's worst cases reserve $4.52 of line 7's $5.
    fake = FakeClient(tokens=1_000_000, usage=(1000, 100))
    with pytest.raises(Stop):
        run("check1-opus", fake, sleep=stop)
    assert budget.line_spent(7) == pytest.approx(2 * anthropic_run.worst_case(OPUS, "label", 1_000_000))
    # Another job on the line spends all but $0.0005 of the rest.
    other = make_job("check2-opus", line=7, model=OPUS, n=1)
    rest = budget.remaining(7) - 0.0005
    (other / "log.jsonl").write_text(json.dumps({"id": "P0001", "try": 1, "ok": True, "why": "", "cost": rest, "usage": None,
                                                 "model": OPUS, "request": "r1", "at": "2026-12-01T07:30:00+00:00"}) + "\n")
    with pytest.raises(budget.OverBudget, match="check1-opus"):     # the message names the job holding the reserve
        run("check2-opus", fake)
    # The job with a batch out can still collect it. It sends nothing new, and collecting frees what the reserve held.
    out = run("check1-opus", fake)
    assert len(fake.creates) == 1 and out["unfinished"] == [] and out["cost"] == pytest.approx(2 * spent_on((1000, 100), OPUS))
    assert out["line_left"] == pytest.approx(5 - rest - 2 * spent_on((1000, 100), OPUS))


def test_a_line_with_nothing_left_still_resolves_its_open_creates():
    make_job("check1-opus", line=7, model=OPUS, n=2)
    fake = FakeClient(tokens=1_000_000, usage=(1000, 100))
    fake.lose_answers.append(lost())                         # the batch is made, and its answer lost
    with pytest.raises(anthropic_run.ApiError):
        run("check1-opus", fake)
    other = make_job("check2-opus", line=7, model=OPUS, n=1)
    rest = budget.remaining(7) - 0.0005
    (other / "log.jsonl").write_text(json.dumps({"id": "P0001", "try": 1, "ok": True, "why": "", "cost": rest, "usage": None,
                                                 "model": OPUS, "request": "r1", "at": "2026-12-01T07:30:00+00:00"}) + "\n")
    with pytest.raises(budget.OverBudget, match="check1-opus"):
        run("check2-opus", fake)
    # The job whose create is open can still find its batch, once the window has closed, and collect it, sending
    # nothing new.
    out = run("check1-opus", fake, at=PEAK + timedelta(minutes=11))
    assert len(fake.creates) == 1 and out["unfinished"] == [] and out["cost"] == pytest.approx(2 * spent_on((1000, 100), OPUS))
    assert out["line_left"] == pytest.approx(5 - rest - 2 * spent_on((1000, 100), OPUS))


def test_tokens_are_counted_once_per_paste_with_the_requests_settings(tmp_path):
    fake = FakeClient({"P0001": ["half a reply"]})
    send(label_jobs(2), tmp_path, 1.0, fake, model=SONNET)
    # P0001 went twice, but its tokens were counted once, with the request's settings (count_tokens takes no max_tokens).
    params = anthropic_run.request_params(SONNET, "label", "label batch P0001")
    del params["max_tokens"]
    assert len(fake.counted) == 2 and fake.counted[0] == params
    sha = lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()
    kept = json.loads((tmp_path / "tokens.json").read_text(encoding="utf-8"))
    assert kept == {paste_id: {"model": SONNET, "sha256": sha(f"label batch {paste_id}"), "input_tokens": 1000}
                    for paste_id in ("P0001", "P0002")}
    # A count kept for other text or another model is counted again.
    kept["P0003"] = {"model": SONNET, "sha256": sha("other text"), "input_tokens": 1}
    kept["P0004"] = {"model": HAIKU, "sha256": sha("label batch P0004"), "input_tokens": 1}
    (tmp_path / "tokens.json").write_text(json.dumps(kept), encoding="utf-8")
    send([label_job("P0003"), label_job("P0004")], tmp_path, 1.0, fake, model=SONNET)
    assert len(fake.counted) == 4
    kept = json.loads((tmp_path / "tokens.json").read_text(encoding="utf-8"))
    assert kept["P0003"]["input_tokens"] == kept["P0004"]["input_tokens"] == 1000 and kept["P0004"]["model"] == SONNET
