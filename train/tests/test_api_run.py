# test_api_run.py: running a round's batches through DeepSeek's API, with the API faked (conftest.py points
# CHATCLS_DATA at tmp_path and CHATCLS_BATCHING at helpers.BATCHING). No test reaches the network.
import dataclasses, json, re, threading
from datetime import datetime, timezone
import pytest
from chatcls import api_run, rounds, store, taxonomy as t
from chatcls.cells import cell_to_dict
from chatcls.items import Item, Turn
from helpers import SMOKE_CELLS, use_batching

PEAK = datetime(2026, 12, 1, 7, 30, tzinfo=timezone.utc)          # a Tuesday, 07:30 UTC
OFF_PEAK = datetime(2026, 12, 1, 15, 35, tzinfo=timezone.utc)
WEEKEND = datetime(2026, 12, 5, 7, 30, tzinfo=timezone.utc)       # a Saturday


@pytest.fixture
def round_1(tmp_path, monkeypatch):
    """Round 1 of gen-train over 3 cells (2 a batch) and label-train over 4 real items (2 a batch): G0001, G0002, L0001, L0002."""
    path = tmp_path / "phases.json"
    path.write_text(json.dumps([
        {"name": "gen-train", "kind": "gen", "cells": "cells-train", "pool": "synthetic-train", "template": "generate-batch-prompt.txt"},
        {"name": "label-train", "kind": "label", "pools": {"real-train": 4}}]))
    monkeypatch.setenv("CHATCLS_PHASES", str(path))
    store.freeze_records("cells-train", [cell_to_dict(dataclasses.replace(SMOKE_CELLS[0], cell_id=f"c{k:04d}")) for k in (1, 2, 3)])
    store.freeze_pool("real-train", [Item(f"wc{k:02d}", "wildchat", "chatgpt", (Turn("user", f"question {k}"),)) for k in range(4)])
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=2, gen_cells_per_batch=2)
    return rounds.export()["folder"]


def good(batch_id):
    record = store.load_manifest(batch_id)
    if record["kind"] == "label":
        n = len(record["item_ids"])
        return "\n".join([f"BATCH,{batch_id}", *[f"{k},0,asking,specific_info" for k in range(1, n + 1)], f"END,{n}"])
    lines = [f"BATCH,{batch_id}"]
    for cell in record["cell_ids"]:
        for p in t.PLATFORMS:
            lines += [f"<<<CHAT {cell} {p}>>>", f"[user]: a question from {cell} on {p}", f"<<<END {cell} {p}>>>"]
    return "\n".join(lines + [f"END,{4 * len(record['cell_ids'])}"])


def batch_of(payload):
    return next(line.split(": ", 1)[1] for line in payload["messages"][0]["content"].splitlines() if line.startswith("BATCH ID: "))


class FakeApi:
    """Answers each request with replies[batch id] in turn (a string, or an ApiError to raise), else a good reply."""

    def __init__(self, replies=None, finish="stop", model="deepseek-flash"):
        self.replies, self.finish, self.model, self.calls = replies or {}, finish, model, []

    def __call__(self, payload, key, timeout=600):
        batch_id = batch_of(payload)
        self.calls.append((batch_id, payload, key))
        queue = self.replies.get(batch_id)
        answer = queue.pop(0) if queue else good(batch_id)
        if isinstance(answer, api_run.ApiError):
            raise answer
        return {"model": self.model, "choices": [{"message": {"content": answer}, "finish_reason": self.finish}],
                "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 200, "prompt_cache_miss_tokens": 800,
                          "completion_tokens": 100}}


def run(folder, fake, **kwargs):
    return api_run.run(folder, budget=kwargs.pop("budget", 5.0), post=fake, key="sk-test", now=lambda: OFF_PEAK,
                       sleep=lambda s: None, workers=kwargs.pop("workers", 1), **kwargs)


def test_each_request_sends_the_paste_alone_to_deepseek_flash_with_thinking_off():
    payload = api_run.payload("the paste\n", "label")
    assert payload == {"model": "deepseek-flash", "messages": [{"role": "user", "content": "the paste\n"}],
                       "thinking": {"type": "disabled"}, "max_tokens": 4096, "stream": False}
    assert api_run.payload("x", "gen")["max_tokens"] == 16384


def test_the_cost_follows_deepseeks_peak_and_off_peak_prices():
    usage = {"prompt_tokens": 1_000_000, "prompt_cache_hit_tokens": 200_000, "prompt_cache_miss_tokens": 800_000,
             "completion_tokens": 1_000_000}
    peak = 0.2 * 0.006 + 0.8 * 0.30 + 1.20
    assert api_run.cost(usage, PEAK) == pytest.approx(peak)
    assert api_run.cost(usage, OFF_PEAK) == pytest.approx(peak / 2)
    assert api_run.cost(usage, WEEKEND) == pytest.approx(peak / 2)
    assert [api_run.is_peak(datetime(2026, 12, 1, h, 0, tzinfo=timezone.utc)) for h in (0, 1, 3, 4, 5, 6, 9, 10)] == \
        [False, True, True, False, False, True, True, False]


def test_a_round_whose_replies_are_all_good_comes_back_whole(round_1):
    fake = FakeApi()
    out = run(round_1, fake)
    assert sorted(b for b, _, _ in fake.calls) == ["G0001", "G0002", "L0001", "L0002"]
    assert all(key == "sk-test" for _, _, key in fake.calls)
    assert all(p["messages"][0]["content"] == store.paste_path(b).read_text(encoding="utf-8") for b, p, _ in fake.calls)
    assert out["file"] == round_1 / "round-1-replies-api.md" and out["unfinished"] == []
    assert out["cost"] == pytest.approx(4 * (200 * 0.006 + 800 * 0.30 + 100 * 1.20) / 2 / 1e6)
    text = out["file"].read_text(encoding="utf-8")
    assert text.startswith("MODEL: api.deepseek.com deepseek-flash\n\n")
    imported = rounds.import_file(out["file"])
    assert imported["labeller"] == "api.deepseek.com deepseek-flash"
    (event,) = [e for e in store.read_round_events() if e["event"] == "import"]
    assert sorted(event["stored"]) == ["G0001", "G0002", "L0001", "L0002"] and event["refused"] == {} and event["absent"] == []
    log = [json.loads(line) for line in (round_1 / "api" / "log.jsonl").read_text().splitlines()]
    assert len(log) == 4 and all(entry["ok"] and entry["try"] == 1 for entry in log)
    assert "sk-test" not in (round_1 / "api" / "log.jsonl").read_text() and "sk-test" not in text


def test_a_reply_that_would_not_be_stored_whole_is_sent_once_more_and_both_go_in_the_file(round_1):
    short = "BATCH,L0001\n1,0,asking,specific_info\nEND,1"
    fake = FakeApi({"L0001": [short]})
    out = run(round_1, fake)
    assert [b for b, _, _ in fake.calls].count("L0001") == 2
    text = out["file"].read_text(encoding="utf-8")
    assert text.index(short) < text.index(good("L0001"))       # the import tries the last copy first
    assert (round_1 / "api" / "L0001.1.txt").read_text(encoding="utf-8") == short
    rounds.import_file(out["file"])
    assert {l.item_id for l in store.read_labels() if l.batch_id == "L0001"} == set(store.load_manifest("L0001")["item_ids"])


def test_two_bad_replies_go_in_the_file_for_the_import_to_refuse_and_an_empty_one_becomes_a_refused_line(round_1):
    fake = FakeApi({"L0001": ["no rows here", "still none"], "L0002": ["", ""]})
    out = run(round_1, fake)
    text = out["file"].read_text(encoding="utf-8")
    assert "REFUSED,L0002\n" in text and "REFUSED,L0001" not in text
    assert out["failed"] == ["L0001", "L0002"]


def test_the_best_try_goes_last_in_the_file_since_the_import_tries_the_last_first(round_1):
    partial = "BATCH,L0001\n1,0,asking,specific_info\n2,0,asking,not_a_topic\nEND,2"     # one valid row of two
    fake = FakeApi({"L0001": [partial, "nothing useful"]})
    out = run(round_1, fake)
    text = out["file"].read_text(encoding="utf-8")
    assert text.index("nothing useful") < text.index(partial)
    rounds.import_file(out["file"])
    assert len([l for l in store.read_labels() if l.batch_id == "L0001"]) == 1


def test_transient_errors_are_retried_and_do_not_use_a_try(round_1):
    fake = FakeApi({"G0001": [api_run.ApiError(429, "slow down", fatal=False), api_run.ApiError(None, "timed out", fatal=False)]})
    out = run(round_1, fake)
    assert [b for b, _, _ in fake.calls].count("G0001") == 3 and out["unfinished"] == []
    assert (round_1 / "api" / "G0001.1.txt").exists() and not (round_1 / "api" / "G0001.2.txt").exists()


def test_a_fatal_error_stops_the_run_keeps_what_came_back_and_writes_no_file(round_1):
    fake = FakeApi({"L0001": [api_run.ApiError(402, "Insufficient Balance", fatal=True)]})
    with pytest.raises(api_run.ApiError, match="402"):
        run(round_1, fake)
    assert not (round_1 / "round-1-replies-api.md").exists()
    assert (round_1 / "api" / "G0001.1.txt").exists()          # G0001 and G0002 go first, and are kept
    # Run again: the kept replies are not paid for twice.
    fake = FakeApi()
    out = run(round_1, fake)
    assert sorted(b for b, _, _ in fake.calls) == ["L0001", "L0002"] and out["unfinished"] == []


def test_a_finished_round_run_again_sends_nothing(round_1):
    first = run(round_1, FakeApi())["file"].read_bytes()
    fake = FakeApi()
    out = run(round_1, fake)
    assert fake.calls == [] and out["file"].read_bytes() == first and out["cost"] == pytest.approx(0)


def test_the_budget_stops_the_run_before_it_is_spent(round_1):
    fake = FakeApi()
    # Each request is reserved at its worst case before it is sent: a generator batch's (16,384 tokens out) does not fit
    # in $0.005, a label batch's does, so the run skips the generator batches and sends the label batches.
    out = run(round_1, fake, budget=0.005)
    assert sorted(b for b, _, _ in fake.calls) == ["L0001", "L0002"]
    assert out["file"] is None and out["unfinished"] == ["G0001", "G0002"] and out["cost"] <= 0.005


def test_only_runs_the_named_batches_and_writes_no_file(round_1):
    fake = FakeApi()
    out = run(round_1, fake, only=["G0001", "L0001"])
    assert sorted(b for b, _, _ in fake.calls) == ["G0001", "L0001"] and out["file"] is None
    with pytest.raises(ValueError, match="L0042 is not a batch of this round"):
        run(round_1, fake, only=["L0042"])


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_each_attempt_writes_an_intent_and_its_log_entry_names_it(round_1):
    intents = round_1 / "api" / "intents.jsonl"
    fake = FakeApi({"G0001": [api_run.ApiError(429, "slow down", fatal=False), api_run.ApiError(None, "timed out", fatal=False)]})
    on_disk = []

    def post(payload, key, timeout=600):
        on_disk.append(read_lines(intents)[-1])       # the attempt's intent is on disk before its POST
        return fake(payload, key, timeout)

    run(round_1, post)
    lines = read_lines(intents)
    opened = [line for line in lines if "kind" in line]
    assert opened == on_disk and len(opened) == 6     # G0001 three times, the other three batches once
    for intent in opened:
        assert set(intent) == {"request", "kind", "ids", "try", "reserve", "at"}
        assert intent["kind"] == "request" and len(intent["ids"]) == 1 and intent["try"] == 1 and intent["reserve"] > 0
        assert re.fullmatch("[0-9a-f]{32}", intent["request"])
    assert len({intent["request"] for intent in opened}) == 6
    first, timed_out, answered = [intent["request"] for intent in opened if intent["ids"] == ["G0001"]]
    # The 429 is settled by its status; the timeout gets no line, since it may have been served.
    assert [line for line in lines if "kind" not in line] == [{"request": first, "settled": "http 429"}]
    log = api_run.read_log(round_1 / "api" / "log.jsonl")
    assert [entry["request"] for entry in log["G0001"]] == [answered]
    for batch_id in ("G0002", "L0001", "L0002"):
        (intent,) = [i for i in opened if i["ids"] == [batch_id]]
        assert [entry["request"] for entry in log[batch_id]] == [intent["request"]]
    assert timed_out not in {entry["request"] for entries in log.values() for entry in entries}
    assert "sk-test" not in intents.read_text(encoding="utf-8")


def test_a_request_with_no_response_stays_counted(round_1):
    paste = store.paste_path("L0001").read_text(encoding="utf-8")
    reserve = api_run.cost({"prompt_cache_miss_tokens": len(paste.encode("utf-8")) + 64,
                            "completion_tokens": api_run.MAX_TOKENS["label"]}, OFF_PEAK)
    fake = FakeApi({"L0001": [api_run.ApiError(None, "timed out", fatal=False) for _ in range(api_run.ATTEMPTS)]})
    out = run(round_1, fake, only=["L0001"], budget=2.5 * reserve)
    # A request that got no response may have been served and billed, so its reserve stays counted for the rest of
    # the run: two fit in the budget, and the third attempt does not.
    assert [b for b, _, _ in fake.calls] == ["L0001", "L0001"]
    assert out["unfinished"] == ["L0001"] and out["cost"] == 0
    lines = read_lines(round_1 / "api" / "intents.jsonl")
    assert [line["ids"] for line in lines] == [["L0001"], ["L0001"]] and all("settled" not in line for line in lines)
    assert [line["reserve"] for line in lines] == pytest.approx([reserve, reserve])
    assert not (round_1 / "api" / "log.jsonl").exists()


def test_the_reservation_counts_utf8_bytes(tmp_path):
    paste = "é" * 1000                                 # 1,000 characters, 2,000 bytes in UTF-8
    answer = {"model": "deepseek-flash", "choices": [{"message": {"content": "fine"}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 2000, "prompt_cache_miss_tokens": 2000, "completion_tokens": 10}}
    calls = []

    def post(payload, key, timeout=600):
        calls.append(payload)
        return answer

    def send(out_dir, budget):
        return api_run.send_all([{"id": "X", "kind": "label", "paste": paste, "check": lambda text: (True, "", 1)}],
                                out_dir, budget, post=post, key="sk-test", now=lambda: OFF_PEAK, sleep=lambda s: None, workers=1)

    by_bytes = api_run.cost({"prompt_cache_miss_tokens": 2064, "completion_tokens": 4096}, OFF_PEAK)
    by_chars = api_run.cost({"prompt_cache_miss_tokens": 1064, "completion_tokens": 4096}, OFF_PEAK)
    send(tmp_path / "a", 5.0)
    (intent,) = read_lines(tmp_path / "a" / "intents.jsonl")
    assert intent["reserve"] >= by_bytes * (1 - 1e-12)
    # A budget that would hold the paste counted in characters, but not in bytes, sends nothing.
    out = send(tmp_path / "b", (by_chars + by_bytes) / 2)
    assert len(calls) == 1 and out["unfinished"] == ["X"]


def test_an_interrupt_in_one_send_stops_every_worker_before_the_run_lets_go(tmp_path, monkeypatch):
    stopped = threading.Event()

    class Watched(threading.Event):
        """send_all's stop flag, watched: setting it also sets `stopped`."""

        def set(self):
            super().set()
            stopped.set()

    monkeypatch.setattr(api_run, "Event", Watched)
    a_sent, calls = threading.Event(), []

    def post(payload, key, timeout=600):
        paste = payload["messages"][0]["content"]
        calls.append(paste)
        if paste == "A":
            a_sent.set()
            raise api_run.ApiError(None, "timed out", fatal=False)     # A tries again after its sleep
        a_sent.wait(5)
        raise KeyboardInterrupt                                        # B is interrupted while A is in flight

    def sleep(seconds):
        stopped.wait(5)                                                # A sleeps until the run has stopped

    jobs = [{"id": paste, "kind": "label", "paste": paste, "check": lambda text: (True, "", 1)} for paste in "ABC"]
    with pytest.raises(KeyboardInterrupt):
        api_run.send_all(jobs, tmp_path, 5.0, post=post, key="sk-test", now=lambda: OFF_PEAK, sleep=sleep, workers=2)
    # The interrupt set stop before the pool waited for A: A started no second attempt, and C, waiting for a
    # worker, never started. So nothing is sent after the caller lets go of the line.
    assert stopped.is_set() and sorted(calls) == ["A", "B"]


def test_an_interrupt_in_the_main_thread_stops_every_worker_too(tmp_path, monkeypatch):
    stopped = threading.Event()

    class Watched(threading.Event):
        def set(self):
            super().set()
            stopped.set()

    a_sent, calls = threading.Event(), []

    def ctrl_c(futures, return_when):
        a_sent.wait(5)
        raise KeyboardInterrupt                                        # Ctrl-C lands in the main thread, while A is out

    def post(payload, key, timeout=600):
        calls.append(payload["messages"][0]["content"])
        a_sent.set()
        raise api_run.ApiError(None, "timed out", fatal=False)

    monkeypatch.setattr(api_run, "Event", Watched)
    monkeypatch.setattr(api_run, "wait", ctrl_c)
    jobs = [{"id": paste, "kind": "label", "paste": paste, "check": lambda text: (True, "", 1)} for paste in "AB"]
    with pytest.raises(KeyboardInterrupt):
        api_run.send_all(jobs, tmp_path, 5.0, post=post, key="sk-test", now=lambda: OFF_PEAK,
                         sleep=lambda seconds: stopped.wait(5), workers=1)
    assert stopped.is_set() and calls == ["A"]                         # no second attempt for A, and B never started


def test_the_key_comes_from_the_environment_or_the_keychain(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", " sk-env ")
    assert api_run.api_key() == "sk-env"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    calls = []

    class Done:
        def __init__(self, code, out):
            self.returncode, self.stdout = code, out

    monkeypatch.setattr(api_run.subprocess, "run", lambda args, **kw: calls.append(args) or Done(0, "sk-keychain\n"))
    assert api_run.api_key() == "sk-keychain" and calls[0][:3] == ["security", "find-generic-password", "-s"]
    monkeypatch.setattr(api_run.subprocess, "run", lambda args, **kw: Done(44, ""))
    with pytest.raises(ValueError, match="no DeepSeek API key"):
        api_run.api_key()
