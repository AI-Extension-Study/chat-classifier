# test_v3_budget.py: v3's budget lines, the job folders and their ledger, the line locks, and v3-spend. conftest.py
# points CHATCLS_DATA and CHATCLS_REPORTS at temporary folders. DeepSeek is a fake post; no test reaches the network
# or the Keychain.
import json
from datetime import datetime, timezone

import pytest

from chatcls import api_run, cli, store, taxonomy
from chatcls.v3 import anthropic_run, budget, jobs
from chatcls.v3 import cli as v3_cli
from chatcls.v3.labels import LABEL_TEMPLATE

PEAK = datetime(2026, 12, 1, 7, 30, tzinfo=timezone.utc)          # test_api_run.py's: a Tuesday, 07:30 UTC
OFF_PEAK = datetime(2026, 12, 1, 15, 35, tzinfo=timezone.utc)
AT = "2026-12-01T15:35:00+00:00"
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"

# The design's budget table (docs/superpowers/specs/2026-12-02-classifier-v3-design.md, Budget).
DESIGN_TABLE = {
    "1": {"account": "deepseek", "job": "synthetic training chats", "cap": 5},
    "2": {"account": "deepseek", "job": "first vote on every message", "cap": 10},
    "3": {"account": "anthropic", "job": "pilot, 300 messages, three models", "cap": 5},
    "4": {"account": "anthropic", "job": "synthetic test chats (Claude Sonnet 5.5)", "cap": 5},
    "5": {"account": "anthropic", "job": "second vote on every message (Claude Haiku 5.5)", "cap": 5},
    "6": {"account": "anthropic", "job": "deciding votes (Claude Sonnet 5.5)", "cap": 10},
    "7": {"account": "anthropic", "job": "quality checks, ~500 + ~1,000 messages (Claude Opus 5.5)", "cap": 5},
    "8": {"account": "deepseek", "job": "reserve: a rerun after the pilot, or a third voter", "cap": 5},
}


@pytest.fixture(autouse=True)
def _no_keychain_or_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the Keychain, the network or a real API client")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(anthropic_run.subprocess, "run", refuse)
    monkeypatch.setattr(api_run.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(anthropic_run, "make_client", refuse)


def pastes(n, kind="label", text="label these"):
    """n paste records P0001, ...: a label paste lists its items, a generator paste holds its cells."""
    out = []
    for k in range(1, n + 1):
        paste_id = f"P{k:04d}"
        record = {"id": paste_id, "kind": kind, "paste": f"BATCH ID: {paste_id}\n{text}"}
        record.update({"item_ids": [f"wc{k}a", f"wc{k}b"]} if kind == "label" else {"cells": [{"cell_id": f"v3tr{k:05d}"}]})
        out.append(record)
    return out


def check(paste, text):
    ok = text == f"ok {paste['id']}"
    return ok, "" if ok else "not this paste's reply", 1 if ok else -1


def make(name, line, provider="deepseek", model="deepseek-flash", n=2, **changes):
    args = {"line": line, "provider": provider, "model": model, "kind": "label", "template": LABEL_TEMPLATE,
            "pastes": pastes(n)}
    return jobs.create_job(name, **{**args, **changes})


def append(path, *records):
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def entry(paste_id, n, cost, request, ok=True):
    """A log entry, as the runners write them."""
    return {"id": paste_id, "try": n, "ok": ok, "why": "", "cost": cost, "usage": None, "model": None,
            "request": request, "at": AT}


def deepseek(calls, fail=None):
    """A fake api_run.post: answers 'ok <paste id>', or raises the next of fail[paste id]."""
    fail = {key: list(value) for key, value in (fail or {}).items()}

    def post(body, key, timeout=900):
        paste_id = body["messages"][0]["content"].split("\n")[0].removeprefix("BATCH ID: ")
        calls.append(paste_id)
        if fail.get(paste_id):
            raise fail[paste_id].pop(0)
        return {"model": "deepseek-flash", "choices": [{"message": {"content": f"ok {paste_id}"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 100,
                          "completion_tokens": 10}}

    return post


def run_deepseek(name, post, **kwargs):
    return jobs.run_job(name, kwargs.pop("budget", 1.0), check, post=post, key="sk-test", now=kwargs.pop("now", lambda: OFF_PEAK),
                        sleep=lambda s: None, workers=1, **kwargs)


def test_the_lines_are_the_designs_budget_table():
    path = taxonomy.REPO_ROOT / "train" / "config" / "v3_budget.json"
    assert json.loads(path.read_text(encoding="utf-8")) == DESIGN_TABLE
    assert budget.LINES == {int(n): line for n, line in DESIGN_TABLE.items()}
    assert sum(line["cap"] for line in budget.LINES.values()) == 50


def test_line_spent_sums_the_lines_jobs_and_their_unsettled_reserves():
    haiku = make("pilot-haiku", 3, "anthropic", HAIKU, n=5)
    sonnet = make("pilot-sonnet", 3, "anthropic", SONNET, n=1)
    flash = make("pilot-deepseek", 2)
    make("vote-haiku", 5, "anthropic", HAIKU)
    # pilot-haiku: r4's create was refused with a status; r1's results are all logged and settled; r2 is out, one
    # result of two logged so far, and a log entry never settles a batch; r3's create got no answer (no batch id), so
    # its batch may exist: it stays open until a run finds the batch or settles it as not created.
    append(haiku / "intents.jsonl",
           {"request": "r4", "kind": "batch", "ids": ["P0005"], "reserve": 0.7, "at": AT},
           {"request": "r4", "settled": "http 529"},
           {"request": "r1", "kind": "batch", "ids": ["P0001", "P0002"], "reserve": 0.5, "at": AT},
           {"request": "r1", "batch_id": "msgbatch_1"},
           {"request": "r2", "kind": "batch", "ids": ["P0003", "P0004"], "reserve": 0.3, "at": AT},
           {"request": "r2", "batch_id": "msgbatch_2"},
           {"request": "r3", "kind": "batch", "ids": ["P0005"], "reserve": 0.2, "at": AT},
           {"request": "r1", "settled": "results"})
    append(haiku / "log.jsonl", entry("P0001", 1, 0.10, "r1"), entry("P0002", 1, 0.05, "r1"), entry("P0003", 1, 0.04, "r2"))
    append(sonnet / "intents.jsonl", {"request": "r5", "kind": "batch", "ids": ["P0001"], "reserve": 0.4, "at": AT},
           {"request": "r5", "batch_id": "msgbatch_3"}, {"request": "r5", "settled": "results"})
    append(sonnet / "log.jsonl", entry("P0001", 1, 0.25, "r5"))
    # pilot-deepseek: q1 is settled by the log entry that names it, q2 by its status; q3 got no response.
    append(flash / "intents.jsonl",
           *({"request": q, "kind": "request", "ids": ["P0001"], "try": 1, "reserve": 0.01, "at": AT} for q in ("q3", "q2", "q1")),
           {"request": "q2", "settled": "http 500"})
    append(flash / "log.jsonl", entry("P0001", 1, 0.002, "q1"))

    assert jobs.job_spent("pilot-haiku") == pytest.approx(0.19 + 0.3 + 0.2)
    assert jobs.ledger("pilot-haiku") == pytest.approx({"logged": 0.19, "held": 0.5, "unsettled": 2, "spent": 0.69})
    assert jobs.job_spent("pilot-sonnet") == pytest.approx(0.25)
    assert jobs.job_spent("pilot-deepseek") == pytest.approx(0.012)
    assert jobs.job_spent("vote-haiku") == 0
    assert budget.line_spent(3) == pytest.approx(0.94) and budget.remaining(3) == pytest.approx(4.06)
    assert budget.line_spent(2) == pytest.approx(0.012) and budget.line_spent(5) == 0 and budget.line_spent(1) == 0
    with pytest.raises(ValueError, match="no budget line 9"):
        budget.line_spent(9)


def test_budget_for_never_passes_what_the_line_has_left():
    job = make("pilot-haiku", 3, "anthropic", HAIKU)
    append(job / "log.jsonl", entry("P0001", 1, 4.2, "r1"))
    assert budget.budget_for(3, 2.0) == pytest.approx(0.8)
    assert budget.budget_for(3, 0.5) == 0.5
    # An unsettled reserve counts: with $0.0005 left, nothing can be sent.
    append(job / "intents.jsonl", {"request": "r2", "kind": "batch", "ids": ["P0002"], "reserve": 0.7995, "at": AT})
    with pytest.raises(budget.OverBudget, match="line 3"):
        budget.budget_for(3, 2.0)
    # And at $0.
    spent = make("vote-haiku", 5, "anthropic", HAIKU)
    append(spent / "log.jsonl", entry("P0001", 1, 5.0, "r3"))
    with pytest.raises(budget.OverBudget, match="line 5"):
        budget.budget_for(5, 1.0)
    assert budget.budget_for(6, 25.0) == 10
    for asked in (float("nan"), -1.0, float("inf")):
        with pytest.raises(ValueError, match="budget"):
            budget.budget_for(6, asked)


def test_a_second_run_on_a_busy_line_is_refused():
    make("pilot-deepseek", 2)
    make("vote-deepseek", 2)
    lock = store.data_dir() / "v3" / "locks" / "line-2.lock"
    refused = []
    answer = deepseek([])

    def post(body, key, timeout=900):
        with pytest.raises(budget.LineBusy) as busy:
            run_deepseek("vote-deepseek", deepseek([]))
        refused.append(str(busy.value))
        return answer(body, key, timeout)

    out = run_deepseek("pilot-deepseek", post)
    assert out["unfinished"] == [] and len(refused) == 2 and all(str(lock) in message for message in refused)
    assert not lock.exists()                            # released at the end of the run
    # A lock left behind by a run that crashed blocks the line until its file is deleted, which the message says.
    lock.write_text("")
    with pytest.raises(budget.LineBusy, match="delete"):
        run_deepseek("vote-deepseek", deepseek([]))
    lock.unlink()
    assert run_deepseek("vote-deepseek", deepseek([]))["unfinished"] == []
    # Another line's lock does not block this one, and line_lock releases its line when the block raises.
    with budget.line_lock(3):
        assert run_deepseek("vote-deepseek", deepseek([]))["unfinished"] == []
        with pytest.raises(budget.LineBusy):
            with budget.line_lock(3):
                pass
    with pytest.raises(RuntimeError):
        with budget.line_lock(4):
            raise RuntimeError("the run failed")
    assert not (store.data_dir() / "v3" / "locks" / "line-4.lock").exists()
    with pytest.raises(ValueError, match="no budget line 0"):
        with budget.line_lock(0):
            pass


def test_a_job_on_another_accounts_line_or_with_other_pastes_is_refused():
    with pytest.raises(ValueError, match="line 2 is deepseek's"):
        make("vote-haiku", 2, "anthropic", HAIKU)
    with pytest.raises(ValueError, match="line 5 is anthropic's"):
        make("vote-deepseek", 5)
    assert not jobs.jobs_root().exists() or jobs.job_names() == []
    folder = make("vote-haiku", 5, "anthropic", HAIKU)
    assert folder == jobs.jobs_root() / "vote-haiku" and jobs.jobs_root() == store.data_dir() / "v3" / "jobs"
    assert make("vote-haiku", 5, "anthropic", HAIKU) == folder              # the same job again changes nothing
    other_text = pastes(2)
    other_text[1]["paste"] += " and more"
    same = {"line": 5, "provider": "anthropic", "model": HAIKU, "kind": "label", "template": LABEL_TEMPLATE, "pastes": pastes(2)}
    for changes, word in (({"line": 4}, "line"), ({"model": SONNET}, "model"), ({"template": "label-batch-prompt.txt"}, "template"),
                          ({"pastes": pastes(3)}, "pastes"), ({"pastes": other_text}, "pastes"),
                          ({"provider": "deepseek", "line": 2, "model": "deepseek-flash"}, "line")):
        with pytest.raises(ValueError, match=word):
            jobs.create_job("vote-haiku", **{**same, **changes})
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    assert set(job) == {"job", "line", "provider", "model", "kind", "template", "template_sha256", "created_at"}
    assert (job["job"], job["line"], job["provider"], job["model"], job["kind"], job["template"]) == \
        ("vote-haiku", 5, "anthropic", HAIKU, "label", LABEL_TEMPLATE)
    assert job["template_sha256"] == taxonomy.PINNED[LABEL_TEMPLATE]
    assert json.loads((folder / "pastes.json").read_text(encoding="utf-8")) == pastes(2)
    assert jobs.read_job("vote-haiku") == {**job, "pastes": pastes(2)}
    assert jobs.job_names() == ["vote-haiku"]
    # What a job folder cannot hold.
    for name, changes, word in (("../vote", {}, "job name"), ("gen-train", {"template": "nope.txt"}, "pin"),
                                ("gen-train", {"model": "claude-haiku-9"}, "model"),
                                ("gen-train", {"provider": "openai"}, "provider"),
                                ("gen-train", {"kind": "chat"}, "kind"),
                                ("gen-train", {"pastes": []}, "no pastes"),
                                ("gen-train", {"pastes": pastes(1) + pastes(1)}, "twice"),
                                ("gen-train", {"pastes": pastes(1, kind="gen")}, "kind"),
                                ("gen-train", {"pastes": [{**pastes(1)[0], "id": "P 1"}]}, "paste id"),
                                ("gen-train", {"pastes": [{**pastes(1)[0], "item_ids": []}]}, "item_ids")):
        with pytest.raises(ValueError, match=word):
            make(name, 1, **changes)
    assert jobs.job_names() == ["vote-haiku"]
    with pytest.raises(ValueError, match="no job"):
        jobs.read_job("vote-sonnet")


def test_a_deepseek_job_refuses_peak_hours_unless_told():
    folder = make("pilot-deepseek", 2)
    calls = []
    with pytest.raises(jobs.PeakHours, match="peak"):
        run_deepseek("pilot-deepseek", deepseek(calls), now=lambda: PEAK)
    assert calls == [] and not (folder / "intents.jsonl").exists()
    assert not (store.data_dir() / "v3" / "locks" / "line-2.lock").exists()
    out = run_deepseek("pilot-deepseek", deepseek(calls), now=lambda: PEAK, peak_ok=True)
    assert calls == ["P0001", "P0002"] and out["unfinished"] == []
    # At peak, DeepSeek charges twice the off-peak price, and the log says so.
    log = api_run.read_log(folder / "log.jsonl")
    usage = log["P0001"][0]["usage"]
    assert log["P0001"][0]["cost"] == pytest.approx(api_run.cost(usage, PEAK)) == pytest.approx(2 * api_run.cost(usage, OFF_PEAK))


def test_a_deepseek_run_keeps_its_ledger_in_the_job_folder():
    folder = make("pilot-deepseek", 2, n=3)
    calls = []
    timeouts = {"P0002": [api_run.ApiError(None, "timed out", fatal=False) for _ in range(api_run.ATTEMPTS)]}
    out = run_deepseek("pilot-deepseek", deepseek(calls, fail=timeouts), only=["P0001", "P0002"])
    assert calls == ["P0001"] + ["P0002"] * api_run.ATTEMPTS
    assert out["unfinished"] == ["P0002"] and out["failed"] == [] and out["line"] == 2
    spent = api_run.cost({"prompt_tokens": 100, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 100,
                          "completion_tokens": 10}, OFF_PEAK)
    assert out["cost"] == pytest.approx(spent)
    # Each attempt that timed out stays counted at its reserve, in the ledger and on the line.
    paste = jobs.read_job("pilot-deepseek")["pastes"][1]["paste"]
    reserve = api_run.cost({"prompt_cache_miss_tokens": len(paste.encode("utf-8")) + 64, "completion_tokens": 4096}, OFF_PEAK)
    held = api_run.ATTEMPTS * reserve
    assert jobs.ledger("pilot-deepseek") == pytest.approx({"logged": spent, "held": held, "unsettled": api_run.ATTEMPTS,
                                                         "spent": spent + held})
    assert out["line_spent"] == pytest.approx(spent + held) and out["line_left"] == pytest.approx(10 - spent - held)
    assert sorted(path.name for path in folder.iterdir()) == ["P0001.1.txt", "intents.jsonl", "job.json", "log.jsonl", "pastes.json"]
    with pytest.raises(ValueError, match="P0009 is not a paste of job pilot-deepseek"):
        run_deepseek("pilot-deepseek", deepseek(calls), only=["P0009"])
    # A failed paste: two tries, neither stored whole.
    def wrong(body, key, timeout=900):
        answer = deepseek(calls)(body, key, timeout)
        answer["choices"][0]["message"]["content"] = "not it"
        return answer

    out = run_deepseek("pilot-deepseek", wrong, only=["P0003"])
    assert out["failed"] == ["P0003"] and out["unfinished"] == []


def test_an_empty_only_is_refused_rather_than_read_as_every_paste():
    make("pilot-deepseek", 2)
    calls = []
    with pytest.raises(ValueError, match="names no paste"):
        run_deepseek("pilot-deepseek", deepseek(calls), only=[])
    assert calls == [] and not (store.data_dir() / "v3" / "locks" / "line-2.lock").exists()


def test_line_lock_removes_only_its_own_file():
    path = store.data_dir() / "v3" / "locks" / "line-3.lock"
    with budget.line_lock(3) as held:
        assert held == path and path.exists()
        # A person deleted this run's lock (thinking it crashed) and another run took the line: that run's file is
        # written beside, then moved over, so it is a file of its own.
        other = path.with_name("other-run.tmp")
        other.write_text("another run\n", encoding="utf-8")
        other.replace(path)
    assert path.read_text(encoding="utf-8") == "another run\n"     # this run left the other run's lock alone
    path.unlink()
    with budget.line_lock(3):
        pass
    assert not path.exists()


def test_a_paid_run_says_where_its_key_came_from_and_never_the_key(monkeypatch, capsys):
    make("pilot-deepseek", 2)
    secret = "sk-deepseek-from-the-env-0123456789"
    keys = []

    def post(body, key, timeout=900):
        keys.append(key)
        return deepseek([])(body, key, timeout)

    monkeypatch.setenv("DEEPSEEK_API_KEY", secret)
    jobs.run_job("pilot-deepseek", 1.0, check, post=post, now=lambda: OFF_PEAK, sleep=lambda s: None, workers=1, only=["P0001"])
    out = capsys.readouterr().out
    assert "DeepSeek key: from $DEEPSEEK_API_KEY" in out and secret not in out and keys == [secret]
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    from_keychain = "sk-deepseek-from-the-keychain-9876543210"
    monkeypatch.setattr(api_run.subprocess, "run", lambda args, **kwargs: type("Done", (), {"returncode": 0, "stdout": from_keychain + "\n"})())
    jobs.run_job("pilot-deepseek", 1.0, check, post=post, now=lambda: OFF_PEAK, sleep=lambda s: None, workers=1, only=["P0002"])
    captured = capsys.readouterr()
    assert "DeepSeek key: from the Keychain" in captured.out and keys == [secret, from_keychain]
    assert from_keychain not in captured.out + captured.err
    run_deepseek("pilot-deepseek", deepseek([]))
    assert "DeepSeek key: passed in by the caller" in capsys.readouterr().out


def test_best_text_is_the_try_the_check_stores_the_most_of():
    folder = make("vote-haiku", 5, "anthropic", HAIKU, n=3)

    def count_rows(paste, text):
        rows = text.count("row")
        return rows == 2, "" if rows == 2 else "rows missing", rows if rows else -1

    for n, text in enumerate(("one row", "row and row", ""), 1):
        (folder / f"P0001.{n}.txt").write_text(text, encoding="utf-8")
        append(folder / "log.jsonl", entry("P0001", n, 0.0, f"r{n}", ok=n == 2))
    (folder / "P0002.1.txt").write_text("nothing usable", encoding="utf-8")
    append(folder / "log.jsonl", entry("P0002", 1, 0.0, "r9", ok=False))
    assert jobs.best_text("vote-haiku", "P0001", count_rows) == "row and row"
    assert jobs.best_text("vote-haiku", "P0002", count_rows) is None          # no try with anything usable
    assert jobs.best_text("vote-haiku", "P0003", count_rows) is None          # no try yet
    # A try a person logged by hand (a billed request whose result never came) has no reply file: it holds no text.
    append(folder / "log.jsonl", {**entry("P0003", 1, 0.01, "r8", ok=False), "why": "billed, no result"})
    assert jobs.best_text("vote-haiku", "P0003", count_rows) is None
    with pytest.raises(ValueError, match="P0004 is not a paste of job vote-haiku"):
        jobs.best_text("vote-haiku", "P0004", count_rows)


def test_v3_spend_prints_each_line_then_each_job_and_writes_spend_json(capsys):
    haiku = make("pilot-haiku", 3, "anthropic", HAIKU)
    append(haiku / "log.jsonl", entry("P0001", 1, 0.25, "r1"))
    append(haiku / "intents.jsonl", {"request": "r1", "kind": "batch", "ids": ["P0001"], "reserve": 0.5, "at": AT},
           {"request": "r1", "batch_id": "msgbatch_1"}, {"request": "r1", "settled": "results"},
           {"request": "r2", "kind": "batch", "ids": ["P0002"], "reserve": 0.125, "at": AT})
    make("gen-train", 1)
    assert cli.main(["v3-spend"]) == 0
    out = capsys.readouterr().out
    assert "  3  anthropic  pilot, 300 messages, three models: cap $5.00, spent $0.3750, left $4.6250" in out
    assert "  1  deepseek  synthetic training chats: cap $5.00, spent $0.0000, left $5.0000" in out
    assert "  all lines: cap $50.00, spent $0.3750, left $49.6250" in out
    assert "  pilot-haiku (line 3, claude-haiku-5-5): $0.3750, of which $0.1250 is held for 1 unsettled request" in out
    assert "  gen-train (line 1, deepseek-flash): $0.0000" in out
    path = store.reports_dir() / "v3" / "spend.json"
    assert not path.exists()
    assert cli.main(["v3-spend", "--write"]) == 0
    assert str(path) in capsys.readouterr().out
    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["lines"]["3"] == {**DESIGN_TABLE["3"], "spent": 0.375, "held": 0.125, "left": 4.625}
    assert record["lines"]["8"] == {**DESIGN_TABLE["8"], "spent": 0.0, "held": 0.0, "left": 5.0}
    assert record["jobs"]["pilot-haiku"] == {"line": 3, "provider": "anthropic", "model": HAIKU, "spent": 0.375,
                                             "held": 0.125, "unsettled": 1}
    assert record["total"] == {"cap": 50, "spent": 0.375, "held": 0.125, "left": 49.625}
    # v3's errors print as one line, like the paste loop's.
    assert set(v3_cli.ERRORS) <= set(cli.LOOP_ERRORS)
    assert {budget.LineBusy, budget.OverBudget, jobs.PeakHours, anthropic_run.ApiError, anthropic_run.IncompleteBatch,
            anthropic_run.OpenCreate} <= set(v3_cli.ERRORS)
