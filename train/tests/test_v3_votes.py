# test_v3_votes.py: v3's label jobs (v3/votes.py): the order of the items and their pastes, the reply check, collect,
# the votes by job and prompt, the decider's items, and the v3-vote and v3-status commands. conftest.py points
# CHATCLS_DATA at a temporary folder. DeepSeek and Anthropic are test_api_run.py's FakeApi and test_v3_anthropic_run.py's
# FakeClient, and tries on disk are written as the runners leave them by test_v3_cells.py's log_try; no test reaches the
# network or the Keychain.
import json
import random
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from chatcls import api_run, cli, store, taxonomy as t
from chatcls.items import render_item
from chatcls.label_batches import build_label_batch
from chatcls.v3 import anthropic_run, budget, jobs, pools, votes
from chatcls.v3.labels import LABEL_TEMPLATE, MAIN_LABELS, Consensus, Vote, consensus
from helpers import v3_query, v3_synthetic, v3_wildchat
from test_api_run import FakeApi
from test_v3_anthropic_run import FakeClient
from test_v3_cells import log_try

OFF_PEAK = datetime(2026, 12, 1, 15, 35, tzinfo=timezone.utc)    # test_v3_budget.py's: a Tuesday, 15:35 UTC
TEMPLATE = t.load_prompt(LABEL_TEMPLATE)
HAIKU, SONNET = "claude-haiku-5-5", "claude-sonnet-5-5"
PARTS = ("test", "dev", "train")


@pytest.fixture(autouse=True)
def _no_keychain_or_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the Keychain, the network or a real API client")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(anthropic_run.subprocess, "run", refuse)
    monkeypatch.setattr(api_run.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(anthropic_run, "make_client", refuse)


def part(item):
    """Where ordered puts an item: test, dev or train."""
    return "test" if item.meta["pool"] in pools.TEST_POOLS else "dev" if pools.is_dev(item) else "train"


def six_pools(wildchat=(6, 12), queries=(2, 4), cells=(2, 3)):
    """Freeze v3's six pools, small: (test, train) WildChat messages of a user each, queries of each search source and
    synthetic cells of four versions each. Returns pools.read's items, test pools first."""
    sources = ("nq", "msmarco", "orcas")
    made = {
        pools.WILDCHAT_TEST: [v3_wildchat(k) for k in range(wildchat[0])],
        pools.SEARCH_TEST: [v3_query(source, k) for source in sources for k in range(queries[0])],
        pools.SYNTHETIC_TEST: [v3_synthetic(f"v3te{k:05d}", name) for k in range(1, cells[0] + 1) for name in t.PLATFORMS],
        pools.WILDCHAT_TRAIN: [v3_wildchat(k) for k in range(wildchat[0], sum(wildchat))],
        pools.SEARCH_TRAIN: [v3_query(source, k) for source in sources for k in range(queries[0], sum(queries))],
        pools.SYNTHETIC_TRAIN: [v3_synthetic(f"v3tr{k:05d}", name) for k in range(1, cells[1] + 1) for name in t.PLATFORMS],
    }
    for name, items in made.items():
        store.freeze_pool(name, items)
    return pools.read([*pools.TEST_POOLS, *pools.TRAIN_POOLS])


def row(n, label):
    main, commercial = label
    return f"{n},{main},{'yes' if commercial else 'no'}"


def reply(paste, labels, skip=(), rows=None):
    """A labeller's reply to a label paste, as the prompt asks for it: in a code block, BATCH, a row n,main,commercial
    for each item with labels[item id] = (main, commercial) except those in skip, and END with the paste's count. rows,
    when given, are the rows instead."""
    if rows is None:
        rows = [row(n, labels[item_id]) for n, item_id in enumerate(paste["item_ids"], 1) if item_id not in skip]
    return "\n".join(["```", f"BATCH,{paste['id']}", *rows, f"END,{len(paste['item_ids'])}", "```"]) + "\n"


def fake_runs(monkeypatch, labels):
    """jobs.run_job, the real one, with each provider faked: FakeApi for DeepSeek and FakeClient for Anthropic, each
    answering every paste of the job with its labeller's labels, labels[labeller][item id]. Returns the calls, as
    (name, budget, check, keyword arguments)."""
    real, calls = jobs.run_job, []

    def run_job(name, budget_, check, **kwargs):
        calls.append((name, budget_, check, kwargs))
        job = jobs.read_job(name)
        labeller = next(who for who, (_, model) in votes.MODELS.items() if model == job["model"])
        replies = {paste["id"]: [reply(paste, labels[labeller])] for paste in job["pastes"]}
        if job["provider"] == "deepseek":
            return real(name, budget_, check, post=FakeApi(replies), key="sk-test", now=lambda: OFF_PEAK,
                        sleep=lambda seconds: None, workers=1, **kwargs)
        return real(name, budget_, check, client=FakeClient(replies), now=lambda: OFF_PEAK, sleep=lambda seconds: None,
                    **kwargs)

    monkeypatch.setattr(jobs, "run_job", run_job)
    return calls


def log_whole(name, labels, model="deepseek-flash"):
    """A whole first try for every paste of the job, labelled as labels says."""
    for paste in jobs.read_job(name)["pastes"]:
        log_try(jobs.jobs_root() / name, paste["id"], 1, reply(paste, labels), True, model)


def finished_votes(items, label=("fact_lookup", False)):
    """vote-deepseek and vote-haiku over items (pools.read's), made and answered whole with label on every message, so
    the two agree and no message needs the decider: the label jobs finished, as v3-train, v3-bench, v3-pick and v3-eval
    need them (votes.check_finished). Returns items."""
    labels = {item.item_id: label for item in items}
    for voter in ("deepseek", "haiku"):
        name = votes.make_job(votes.VOTE_JOBS[voter], items, voter=voter, line=votes.VOTE_LINES[voter])
        log_whole(name, labels, votes.MODELS[voter][1])
    return items


def drop_tries(name, paste_ids):
    """The job's log without the tries of paste_ids, as if those pastes were never sent."""
    log = jobs.jobs_root() / name / "log.jsonl"
    kept = [line for line in log.read_text(encoding="utf-8").splitlines() if json.loads(line)["id"] not in paste_ids]
    log.write_text("".join(line + "\n" for line in kept), encoding="utf-8")


def open_batch(name, request="r-out"):
    """A batch of the job's out: its intent written, its results not all logged, so nothing settles it."""
    with (jobs.jobs_root() / name / "intents.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"request": request, "kind": "batch", "ids": ["P0001"], "reserve": 0.25,
                            "at": "2026-12-03T10:00:00+00:00"}) + "\n")


def settle(name, request="r-out"):
    """The batch open_batch left out, collected."""
    with (jobs.jobs_root() / name / "intents.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"request": request, "settled": "results"}) + "\n")


# The order and the pastes

def test_ordered_puts_test_then_dev_then_train_each_in_a_seeded_shuffle():
    items = six_pools(wildchat=(10, 40), queries=(3, 10), cells=(3, 8))
    out = votes.ordered(items)
    assert sorted(item.item_id for item in out) == sorted(item.item_id for item in items)
    parts = [part(item) for item in out]
    assert parts == sorted(parts, key=PARTS.index) and set(parts) == set(PARTS)
    # Each part is its items sorted by id, then shuffled with PASTE_SEED: the same items in any order give the same
    # order, and it is neither the pools' order nor the ids'.
    for name in PARTS:
        expected = sorted((item for item in items if part(item) == name), key=lambda item: item.item_id)
        random.Random(votes.PASTE_SEED).shuffle(expected)
        assert [item for item in out if part(item) == name] == expected
    shuffled = list(items)
    random.Random(1).shuffle(shuffled)
    assert votes.ordered(shuffled) == out and votes.PASTE_SEED == 20261203
    tests = [item for item in out if part(item) == "test"]
    assert tests != [item for item in items if part(item) == "test"] and tests != sorted(tests, key=lambda i: i.item_id)


def test_ordered_refuses_an_item_whose_part_cannot_be_told():
    items = six_pools()
    loose = v3_wildchat(999)                       # not read with pools.read, so it names no pool
    for item in (loose, replace(loose, meta=None), replace(loose, meta={**loose.meta, "pool": "real-test"})):
        with pytest.raises(ValueError, match="wc-h999-0"):
            votes.ordered(items + [item])
        with pytest.raises(ValueError, match="wc-h999-0"):
            votes.make_pastes([item])
    with pytest.raises(ValueError, match="twice"):
        votes.ordered(items + items[:1])
    with pytest.raises(ValueError):
        votes.make_pastes([])


def test_a_paste_holds_at_most_one_version_of_a_cell():
    # Ten synthetic test cells of four versions, and two WildChat test messages, all in one part. A paste takes the
    # first version of each cell it meets, and a version whose cell is in the paste already waits for the next paste,
    # as v1's _one_per_cell does: so here paste k holds each cell's k-th version, in ordered's order.
    store.freeze_pool(pools.SYNTHETIC_TEST, [v3_synthetic(f"v3te{k:05d}", name) for k in range(1, 11) for name in t.PLATFORMS])
    store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(1), v3_wildchat(2)])
    items = pools.read([pools.SYNTHETIC_TEST, pools.WILDCHAT_TEST])
    pastes = votes.make_pastes(items)
    unit = {item.item_id: pools.unit_of(item) for item in items}
    order = [item.item_id for item in votes.ordered(items)]
    seen, rank = Counter(), {}
    for item_id in order:
        seen[unit[item_id]] += 1
        rank[item_id] = seen[unit[item_id]]
    assert [paste["item_ids"] for paste in pastes] == [[i for i in order if rank[i] == k] for k in (1, 2, 3, 4)]
    assert len(pastes[0]["item_ids"]) == 12                      # the ten cells and the two messages
    assert all(len({unit[i] for i in paste["item_ids"]}) == len(paste["item_ids"]) for paste in pastes)


def test_pastes_keep_the_caps_and_put_test_then_dev_then_train():
    # Long WildChat test messages, so the 60,000-character cap ends their pastes; short training queries, so 40 items end
    # theirs.
    store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(k, text=f"message {k}: " + "words " * 700) for k in range(30)])
    store.freeze_pool(pools.SEARCH_TRAIN, [v3_query(source, k) for source in ("nq", "msmarco", "orcas") for k in range(70)])
    items = pools.read([pools.WILDCHAT_TEST, pools.SEARCH_TRAIN])
    pastes = votes.make_pastes(items)
    assert (votes.MAX_ITEMS, votes.MAX_CHARS) == (40, 60_000)
    assert [paste["id"] for paste in pastes] == [f"P{k:04d}" for k in range(1, len(pastes) + 1)]
    by_id = {item.item_id: item for item in items}
    # With no cells nothing waits: the pastes hold the items in ordered's order, and no paste holds two parts.
    assert [i for paste in pastes for i in paste["item_ids"]] == [item.item_id for item in votes.ordered(items)]
    parts = []
    for paste in pastes:
        assert paste["kind"] == "label" and len({part(by_id[i]) for i in paste["item_ids"]}) == 1
        parts.append(part(by_id[paste["item_ids"][0]]))
        # Each paste is v1's build_label_batch over its items, with the pinned v3 prompt and its id as the batch id.
        assert build_label_batch(paste["id"], [by_id[i] for i in paste["item_ids"]], TEMPLATE) == (paste["paste"],
                                                                                                  paste["item_ids"])
        assert len(paste["item_ids"]) <= 40 and len(paste["paste"]) <= 60_000
        assert f"BATCH ID: {paste['id']}\n" in paste["paste"] and f"BATCH,{paste['id']}\n" in paste["paste"]
    assert parts == sorted(parts, key=PARTS.index) and set(parts) == set(PARTS)
    # Each paste is as full as the caps let it be: its part's next item would break one of them.
    for paste, after in zip(pastes, pastes[1:]):
        if part(by_id[after["item_ids"][0]]) == part(by_id[paste["item_ids"][0]]):
            block = render_item(len(paste["item_ids"]) + 1, by_id[after["item_ids"][0]])
            assert len(paste["item_ids"]) == 40 or len(paste["paste"]) + 2 + len(block) > 60_000
    sizes = {name: [len(paste["item_ids"]) for paste, at in zip(pastes, parts) if at == name] for name in PARTS}
    assert max(sizes["test"]) < 40 and 40 in sizes["train"]
    # The same items in any order give the same pastes.
    assert votes.make_pastes(list(reversed(items))) == pastes


# The check, collect and the votes

def test_check_wants_a_valid_row_for_every_item_and_counts_them():
    paste = {"id": "P0007", "kind": "label", "paste": "unused", "item_ids": ["a", "b", "c", "d", "e"]}
    labels = dict(zip(paste["item_ids"], [("navigational", True), ("fact_lookup", False), ("make_change", False),
                                         ("explanation_advice", True), ("social_other", False)]))
    assert votes.check(paste, reply(paste, labels)) == (True, "", 5)
    assert votes.check(paste, reply(paste, labels, skip={"c"})) == (False, "1 items without a valid row", 4)
    # A number given twice keeps none of its rows: those items count as missing, and the paste goes again.
    shifted = [row(1, labels["a"]), row(2, labels["b"]), row(3, labels["c"]), row(5, labels["d"]), row(5, labels["e"])]
    assert votes.check(paste, reply(paste, labels, rows=shifted)) == (False, "2 items without a valid row", 3)
    for text, words in ((reply(paste, labels).replace("BATCH,P0007", "BATCH,P0008"), "P0008"), ("", "empty"),
                        (reply(paste, labels, skip={"e"}), "rows stop at 4 of 5")):
        ok, why, count = votes.check(paste, text)
        assert (ok, count) == (False, -1) and words in why


def test_a_reply_that_numbers_an_item_twice_is_sent_again():
    # Try 1 gives item 4's row the number 5, then item 5's ("1,2,3,5,5"): check finds two items missing, so run_job
    # sends the paste again, and try 2's votes are the ones kept. (Were try 2 the same, items 4 and 5 would have no
    # haiku vote and go to the decider: test_decider_items_are_the_splits_and_missing_votes_in_order.)
    store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(k) for k in range(5)])
    name = votes.make_job("vote-haiku", pools.read([pools.WILDCHAT_TEST]), voter="haiku", line=5)
    paste = jobs.read_job(name)["pastes"][0]
    labels = {item_id: (MAIN_LABELS[k], k % 2 == 1) for k, item_id in enumerate(paste["item_ids"])}
    shifted = [row(n, labels[paste["item_ids"][k]]) for n, k in ((1, 0), (2, 1), (3, 2), (5, 3), (5, 4))]
    client = FakeClient({"P0001": [reply(paste, labels, rows=shifted), reply(paste, labels)]})
    out = jobs.run_job(name, 1.0, votes.check, client=client, now=lambda: OFF_PEAK, sleep=lambda seconds: None)
    assert (out["unfinished"], out["failed"], len(client.creates)) == ([], [], 2)
    tries = api_run.read_log(jobs.jobs_root() / name / "log.jsonl")["P0001"]
    assert [(entry["try"], entry["ok"], entry["why"]) for entry in tries] == [(1, False, "2 items without a valid row"),
                                                                             (2, True, "")]
    assert votes.collect(name) == [Vote(item_id, "haiku", *labels[item_id]) for item_id in paste["item_ids"]]


def test_collect_takes_each_pastes_best_try(monkeypatch):
    monkeypatch.setattr(votes, "MAX_ITEMS", 4)              # 10 test messages, one part, so three pastes: 4, 4 and 2
    store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(k) for k in range(10)])
    items = pools.read([pools.WILDCHAT_TEST])
    name = votes.make_job("vote-haiku", items, voter="haiku", line=5)
    assert name == "vote-haiku"
    job = jobs.read_job(name)
    assert (job["line"], job["provider"], job["model"], job["kind"], job["template"], job["template_sha256"]) == (
        5, "anthropic", HAIKU, "label", LABEL_TEMPLATE, t.PINNED[LABEL_TEMPLATE])
    assert [len(paste["item_ids"]) for paste in job["pastes"]] == [4, 4, 2]
    p1, p2, p3 = job["pastes"]
    labels = {item.item_id: (MAIN_LABELS[k % 5], k % 2 == 0) for k, item in enumerate(items)}
    folder = jobs.jobs_root() / name
    dated = "claude-haiku-5-5-20261001"
    # P0001: try 1 leaves its second item out, try 2 is whole. P0002: try 1 answers another batch, try 2 leaves its third
    # item out, so try 2 is its best. P0003 is not sent yet.
    log_try(folder, "P0001", 1, reply(p1, labels, skip={p1["item_ids"][1]}), False, HAIKU)
    log_try(folder, "P0001", 2, reply(p1, labels), True, dated)
    log_try(folder, "P0002", 1, reply(p2, labels).replace("BATCH,P0002", "BATCH,P0003"), False, HAIKU)
    log_try(folder, "P0002", 2, reply(p2, labels, skip={p2["item_ids"][2]}), False, HAIKU)
    found = votes.collect(name)
    kept = p1["item_ids"] + [item_id for item_id in p2["item_ids"] if item_id != p2["item_ids"][2]]
    assert found == [Vote(item_id, "haiku", *labels[item_id]) for item_id in kept]
    results = folder / "results.jsonl"
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").split("\n") if line]
    first = p1["item_ids"][0]
    assert rows[0] == {"item_id": first, "voter": "haiku", "main": labels[first][0], "commercial": labels[first][1],
                       "paste": "P0001", "try": 2, "model": dated}
    assert [(r["item_id"], r["paste"], r["try"], r["model"]) for r in rows] == (
        [(item_id, "P0001", 2, dated) for item_id in p1["item_ids"]] + [(item_id, "P0002", 2, HAIKU) for item_id in kept[4:]])
    # Collecting again with no new reply changes nothing, not even the file's time; a reply that comes later is taken.
    before, stamp = results.read_bytes(), results.stat().st_mtime_ns
    assert votes.collect(name) == found and results.read_bytes() == before and results.stat().st_mtime_ns == stamp
    log_try(folder, "P0003", 1, reply(p3, labels), True, HAIKU)
    assert votes.collect(name) == found + [Vote(item_id, "haiku", *labels[item_id]) for item_id in p3["item_ids"]]


def test_a_flag_read_from_a_table_is_cast_to_bool():
    # results.jsonl read with pandas gives each flag as a numpy bool, which consensus refuses (labels._by_voter). as_vote
    # casts it to bool, and refuses anything but True or False, since bool("no") is True.
    store.freeze_pool(pools.WILDCHAT_TRAIN, [v3_wildchat(k) for k in range(3)])
    items = pools.read([pools.WILDCHAT_TRAIN])
    name = votes.make_job("vote-deepseek", items, voter="deepseek", line=2)
    log_whole(name, {item.item_id: ("fact_lookup", k == 1) for k, item in enumerate(items)})
    found = votes.collect(name)
    table = pd.read_json(jobs.jobs_root() / name / "results.jsonl", lines=True)
    rows = [table.iloc[k] for k in range(len(table))]
    assert all(isinstance(r["commercial"], np.bool_) for r in rows)
    with pytest.raises(ValueError, match="commercial flag"):
        consensus([Vote(rows[0]["item_id"], rows[0]["voter"], rows[0]["main"], rows[0]["commercial"])])
    cast = [votes.as_vote(r) for r in rows]
    assert cast == found and all(type(vote.commercial) is bool for vote in cast)
    assert [consensus([vote]).commercial_share for vote in cast] == [float(vote.commercial) for vote in found]
    for bad in ("no", "yes", 1, 0, None, np.int64(1)):
        with pytest.raises(ValueError, match="commercial"):
            votes.as_vote({**rows[0].to_dict(), "commercial": bad})


def test_votes_from_a_job_made_with_another_prompt_are_refused(monkeypatch):
    items = six_pools()
    labels = {item.item_id: ("fact_lookup", False) for item in items}
    names = [votes.VOTE_JOBS["deepseek"], votes.VOTE_JOBS["haiku"]]
    for voter, name in zip(("deepseek", "haiku"), names):
        votes.make_job(name, items, voter=voter, line=votes.VOTE_LINES[voter])
        log_whole(name, labels)
    by_item = votes.votes_of(names)
    assert sorted(by_item) == sorted(item.item_id for item in items) and votes.decider_items(items) == []
    # The prompt is sharpened after the jobs were made: its pin moves, and the jobs' votes are the old prompt's.
    old = t.PINNED[LABEL_TEMPLATE]
    monkeypatch.setitem(t.PINNED, LABEL_TEMPLATE, "0" * 64)
    for read in (lambda: votes.votes_of(names), lambda: votes.voted(items), lambda: votes.decider_items(items)):
        with pytest.raises(ValueError, match=f"vote-deepseek was made with v3-label-prompt.txt at sha256 {old}"):
            read()
    # The pilot report reads each round's jobs as they were made.
    assert votes.votes_of(names, current_prompt_only=False) == by_item


def test_votes_of_and_judge_keep_votes_and_checks_apart():
    store.freeze_pool(pools.WILDCHAT_TRAIN, [v3_wildchat(k) for k in range(3)])
    items = pools.read([pools.WILDCHAT_TRAIN])
    labels = {item.item_id: ("make_change", True) for item in items}
    for name, labeller, line in (("pilot-deepseek", "deepseek", 2), ("vote-deepseek", "deepseek", 2),
                                 ("check1-opus", "opus", 7)):
        votes.make_job(name, items, voter=labeller, line=line)
        log_whole(name, labels)
    assert jobs.read_job("check1-opus", pastes=False)["model"] == "claude-opus-5-5"
    assert votes.judge("check1-opus") == {item.item_id: Vote(item.item_id, "opus", "make_change", True) for item in items}
    # Opus's labels are a check, never a vote; a vote job is no check; one voter's two jobs would give an item two votes.
    with pytest.raises(ValueError, match="check1-opus"):
        votes.votes_of(["check1-opus"])
    with pytest.raises(ValueError, match="pilot-deepseek"):
        votes.judge("pilot-deepseek")
    with pytest.raises(ValueError, match="two votes by deepseek"):
        votes.votes_of(["pilot-deepseek", "vote-deepseek"])
    with pytest.raises(ValueError, match="more than once"):
        votes.votes_of(["pilot-deepseek", "pilot-deepseek"])
    jobs.create_job("gen-train", line=1, provider="deepseek", model="deepseek-flash", kind="gen",
                    template="v3-generate-prompt.txt",
                    pastes=[{"id": "P0001", "kind": "gen", "paste": "x", "cells": [{"cell_id": "v3tr00001"}]}])
    with pytest.raises(ValueError, match="gen-train"):
        votes.votes_of(["gen-train"])
    with pytest.raises(ValueError, match="gpt"):
        votes.make_job("pilot-gpt", items, voter="gpt", line=3)
    # A job is never made again with other items.
    with pytest.raises(ValueError, match="never rewritten"):
        votes.make_job("pilot-deepseek", items[:2], voter="deepseek", line=2)
    assert votes.make_job("pilot-deepseek", list(reversed(items)), voter="deepseek", line=2) == "pilot-deepseek"


def test_decider_items_are_the_splits_and_missing_votes_in_order(monkeypatch):
    monkeypatch.setattr(votes, "MAX_ITEMS", 5)
    items = six_pools(wildchat=(8, 16), queries=(2, 4), cells=(2, 3))
    with pytest.raises(ValueError, match="vote-deepseek"):
        votes.decider_items(items)                         # no vote job yet
    for voter in ("deepseek", "haiku"):
        votes.make_job(votes.VOTE_JOBS[voter], items, voter=voter, line=votes.VOTE_LINES[voter])
    pastes = jobs.read_job("vote-deepseek")["pastes"]
    assert jobs.read_job("vote-haiku")["pastes"] == pastes            # both voters see the same pastes
    with pytest.raises(ValueError, match="vote-haiku is haiku's, not deepseek's"):
        votes.needing_decider(items, "vote-haiku", "vote-deepseek")   # each job in the other's place
    full = [paste for paste in pastes[:-1] if len(paste["item_ids"]) == 5]
    agreed = {item.item_id: ("fact_lookup", False) for item in items}
    deepseek, haiku = dict(agreed), dict(agreed)
    # A split on the main label and one on the flag. Deepseek leaves an item out of both its tries; haiku's two tries
    # of another paste give its fourth item's row the number 5 and then the fifth item's ("1,2,3,5,5"), so neither
    # gets haiku's vote; and haiku's last paste never comes back.
    main_split, flag_split, left_out = full[0]["item_ids"][1], full[1]["item_ids"][2], full[2]["item_ids"][1]
    haiku[main_split], haiku[flag_split] = ("explanation_advice", False), ("fact_lookup", True)
    shifted = full[3]
    twice = [row(n, haiku[shifted["item_ids"][k]]) for n, k in ((1, 0), (2, 1), (3, 2), (5, 3), (5, 4))]
    unanswered = pastes[-1]
    ds, hk = (jobs.jobs_root() / votes.VOTE_JOBS[voter] for voter in ("deepseek", "haiku"))
    for paste in pastes:
        if paste is full[2]:
            for n in (1, 2):
                log_try(ds, paste["id"], n, reply(paste, deepseek, skip={left_out}), False)
        else:
            log_try(ds, paste["id"], 1, reply(paste, deepseek), True)
        if paste is shifted:
            for n in (1, 2):
                log_try(hk, paste["id"], n, reply(paste, haiku, rows=twice), False, HAIKU)
        elif paste is not unanswered:
            log_try(hk, paste["id"], 1, reply(paste, haiku), True, HAIKU)
    wanted = {main_split, flag_split, left_out, *shifted["item_ids"][3:], *unanswered["item_ids"]}
    deciders = votes.decider_items(items)
    assert deciders == [item for item in votes.ordered(items) if item.item_id in wanted]
    assert votes.decider_items(list(reversed(items))) == deciders
    # Sonnet's votes do not change which items need it: they decide them.
    sonnet = {item.item_id: ("navigational", True) for item in deciders}
    name = votes.make_job(votes.VOTE_JOBS["sonnet"], deciders, voter="sonnet", line=votes.VOTE_LINES["sonnet"])
    log_whole(name, sonnet, SONNET)
    assert votes.decider_items(items) == deciders
    decided = votes.voted(items)
    assert set(decided) == {item.item_id for item in items}
    assert decided[main_split] == Consensus("navigational", False, (0, 0, 1 / 3, 1 / 3, 1 / 3), 1 / 3,
                                            ("deepseek", "haiku", "sonnet"))
    assert decided[flag_split] == Consensus("fact_lookup", True, (0, 0, 1 / 3, 2 / 3, 0), 2 / 3,
                                            ("deepseek", "haiku", "sonnet"))
    assert decided[left_out] == Consensus("navigational", True, (0, 0, 0.5, 0.5, 0), 0.5, ("haiku", "sonnet"))
    assert decided[shifted["item_ids"][3]].voters == ("deepseek", "sonnet")
    assert all(decided[item_id] == Consensus("fact_lookup", False, (0, 0, 0, 1.0, 0), 0.0, ("deepseek", "haiku"))
               for item_id in agreed if item_id not in wanted)


# Run 3's guard: the labels it reads are finished

def test_the_labels_are_unfinished_until_both_voters_are_made_and_the_decider_when_it_is_needed():
    items = six_pools()
    with pytest.raises(ValueError) as refused:
        votes.check_finished("v3-pick")
    assert str(refused.value) == (
        "v3-pick needs finished labels: job vote-deepseek is not made: run ./bin/paste v3-vote --voter deepseek --budget "
        "USD; job vote-haiku is not made: run ./bin/paste v3-vote --voter haiku --budget USD")
    # Both voters finished and agreeing: no message needs the decider, so vote-sonnet need not be made.
    finished_votes(items)
    said = []
    votes.check_finished("v3-pick", say=said.append)
    assert said == []
    # Haiku's second try of one paste splits on its first message: now the decider is needed and not made.
    paste = jobs.read_job("vote-haiku")["pastes"][0]
    split = paste["item_ids"][0]
    labels = {item_id: ("fact_lookup", False) for item_id in paste["item_ids"]} | {split: ("navigational", False)}
    log_try(jobs.jobs_root() / "vote-haiku", paste["id"], 2, reply(paste, labels), True, HAIKU)
    assert [item.item_id for item in votes.decider_items(items)] == [split]
    with pytest.raises(ValueError) as refused:
        votes.check_finished("v3-train")
    assert str(refused.value) == (f"v3-train needs finished labels: job vote-sonnet is not made, and 1 message needs the "
                                  f"decider ({split}): run ./bin/paste v3-vote --voter sonnet --budget USD")
    name = votes.make_job("vote-sonnet", votes.decider_items(items), voter="sonnet", line=6)
    log_whole(name, {split: ("navigational", False)}, SONNET)
    votes.check_finished("v3-train", say=said.append)
    assert said == []
    # v3-eval also reads Opus's check 2, which is not made yet.
    with pytest.raises(ValueError, match="v3-eval needs finished labels: job check2-opus is not made: run ./bin/paste "
                                         "v3-check --set 2 --budget USD$"):
        votes.check_finished("v3-eval", check2=True)


def test_a_dev_paste_unfinished_is_refused_and_a_training_one_is_counted(monkeypatch):
    # Haiku splits from DeepSeek on every message, so Sonnet decides them all, in ordered's pastes: test, then dev, then
    # train. Its line runs dry with a dev paste and the last training paste not sent.
    monkeypatch.setattr(votes, "MAX_ITEMS", 5)
    items = six_pools(wildchat=(6, 30), queries=(2, 6), cells=(2, 4))
    for voter, label in (("deepseek", ("fact_lookup", False)), ("haiku", ("explanation_advice", False))):
        name = votes.make_job(votes.VOTE_JOBS[voter], items, voter=voter, line=votes.VOTE_LINES[voter])
        log_whole(name, {item.item_id: label for item in items}, votes.MODELS[voter][1])
    name = votes.make_job("vote-sonnet", votes.decider_items(items), voter="sonnet", line=6)
    pastes = jobs.read_job(name)["pastes"]
    by_id = {item.item_id: item for item in items}
    parts = [{part(by_id[item_id]) for item_id in paste["item_ids"]} for paste in pastes]
    test_paste = pastes[0]
    dev_paste = pastes[parts.index({"dev"})]
    train_paste = pastes[-1]
    assert (parts[0], parts[-1]) == ({"test"}, {"train"})
    log_whole(name, {item.item_id: ("navigational", True) for item in items}, SONNET)
    drop_tries(name, {dev_paste["id"], train_paste["id"]})
    said = []
    with pytest.raises(ValueError) as refused:
        votes.check_finished("v3-train", say=said.append)
    assert str(refused.value) == (
        f"v3-train needs finished labels: job vote-sonnet has 1 paste not finished that holds test or dev messages "
        f"({dev_paste['id']}): finish it with ./bin/paste v3-vote --voter sonnet --budget USD")
    assert said == []
    # A test paste too: both are named, in the job's order.
    drop_tries(name, {test_paste["id"]})
    with pytest.raises(ValueError, match=f"job vote-sonnet has 2 pastes not finished that hold test or dev messages "
                                         f"\\({test_paste['id']}, {dev_paste['id']}\\): finish them with "):
        votes.check_finished("v3-bench")
    # Both sent: the training paste alone is not finished. Its messages train on the votes they have, so the command
    # goes on, and says how many.
    for paste in (test_paste, dev_paste):
        log_try(jobs.jobs_root() / name, paste["id"], 1, reply(paste, {i: ("navigational", True) for i in by_id}), True,
                SONNET)
    votes.check_finished("v3-train", say=said.append)
    n = len(train_paste["item_ids"])
    assert said == [f"v3-train: 1 label paste not finished, holding only training messages outside dev, which train on "
                    f"the votes they have, as shares: vote-sonnet 1 ({n} message{'' if n == 1 else 's'})."]
    # A batch out is refused whatever its pastes hold: its results may still change the labels.
    open_batch(name)
    with pytest.raises(ValueError) as refused:
        votes.check_finished("v3-pick")
    assert str(refused.value) == (
        "v3-pick needs finished labels: job vote-sonnet has a batch out (its results not all logged) or a create that "
        "may have made one: collect it with ./bin/paste v3-vote --voter sonnet --budget 0, which sends nothing new")
    settle(name)
    votes.check_finished("v3-pick", say=said.append)
    # A message the guard cannot place in a pool (here a training pool left unread) counts as test or dev: refused.
    real = pools.read
    monkeypatch.setattr(pools, "read", lambda names, missing_ok=False: real(
        [name for name in names if name != part_pool(by_id, train_paste)], missing_ok))
    with pytest.raises(ValueError, match=f"has 1 paste not finished that holds test or dev messages "
                                         f"\\({train_paste['id']}\\)"):
        votes.check_finished("v3-train")


def part_pool(by_id, paste):
    """The pool of the paste's first message."""
    return by_id[paste["item_ids"][0]].meta["pool"]


# The commands

def status_line(out, start):
    return next(text.strip() for text in out.splitlines() if text.strip().startswith(start))


def test_v3_vote_sends_every_message_to_both_voters_and_the_splits_to_sonnet(monkeypatch, capsys):
    items = six_pools()
    order = votes.ordered(items)
    deepseek = {item.item_id: ("fact_lookup", False) for item in items}
    haiku = dict(deepseek)
    splits = [order[0].item_id, order[-1].item_id]                   # the first test message and the last training one
    for item_id in splits:
        haiku[item_id] = ("explanation_advice", False)
    sonnet = {item.item_id: ("navigational", True) for item in items}
    calls = fake_runs(monkeypatch, {"deepseek": deepseek, "haiku": haiku, "sonnet": sonnet})
    # Sonnet decides only once both voters are in: refused, and nothing is made or sent.
    assert cli.main(["v3-vote", "--voter", "sonnet", "--budget", "1"]) == 1
    assert "vote-deepseek" in capsys.readouterr().err and calls == [] and jobs.job_names() == []
    assert cli.main(["v3-vote", "--voter", "deepseek", "--budget", "1"]) == 0
    out = capsys.readouterr().out
    assert [call[:3] for call in calls] == [("vote-deepseek", 1.0, votes.check)] and calls[0][3] == {"peak_ok": False}
    job = jobs.read_job("vote-deepseek")
    assert (job["line"], job["model"]) == (2, "deepseek-flash") and job["pastes"] == votes.make_pastes(items)
    sent = [i for paste in job["pastes"] for i in paste["item_ids"]]
    by_id = {item.item_id: item for item in items}
    assert sorted(sent) == sorted(by_id) and [part(by_id[i]) for i in sent] == sorted(
        (part(by_id[i]) for i in sent), key=PARTS.index)
    spent = budget.line_spent(2)
    assert 0 < spent < 0.01
    assert out.count("Line 2 (first vote on every message): cap $10.00, spent ") == 2
    assert "Line 2 (first vote on every message): cap $10.00, spent $0.0000, left $10.0000." in out
    assert f"Line 2 (first vote on every message): cap $10.00, spent ${spent:.4f}, left ${10 - spent:.4f}." in out
    assert f"vote-deepseek: this run spent ${spent:.4f}" in out and f"{len(items)} votes" in out
    # Haiku's job made but not sent (--budget 0): sonnet still waits, and says how to finish it.
    assert cli.main(["v3-vote", "--voter", "haiku", "--budget", "0"]) == 0
    assert cli.main(["v3-vote", "--voter", "sonnet", "--budget", "1"]) == 1
    err = capsys.readouterr().err
    assert "vote-haiku" in err and "./bin/paste v3-vote --voter haiku" in err and "vote-sonnet" not in jobs.job_names()
    assert cli.main(["v3-vote", "--voter", "haiku", "--budget", "1", "--peak-ok"]) == 0
    assert calls[-1][3] == {"peak_ok": True}
    assert jobs.read_job("vote-haiku")["pastes"] == job["pastes"] and jobs.read_job("vote-haiku")["line"] == 5
    assert "Line 5 (second vote on every message (Claude Haiku 5.5)): cap $5.00" in capsys.readouterr().out
    assert cli.main(["v3-vote", "--voter", "sonnet", "--budget", "1"]) == 0
    assert "Line 6 (deciding votes (Claude Sonnet 5.5)): cap $10.00" in capsys.readouterr().out
    decider = jobs.read_job("vote-sonnet")
    assert (decider["line"], decider["model"]) == (6, SONNET)
    assert [i for paste in decider["pastes"] for i in paste["item_ids"]] == splits
    # Split on the main label only: sonnet's label stands, and the voters' agreed flag (no), sonnet's yes a third of it.
    assert votes.voted(items)[splits[0]] == Consensus("navigational", False, (0, 0, 1 / 3, 1 / 3, 1 / 3), 1 / 3,
                                                      ("deepseek", "haiku", "sonnet"))
    # v3-status: per pool its messages, the votes, the splits and what is decided; train pools also their dev part.
    assert cli.main(["v3-status"]) == 0
    out = capsys.readouterr().out
    in_pool = {name: [item for item in items if item.meta["pool"] == name] for name in (*pools.TEST_POOLS, *pools.TRAIN_POOLS)}
    for name, members in in_pool.items():
        n, split = len(members), sum(item.item_id in splits for item in members)
        assert status_line(out, f"{name}:") == (
            f"{name}: {n} messages; votes deepseek {n}, haiku {n}, sonnet {split}; splits {split}; decided {n}, "
            "unresolved 0; refused or missing deepseek 0, haiku 0, sonnet 0; not sent yet deepseek 0, haiku 0, sonnet 0.")
    dev = sum(pools.is_dev(item) for item in in_pool[pools.WILDCHAT_TRAIN])
    assert status_line(out, "of which dev").startswith(
        f"of which dev: {dev} message{'' if dev == 1 else 's'}; votes deepseek {dev}, haiku {dev}, ")


def test_v3_vote_partial_makes_the_decider_from_the_votes_so_far(monkeypatch, capsys):
    # Line 5 ran dry with haiku's last paste unsent, so vote-haiku can never finish. Without --partial the decider waits
    # for it, and says so; --partial makes the decider's job from the votes so far. The unsent paste's messages lack
    # haiku's vote, so they are decider items, after the test and dev splits in ordered's order. The job is fixed from
    # then on: a later run sends what is left of it and never looks at the voters again.
    monkeypatch.setattr(votes, "MAX_ITEMS", 5)
    items = six_pools()
    calls = fake_runs(monkeypatch, {"sonnet": {item.item_id: ("navigational", True) for item in items}})
    assert cli.main(["v3-vote", "--voter", "sonnet", "--budget", "1", "--partial"]) == 1     # both voter jobs must exist
    assert "vote-deepseek is not made yet" in capsys.readouterr().err and jobs.job_names() == []
    order = votes.ordered(items)
    test_split = next(item.item_id for item in order if part(item) == "test")
    dev_split = next(item.item_id for item in order if part(item) == "dev")
    deepseek = {item.item_id: ("fact_lookup", False) for item in items}
    haiku = {**deepseek, test_split: ("explanation_advice", False), dev_split: ("fact_lookup", True)}
    for voter in ("deepseek", "haiku"):
        votes.make_job(votes.VOTE_JOBS[voter], items, voter=voter, line=votes.VOTE_LINES[voter])
    pastes = jobs.read_job("vote-haiku")["pastes"]
    unsent = pastes[-1]
    assert part(next(item for item in items if item.item_id == unsent["item_ids"][0])) == "train"
    log_whole("vote-deepseek", deepseek)
    for paste in pastes[:-1]:
        log_try(jobs.jobs_root() / "vote-haiku", paste["id"], 1, reply(paste, haiku), True, HAIKU)
    assert cli.main(["v3-vote", "--voter", "sonnet", "--budget", "1"]) == 1
    err = capsys.readouterr().err
    assert f"job vote-haiku has 1 paste not finished ({unsent['id']})" in err and "--partial" in err
    assert "vote-sonnet" not in jobs.job_names() and calls == []
    assert cli.main(["v3-vote", "--voter", "haiku", "--budget", "1", "--partial"]) == 1       # the decider's flag only
    assert "--partial goes with --voter sonnet" in capsys.readouterr().err
    assert cli.main(["v3-vote", "--voter", "sonnet", "--budget", "1", "--partial"]) == 0
    out = capsys.readouterr().out
    assert "--partial: vote-deepseek 0 pastes not finished, vote-haiku 1 paste not finished." in out
    assert "vote-sonnet is made from the votes so far and is fixed from now on: votes that come in later are never decided" in out
    decided = [item_id for paste in jobs.read_job("vote-sonnet")["pastes"] for item_id in paste["item_ids"]]
    assert decided == [item.item_id for item in order if item.item_id in {test_split, dev_split, *unsent["item_ids"]}]
    assert decided[:2] == [test_split, dev_split] and set(decided[2:]) == set(unsent["item_ids"])
    assert [call[0] for call in calls] == ["vote-sonnet"] and votes.unfinished("vote-sonnet") == []
    # Later runs send what is left of the fixed job, --partial or not, though vote-haiku is still not finished.
    for flags in ([], ["--partial"]):
        assert cli.main(["v3-vote", "--voter", "sonnet", "--budget", "1", *flags]) == 0
        assert "vote-sonnet is made already, and fixed: this run sends what is left of it." in capsys.readouterr().out
    assert [item_id for paste in jobs.read_job("vote-sonnet")["pastes"] for item_id in paste["item_ids"]] == decided


def test_v3_status_counts_refusals_and_unsent_pastes(monkeypatch, capsys):
    monkeypatch.setattr(votes, "MAX_ITEMS", 5)
    store.freeze_pool(pools.WILDCHAT_TEST, [v3_wildchat(k) for k in range(10)])
    items = pools.read([pools.WILDCHAT_TEST])
    assert cli.main(["v3-status"]) == 0
    out = capsys.readouterr().out
    assert status_line(out, "v3-wildchat-test:").startswith("v3-wildchat-test: 10 messages; votes deepseek 0, haiku 0, "
                                                            "sonnet 0; splits 0; decided 0, unresolved 10;")
    assert status_line(out, "v3-search-test:") == "v3-search-test: not made yet."
    labels = {item.item_id: ("social_other", False) for item in items}
    for voter in ("deepseek", "haiku"):
        votes.make_job(votes.VOTE_JOBS[voter], items, voter=voter, line=votes.VOTE_LINES[voter])
    p1, p2 = jobs.read_job("vote-deepseek")["pastes"]
    # Deepseek's P0001 leaves an item out of both tries (refused or missing); P0002 is not sent. Haiku's are whole.
    for n in (1, 2):
        log_try(jobs.jobs_root() / "vote-deepseek", "P0001", n, reply(p1, labels, skip={p1["item_ids"][2]}), False)
    log_whole("vote-haiku", labels, HAIKU)
    assert cli.main(["v3-status"]) == 0
    assert status_line(capsys.readouterr().out, "v3-wildchat-test:") == (
        "v3-wildchat-test: 10 messages; votes deepseek 4, haiku 10, sonnet 0; splits 0; decided 4, unresolved 6; "
        "refused or missing deepseek 1, haiku 0, sonnet 0; not sent yet deepseek 5, haiku 0, sonnet 0.")
