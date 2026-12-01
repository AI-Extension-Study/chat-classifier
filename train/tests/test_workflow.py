# test_workflow.py  (conftest.py points CHATCLS_DATA at tmp_path; each test writes its own phases file)
import json, subprocess
import pytest
from chatcls import cli, label_batches, store, taxonomy as t, workflow
from chatcls.cells import cell_to_dict
from chatcls.items import Item, Turn
from chatcls.stats import cohen_kappa
from helpers import SMOKE_CELLS, SMOKE_GEN_REPLY, cut_block

REPLY_L0001 = "BATCH,L0001\n1,0,asking,specific_info\n2,1,doing,computer_programming\n3,0,expressing,greetings_and_chitchat\nEND,3"
LABEL_PHASE = {"name": "label-train", "kind": "label", "pools": {"real-train": "all"}}
GEN_PHASE = {"name": "gen-train", "kind": "gen", "cells": "cells-train", "pool": "synthetic-train",
             "template": "generate-batch-prompt.txt"}

def fake_reply(batch_id, n):
    return "\n".join([f"BATCH,{batch_id}"] + [f"{k},0,asking,specific_info" for k in range(1, n + 1)] + [f"END,{n}"])

def items(n, prefix="wc"):
    return [Item(f"{prefix}{k:02d}", "wildchat", "chatgpt", (Turn("user", f"question {k}"),)) for k in range(n)]

def label_to_the_end():
    """Ingest a full reply to every batch until every phase is complete."""
    while True:
        try:
            out = workflow.next_batch()
        except workflow.AllDone:
            return
        workflow.ingest(fake_reply(out["batch_id"], out["n"]))

def use_phases(tmp_path, monkeypatch, *phases):
    path = tmp_path / "phases.json"
    path.write_text(json.dumps(list(phases)))
    monkeypatch.setenv("CHATCLS_PHASES", str(path))

@pytest.fixture
def three_items(tmp_path, monkeypatch):
    """One label phase over a frozen 3-item pool."""
    use_phases(tmp_path, monkeypatch, LABEL_PHASE)
    store.freeze_pool("real-train", items(3))

@pytest.fixture
def smoke_cells(tmp_path, monkeypatch):
    """One gen phase over cells-train holding the two smoke cells."""
    use_phases(tmp_path, monkeypatch, GEN_PHASE)
    store.freeze_records("cells-train", [cell_to_dict(c) for c in SMOKE_CELLS])

def test_label_loop(three_items):          # one label phase over a frozen 3-item pool
    out = workflow.next_batch()
    assert out["batch_id"] == "L0001" and out["n"] == 3
    rep = workflow.ingest(REPLY_L0001)
    labels = store.read_labels()
    assert rep["accepted"] == 3 and {l.topic_group for l in labels} == {"seeking_information", "technical_help", "self_expression"}
    assert all(l.labeller == "chatgpt-medium" and not l.is_repeat for l in labels)

def test_open_batch_blocks_next_until_abandoned(three_items):
    workflow.next_batch()
    with pytest.raises(workflow.OpenBatch):
        workflow.next_batch()
    workflow.abandon("L0001")
    assert workflow.next_batch()["batch_id"] == "L0002"

def test_ingest_twice_refused(three_items, tmp_path):
    workflow.next_batch(); workflow.ingest(REPLY_L0001)
    replies = {p.name: p.read_bytes() for p in (tmp_path / "replies").iterdir()}
    with pytest.raises(store.AlreadyIngested):
        workflow.ingest(REPLY_L0001)
    assert len(store.read_labels()) == 3
    assert {p.name: p.read_bytes() for p in (tmp_path / "replies").iterdir()} == replies

def test_unknown_batch_refused(three_items, tmp_path):
    with pytest.raises(KeyError):
        workflow.ingest("BATCH,L0042\n1,0,asking,specific_info\nEND,1")
    assert store.read_labels() == [] and not (tmp_path / "replies").exists()

def test_partial_reply_requeues(three_items):
    # Rows 1 and 3 of 3: a gap in the middle keeps the numbering, so item 2 alone comes back. Rows that
    # stop before the last item are refused whole (label_batches), so the gap is not at the end.
    workflow.next_batch(); workflow.ingest("BATCH,L0001\n1,0,asking,specific_info\n3,1,doing,computer_programming\nEND,2")
    assert workflow.next_batch()["n"] == 1
    assert store.load_manifest("L0002")["item_ids"] == ["wc01"]

def test_gen_loop_and_incomplete_cell(smoke_cells):   # one gen phase over cells-train holding the two smoke cells
    out = workflow.next_batch()
    assert out["batch_id"] == "G0001" and out["n"] == 2
    rep = workflow.ingest(cut_block(SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001"), "c0002", "claude"))
    assert sorted(i.item_id for i in store.read_pool("synthetic-train")) == [f"syn-c0001-{p}" for p in sorted(t.PLATFORMS)]
    assert rep["missing"] == ["c0002"] and store.load_manifest("G0001")["strikes"] == ["c0002"]
    assert workflow.next_batch()["n"] == 1

def test_repeats_come_back_later(tmp_path, monkeypatch):   # one label phase: real-train, target "all", a frozen 40-item pool
    use_phases(tmp_path, monkeypatch, LABEL_PHASE)
    store.freeze_pool("real-train", items(40))
    monkeypatch.setattr(label_batches, "MAX_LABEL_ITEMS", 5)
    while True:
        try:
            out = workflow.next_batch()
        except workflow.AllDone:
            break
        workflow.ingest(fake_reply(out["batch_id"], out["n"]))
    labels = store.read_labels()
    first = {l.item_id: int(l.batch_id[1:]) for l in labels if not l.is_repeat}
    repeats = [l for l in labels if l.is_repeat]
    assert {r.item_id for r in repeats} == store.repeat_set(store.read_pool("real-train")) and len(repeats) == 2
    assert all(int(r.batch_id[1:]) > first[r.item_id] for r in repeats)

def test_clipboard_with_prompt_refused(three_items):
    workflow.next_batch()
    with pytest.raises(ValueError, match="prompt"):
        workflow.ingest("I need you to label a batch ...")

# Below: rules that the tests above leave unchecked.

def test_label_batch_record_and_paste(three_items):
    out = workflow.next_batch()
    paste, _ = label_batches.build_label_batch("L0001", items(3), t.load_prompt("label-batch-prompt.txt"))
    assert out == {"batch_id": "L0001", "kind": "label", "pool": "real-train", "n": 3, "chars": len(paste)}
    assert store.paste_path("L0001").read_text(encoding="utf-8") == paste
    record = store.load_manifest("L0001")
    assert record.pop("created_at") and record == {
        "kind": "label", "phase": "label-train", "pool": "real-train", "template": "label-batch-prompt.txt",
        "template_sha256": t.PINNED["label-batch-prompt.txt"], "item_ids": ["wc00", "wc01", "wc02"], "repeat_ids": []}

def test_the_item_cap_is_read_when_the_batch_is_made(three_items, monkeypatch):
    monkeypatch.setattr(label_batches, "MAX_LABEL_ITEMS", 2)    # build_label_batch's default was bound at import
    assert workflow.next_batch()["n"] == 2

def test_a_due_repeat_comes_three_batches_later_while_new_items_wait(tmp_path, monkeypatch):
    # One item a paste (the first item always goes in), so the size cap decides what goes in: a due
    # repeat goes before the new items still waiting, not to the end of the pool.
    use_phases(tmp_path, monkeypatch, LABEL_PHASE)
    store.freeze_pool("real-train", items(40))
    monkeypatch.setattr(label_batches, "MAX_PASTE_CHARS", 1)
    label_to_the_end()
    batch_of = {(l.item_id, l.is_repeat): int(l.batch_id[1:]) for l in store.read_labels()}
    order = [i.item_id for i in store.read_pool("real-train")]
    early = min(store.repeat_set(store.read_pool("real-train")), key=order.index)
    assert batch_of[(early, True)] == batch_of[(early, False)] + 3
    assert batch_of[(early, True)] < max(b for (_, repeat), b in batch_of.items() if not repeat)

def test_gen_batch_record_and_an_all_skip_cell_is_done(smoke_cells):
    workflow.next_batch()
    record = store.load_manifest("G0001")
    assert record.pop("created_at") and record == {
        "kind": "gen", "phase": "gen-train", "pool": "synthetic-train", "cells": "cells-train",
        "template": "generate-batch-prompt.txt", "template_sha256": t.PINNED["generate-batch-prompt.txt"],
        "cell_ids": ["c0001", "c0002"]}
    reply = SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001")
    for p in t.PLATFORMS:
        reply = cut_block(reply, "c0002", p)
    reply = reply.replace("END,8", "".join(f"SKIP c0002 {p}\n" for p in t.PLATFORMS) + "END,4")
    rep = workflow.ingest(reply)
    skips = [["c0002", p] for p in t.PLATFORMS]
    assert (rep["accepted"], rep["added"], rep["missing"], rep["skipped"], rep["errors"]) == (2, 4, [], skips, [])
    closed = store.load_manifest("G0001")
    assert closed["accepted_cell_ids"] == ["c0001", "c0002"] and closed["skips"] == skips and closed["ingested_at"]
    assert len(store.read_pool("synthetic-train")) == 4
    with pytest.raises(workflow.AllDone):     # c0002 has no chats, but it is done, so it is not written again
        workflow.next_batch()

def test_abandoned_batch_comes_back_and_its_reply_is_refused(three_items, tmp_path):
    workflow.next_batch()
    workflow.abandon("L0001")
    workflow.next_batch()
    assert store.load_manifest("L0002")["item_ids"] == store.load_manifest("L0001")["item_ids"]
    with pytest.raises(ValueError, match="L0001 was abandoned"):
        workflow.ingest(REPLY_L0001)
    assert store.read_labels() == [] and not (tmp_path / "replies" / "L0001.txt").exists()
    assert store.open_batches() == ["L0002"]

def test_refused_reply_leaves_the_batch_open_for_a_new_paste(three_items, tmp_path):
    workflow.next_batch()
    short = "BATCH,L0001\n1,0,asking,specific_info\n2,0,asking,specific_info\nEND,2"
    with pytest.raises(ValueError) as refused:
        workflow.ingest(short)
    assert str(refused.value) == (
        "L0001: rows stop at 2 of 3: ChatGPT may have skipped an item and renumbered the rest, so no row can be "
        f"trusted. No label or chat from it is stored, and the batch stays open: paste it again from "
        f"{store.paste_path('L0001')} into a new temporary chat, or abandon it.")
    assert store.read_labels() == [] and store.open_batches() == ["L0001"]
    assert workflow.ingest(REPLY_L0001)["accepted"] == 3 and store.open_batches() == []
    replies = tmp_path / "replies"
    assert (replies / "L0001.txt").read_text() == REPLY_L0001 and (replies / "L0001.replaced-1.txt").read_text() == short

@pytest.mark.parametrize("text, message", [
    ("", "empty"),
    ("1,0,asking,specific_info\nEND,1", "BATCH,"),
    ("I need realistic example conversations ...", "prompt"),
])
def test_text_that_is_no_reply_is_refused(three_items, tmp_path, text, message):
    workflow.next_batch()
    with pytest.raises(ValueError, match=message):
        workflow.ingest(text)
    assert not (tmp_path / "replies").exists() and store.open_batches() == ["L0001"]

@pytest.mark.parametrize("n_synthetic, first_pool", [(1, "real-train"), (2, "synthetic-train")])
def test_pool_with_most_left_goes_first_and_a_target_caps_its_pool(tmp_path, monkeypatch, n_synthetic, first_pool):
    # real-train's target is 2 of its 3 items. With 1 synthetic item real-train has more left; with 2 they
    # tie, and the tie goes to synthetic-train, listed first.
    use_phases(tmp_path, monkeypatch, {"name": "label-train", "kind": "label", "pools": {"synthetic-train": "all", "real-train": 2}})
    store.freeze_pool("real-train", items(3))
    store.append_pool_items("synthetic-train", items(n_synthetic, "syn"))
    out = workflow.next_batch()
    assert (out["pool"], out["n"]) == (first_pool, 2 if first_pool == "real-train" else n_synthetic)
    workflow.ingest(fake_reply(out["batch_id"], out["n"]))
    label_to_the_end()
    labels = store.read_labels()
    assert sorted(l.item_id for l in labels if not l.is_repeat) == ["syn00", "syn01"][:n_synthetic] + ["wc00", "wc01"]
    # Each pool's repeat set is 1 id; it is repeated if it got a first label (wc02 never does).
    labelled = {l.item_id for l in labels if not l.is_repeat}
    expected = {i for name in ("real-train", "synthetic-train") for i in store.repeat_set(store.read_pool(name)) if i in labelled}
    assert {l.item_id for l in labels if l.is_repeat} == expected

def test_phase_option_and_unknown_phase(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, GEN_PHASE, LABEL_PHASE)
    store.freeze_records("cells-train", [cell_to_dict(c) for c in SMOKE_CELLS])
    store.freeze_pool("real-train", items(3))
    assert workflow.next_batch()["kind"] == "gen"         # gen-train comes first and is not complete
    workflow.abandon("G0001")
    out = workflow.next_batch(phase="label-train")
    assert (out["batch_id"], out["kind"], store.load_manifest("L0001")["phase"]) == ("L0001", "label", "label-train")
    workflow.abandon("L0001")
    with pytest.raises(ValueError, match="nope"):
        workflow.next_batch(phase="nope")

def test_status_on_a_fresh_loop(tmp_path, monkeypatch):
    # synthetic-train has no file before the first generator batch; it counts as empty.
    use_phases(tmp_path, monkeypatch, GEN_PHASE, {"name": "label-train", "kind": "label", "pools": {"real-train": 2, "synthetic-train": "all"}})
    store.freeze_records("cells-train", [cell_to_dict(c) for c in SMOKE_CELLS])
    store.freeze_pool("real-train", items(3))
    text = workflow.status()
    assert text.splitlines()[0] == "Current phase: gen-train"
    assert "gen-train: 0 of 2 cells done" in text and "real-train 0 of 2" in text and "synthetic-train 0 of all 0" in text
    assert "Open batch: none\nSet aside: none\n" in text and not (tmp_path / "batches").exists()
    workflow.next_batch()
    assert "Open batch: G0001" in workflow.status()

def lab(item_id, batch_id, work="work", repeat=False, topic="specific_info"):
    return store.LabelRecord(item_id, batch_id, 1, work, "asking", topic, t.GROUP_OF[topic], "chatgpt-medium", "t", repeat)

def test_status_shows_kappa_from_30_pairs_overall_and_latest_50(three_items):
    works = ["work" if k % 2 else "non_work" for k in range(60)]
    again = [w if k >= 10 else {"work": "non_work", "non_work": "work"}[w] for k, w in enumerate(works)]   # the 10 oldest pairs disagree
    store.append_labels([lab(f"x{k:02d}", "L0001", works[k]) for k in range(60)])
    store.append_labels([lab(f"x{k:02d}", "L0004", again[k], repeat=True) for k in range(29)])
    text = workflow.status()
    assert "Repeat pairs: 29. Kappa is shown from 30 pairs." in text and "  work " not in text
    store.append_labels([lab(f"x{k:02d}", "L0005", again[k], repeat=True) for k in range(29, 60)])
    text = workflow.status()
    assert "Repeat pairs: 60" in text and f"work {cohen_kappa(works, again):.2f} / 1.00" in text
    assert "intent 1.00 / 1.00" in text and "topic group 1.00 / 1.00" in text

def test_status_compares_intended_and_labelled_topic_groups(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, {"name": "label-train", "kind": "label", "pools": {"synthetic-train": "all"}})
    chat = (Turn("user", "hi"),)
    store.append_pool_items("synthetic-train", [
        Item("syn-a", "synthetic", "gemini", chat, {"purpose": "work", "intent": "doing", "category": "computer_programming"}),
        Item("syn-b", "synthetic", "claude", chat, {"purpose": "work", "intent": "doing", "category": "write_fiction"}),
        Item("syn-c", "synthetic", "claude", chat, {"purpose": "work", "intent": "doing", "category": "write_fiction"})])
    store.append_labels([lab("syn-a", "L0001", topic="data_analysis"), lab("syn-b", "L0001")])   # c is not labelled yet
    assert "synthetic-train 1 of 2 (50%)" in workflow.status()

def test_copy_and_clipboard_run_in_utf8(three_items, monkeypatch):
    calls = []
    def run(args, **kw):
        calls.append((args, kw))
        return subprocess.CompletedProcess(args, 0, "café 😀".encode("utf-8"), b"")
    monkeypatch.setattr(subprocess, "run", run)
    workflow.next_batch(copy=True)
    assert workflow.read_clipboard() == "café 😀"
    (copy_args, copy_kw), (paste_args, paste_kw) = calls
    assert copy_args == ["pbcopy"] and copy_kw["input"] == store.paste_path("L0001").read_bytes() and copy_kw["check"]
    assert paste_args == ["pbpaste"] and paste_kw["check"]
    assert all(kw["env"]["LANG"] == kw["env"]["LC_ALL"] == "en_US.UTF-8" for kw in (copy_kw, paste_kw))

def test_cli_loop_prints_errors_in_one_line(three_items, tmp_path, monkeypatch, capsys):
    assert cli.main(["next"]) == 0 and "L0001" in capsys.readouterr().out
    assert cli.main(["next"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "L0001 is open" in err
    (tmp_path / "reply.txt").write_text(REPLY_L0001)
    assert cli.main(["ingest", "--file", str(tmp_path / "reply.txt")]) == 0
    assert "L0001: 3 of 3 items labelled" in capsys.readouterr().out
    monkeypatch.setattr(workflow, "read_clipboard", lambda: REPLY_L0001)
    assert cli.main(["ingest"]) == 1 and "L0001 was ingested" in capsys.readouterr().err
    assert cli.main(["abandon", "L0042"]) == 1 and capsys.readouterr().err == "unknown batch L0042\n"
    assert cli.main(["status"]) == 0 and "Current phase: label-train" in capsys.readouterr().out

# Liveness: strikes, set-aside, skip and unskip. An item or cell that a reply leaves missing gets a strike only
# when the rest of the reply worked (it has its END line and stored something else) or it was alone in its
# batch; two strikes set it aside, and no batch takes it again.

def label_reply(batch_id, ids, bad=(), end=True):
    """A reply with a valid row for each item, except the items in bad, whose rows name an unknown topic."""
    rows = [f"{n},0,asking,{'cooking' if item_id in bad else 'specific_info'}" for n, item_id in enumerate(ids, 1)]
    return "\n".join([f"BATCH,{batch_id}", *rows] + ([f"END,{len(ids)}"] if end else []))

def run_label_loop(bad=(), limit=20):
    """Make and ingest label batches until every phase is complete, the items in bad always getting an
    invalid row. Returns the batch ids; fails the test if the loop does not end."""
    made = []
    for _ in range(limit):
        try:
            out = workflow.next_batch()
        except workflow.AllDone:
            return made
        made.append(out["batch_id"])
        workflow.ingest(label_reply(out["batch_id"], store.load_manifest(out["batch_id"])["item_ids"], bad))
    pytest.fail(f"the loop did not end in {limit} batches")

def test_a_numeric_target_is_met_past_an_item_that_never_gets_a_valid_row(tmp_path, monkeypatch):
    # The final review's probe: wc00 heads every batch of its pool, since a batch fills with the first
    # unlabelled items, and the target of 3 was never met.
    use_phases(tmp_path, monkeypatch, {"name": "label-train", "kind": "label", "pools": {"real-train": 3}})
    store.freeze_pool("real-train", items(6))
    monkeypatch.setattr(label_batches, "MAX_LABEL_ITEMS", 2)
    made = run_label_loop(bad={"wc00"})
    assert [store.load_manifest(b)["item_ids"] for b in made[:3]] == [["wc00", "wc01"], ["wc00", "wc02"], ["wc03"]]
    assert workflow.set_aside() == {"real-train": {"wc00": "failed in L0001, L0002"}}
    assert sorted(l.item_id for l in store.read_labels() if not l.is_repeat) == ["wc01", "wc02", "wc03"]

def test_a_label_reply_with_no_valid_row_is_refused_and_strikes_nothing(three_items):
    for batch_id in ("L0001", "L0002"):
        assert workflow.next_batch()["batch_id"] == batch_id
        with pytest.raises(ValueError) as refused:
            workflow.ingest(label_reply(batch_id, ["wc00", "wc01", "wc02"], bad={"wc00", "wc01", "wc02"}))
        assert str(refused.value) == (
            f"{batch_id}: no row in the reply is valid; the first error is line 2: unknown topic 'cooking': "
            f"1,0,asking,cooking. No label or chat from it is stored, and the batch stays open: paste it again "
            f"from {store.paste_path(batch_id)} into a new temporary chat, or abandon it.")
        assert store.read_labels() == [] and store.open_batches() == [batch_id]
        workflow.abandon(batch_id)
    assert workflow.set_aside() == {} and workflow.next_batch()["n"] == 3

def test_a_label_reply_without_its_end_line_strikes_nothing_and_a_lone_item_strikes(three_items):
    workflow.next_batch()
    rep = workflow.ingest(label_reply("L0001", ["wc00", "wc01", "wc02"], bad={"wc01"}, end=False))
    assert (rep["accepted"], rep["missing"], rep["set_aside"]) == (2, ["wc01"], [])
    assert store.load_manifest("L0001")["strikes"] == []
    # Alone in its batch, wc01 takes a strike for each failed reply, with or without other labels.
    for batch_id, set_aside in (("L0002", []), ("L0003", ["wc01"])):
        out = workflow.next_batch()
        assert (out["batch_id"], store.load_manifest(batch_id)["item_ids"]) == (batch_id, ["wc01"])
        assert workflow.ingest(label_reply(batch_id, ["wc01"], bad={"wc01"}))["set_aside"] == set_aside
    assert workflow.set_aside() == {"real-train": {"wc01": "failed in L0002, L0003"}}
    run_label_loop()                     # "all" counts only the items not set aside, so the phase completes
    assert workflow.status().splitlines()[0] == "Every phase is complete."
    assert "wc01" not in {l.item_id for l in store.read_labels()}

def test_an_item_skipped_while_its_batch_is_open_is_not_back_in_the_queue(three_items, tmp_path, capsys):
    workflow.next_batch()
    workflow.skip("L0001", 2)
    (tmp_path / "reply.txt").write_text(label_reply("L0001", ["wc00", "wc01", "wc02"], bad={"wc01"}))
    capsys.readouterr()
    assert cli.main(["ingest", "--file", str(tmp_path / "reply.txt")]) == 0
    out = capsys.readouterr().out
    assert "Set aside, not back in the queue: wc01 (./bin/paste unskip ID puts one back)" in out
    assert "Back in the queue" not in out
    with pytest.raises(workflow.AllDone):
        while True:                        # the repeat, if its id was labelled, and then nothing
            out = workflow.next_batch()
            assert "wc01" not in store.load_manifest(out["batch_id"])["item_ids"]
            workflow.ingest(fake_reply(out["batch_id"], out["n"]))

def test_a_repeat_that_fails_twice_is_set_aside_and_its_first_label_stays(three_items):
    workflow.next_batch(); workflow.ingest(REPLY_L0001)
    (rid,) = store.repeat_set(store.read_pool("real-train"))
    for batch_id in ("L0002", "L0003"):
        workflow.next_batch()
        assert store.load_manifest(batch_id)["repeat_ids"] == [rid]
        workflow.ingest(label_reply(batch_id, [rid], bad={rid}))
    assert workflow.set_aside() == {"real-train": {rid: "failed in L0002, L0003"}}
    with pytest.raises(workflow.AllDone):
        workflow.next_batch()
    assert [(l.item_id, l.is_repeat) for l in store.read_labels()] == [("wc00", False), ("wc01", False), ("wc02", False)]

def test_a_skipped_item_never_comes_back_as_a_repeat_while_new_items_remain(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_PHASE)
    pool = items(6)
    (rid,) = store.repeat_set(pool)
    store.freeze_pool("real-train", sorted(pool, key=lambda item: item.item_id != rid))   # rid first
    monkeypatch.setattr(label_batches, "MAX_PASTE_CHARS", 1)                          # one item a batch
    workflow.next_batch(); workflow.ingest(fake_reply("L0001", 1))
    workflow.skip("L0001", 1)
    made = run_label_loop()                     # without the skip, L0004 would carry rid's repeat
    assert len(made) == 5 and all(store.load_manifest(b)["repeat_ids"] == [] for b in made)
    assert [l.is_repeat for l in store.read_labels() if l.item_id == rid] == [False]

def test_a_gen_reply_with_no_complete_cell_is_refused(smoke_cells, tmp_path):
    workflow.next_batch()
    reply = SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001")
    with pytest.raises(ValueError) as refused:
        workflow.ingest(reply[:reply.index("[user]: Can you make it a little firmer")])   # cut inside c0001's first chat
    assert str(refused.value).startswith(
        "G0001: no cell in the reply is complete; the first error is line 2: c0001 chatgpt: no <<<END c0001 chatgpt>>> "
        "line closes it. No label or chat from it is stored, and the batch stays open")
    assert store.open_batches() == ["G0001"] and not (tmp_path / "pools" / "synthetic-train.jsonl").exists()

def test_gen_strikes_need_an_end_line_or_a_lone_cell(smoke_cells):
    workflow.next_batch()
    reply = SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001")
    rep = workflow.ingest(reply[:reply.index("[user]: im in nursing school")])    # cut off inside c0002
    assert (rep["accepted"], rep["missing"], rep["set_aside"]) == (1, ["c0002"], [])
    assert store.load_manifest("G0001")["strikes"] == []
    for batch_id, set_aside in (("G0002", []), ("G0003", ["c0002"])):
        assert workflow.next_batch()["n"] == 1
        rep = workflow.ingest(cut_block(SMOKE_GEN_REPLY.replace("gen-smoke-test-1", batch_id), "c0002", "claude"))
        assert (rep["missing"], rep["set_aside"]) == (["c0002"], set_aside)
    assert workflow.set_aside() == {"cells-train": {"c0002": "failed in G0002, G0003"}}
    with pytest.raises(workflow.AllDone):
        workflow.next_batch()

def test_skip_and_unskip_on_open_abandoned_and_closed_batches(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_PHASE)
    store.freeze_pool("real-train", items(6))
    monkeypatch.setattr(label_batches, "MAX_LABEL_ITEMS", 2)
    workflow.next_batch()                                                   # L0001: wc00, wc01
    assert workflow.skip("L0001", 2) == {"id": "wc01", "pool": "real-train", "open": True}
    workflow.abandon("L0001")
    workflow.next_batch()
    assert store.load_manifest("L0002")["item_ids"] == ["wc00", "wc02"]
    workflow.ingest(fake_reply("L0002", 2))
    assert workflow.skip("L0001", 1) == {"id": "wc00", "pool": "real-train", "open": False}    # abandoned
    assert workflow.skip("L0002", 2) == {"id": "wc02", "pool": "real-train", "open": False}    # closed
    assert workflow.set_aside() == {"real-train": {"wc00": "skipped in L0001", "wc01": "skipped in L0001",
                                                   "wc02": "skipped in L0002"}}
    assert workflow.unskip("wc01") == ["real-train"]
    workflow.next_batch()
    assert store.load_manifest("L0003")["item_ids"] == ["wc01", "wc03"]
    for n in (0, 3):
        with pytest.raises(ValueError, match="L0003 has 2 items, numbered 1 to 2"):
            workflow.skip("L0003", n)
    with pytest.raises(KeyError):
        workflow.skip("L0042", 1)
    with pytest.raises(ValueError, match="wc01 is not set aside"):
        workflow.unskip("wc01")

def test_unskip_undoes_strikes_and_gives_two_new_chances(three_items):
    def fail_wc01():
        batch_id = workflow.next_batch()["batch_id"]
        workflow.ingest(label_reply(batch_id, store.load_manifest(batch_id)["item_ids"], bad={"wc01"}))
    fail_wc01(); fail_wc01()                                                # L0001, L0002
    assert workflow.set_aside() == {"real-train": {"wc01": "failed in L0001, L0002"}}
    workflow.unskip("wc01")
    fail_wc01()                                                             # L0003
    assert workflow.set_aside() == {}
    fail_wc01()                                                             # L0004
    assert workflow.set_aside() == {"real-train": {"wc01": "failed in L0003, L0004"}}

def test_skip_a_cell_of_a_generator_batch(smoke_cells):
    workflow.next_batch()                                                   # G0001: c0001, c0002
    assert workflow.skip("G0001", 2) == {"id": "c0002", "pool": "cells-train", "open": True}
    workflow.abandon("G0001")
    workflow.next_batch()
    assert store.load_manifest("G0002")["cell_ids"] == ["c0001"]
    workflow.ingest(SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0002"))
    with pytest.raises(workflow.AllDone):
        workflow.next_batch()
    workflow.unskip("c0002")
    workflow.next_batch()
    assert store.load_manifest("G0003")["cell_ids"] == ["c0002"]

def test_status_counts_and_lists_what_is_set_aside(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, GEN_PHASE, LABEL_PHASE)
    store.freeze_records("cells-train", [cell_to_dict(c) for c in SMOKE_CELLS])
    store.freeze_pool("real-train", items(3))
    assert "\nSet aside: none\n" in workflow.status()
    workflow.next_batch(); workflow.skip("G0001", 1); workflow.abandon("G0001")
    workflow.next_batch(phase="label-train"); workflow.ingest(label_reply("L0001", ["wc00", "wc01", "wc02"], bad={"wc01"}))
    workflow.next_batch(phase="label-train"); workflow.ingest(label_reply("L0002", ["wc01"], bad={"wc01"}))
    workflow.skip("L0001", 3)
    text = workflow.status()
    assert "gen-train: 0 of 2 cells done (1 set aside); 0 chats and 0 SKIP lines in synthetic-train" in text
    assert "label-train: labelled real-train 2 of all 3 (2 set aside);" in text
    assert ("Set aside: 3 (./bin/paste unskip ID puts one back)\n"
            "  cells-train 1: c0001 (skipped in G0001)\n"
            "  real-train 2: wc01 (failed in L0001, L0002), wc02 (skipped in L0001)\n") in text

def test_cli_skip_unskip_and_the_set_aside_line(three_items, tmp_path, capsys):
    workflow.next_batch(); workflow.ingest(label_reply("L0001", ["wc00", "wc01", "wc02"], bad={"wc01"}))
    workflow.next_batch()
    (tmp_path / "reply.txt").write_text(label_reply("L0002", ["wc01"], bad={"wc01"}))
    capsys.readouterr()
    assert cli.main(["ingest", "--file", str(tmp_path / "reply.txt")]) == 0
    out = capsys.readouterr().out
    assert "Set aside, not back in the queue: wc01 (./bin/paste unskip ID puts one back)" in out
    assert "Back in the queue" not in out
    assert cli.main(["unskip", "wc01"]) == 0 and capsys.readouterr().out == "wc01 is back in the queue of real-train.\n"
    assert cli.main(["unskip", "wc01"]) == 1 and capsys.readouterr().err == "wc01 is not set aside\n"
    workflow.next_batch()
    assert cli.main(["skip", "L0003", "1"]) == 0
    assert capsys.readouterr().out == (
        "Set aside item 1 of L0003, wc01 in real-train: no batch takes it again (./bin/paste unskip wc01 puts it back).\n"
        "L0003 is still open: abandon it (./bin/paste abandon L0003), then make the next batch.\n")

# Synthetic label batches: at most one version of a cell per batch, so the labeller never reads a need off its
# most explicit version and carries it to the terse ones, and the versions' labels stay independent.

SYN_PHASE = {"name": "label-train", "kind": "label", "pools": {"synthetic-train": "all"}}

def syn_items(n_cells, skip=(), name="c"):
    """The chats of n_cells cells as the generator appends them: cell by cell, each in PLATFORMS order, ids
    from chats_to_items. (cell number, platform) pairs in skip are left out, as SKIP lines leave them out."""
    return [Item(f"syn-{name}{k:04d}-{p}", "synthetic", p, (Turn("user", f"cell {k} on {p}"),),
                 {"purpose": "work", "intent": "asking", "category": "specific_info"})
            for k in range(n_cells) for p in t.PLATFORMS if (k, p) not in skip]

def cell_of(item_id):
    return item_id.split("-")[1]

def test_no_synthetic_batch_holds_two_versions_of_a_cell(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, SYN_PHASE)
    store.append_pool_items("synthetic-train", syn_items(30, skip={(3, "ai_mode"), (7, "claude")}))
    made = run_label_loop()
    for batch_id in made:
        ids = store.load_manifest(batch_id)["item_ids"]
        assert len({cell_of(i) for i in ids}) == len(ids), batch_id
    assert any(store.load_manifest(b)["repeat_ids"] for b in made)       # repeats were among them
    labels = store.read_labels()
    assert sorted(l.item_id for l in labels if not l.is_repeat) == sorted(i.item_id for i in store.read_pool("synthetic-train"))
    # 30 cells, so a batch holds at most 30 items; the first takes one version of every cell.
    assert len(store.load_manifest(made[0])["item_ids"]) == 30

def test_a_full_synthetic_batch_mixes_all_four_platforms(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, SYN_PHASE)
    store.append_pool_items("synthetic-train", syn_items(400))
    out = workflow.next_batch()
    ids = store.load_manifest(out["batch_id"])["item_ids"]
    assert out["n"] == 40 and len({cell_of(i) for i in ids}) == 40
    assert {p: sum(i.endswith(f"-{p}") for i in ids) for p in t.PLATFORMS} == {p: 10 for p in t.PLATFORMS}

def test_the_tail_of_a_small_synthetic_pool_shrinks_and_finishes(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, SYN_PHASE)
    store.append_pool_items("synthetic-train", syn_items(2))
    made = run_label_loop()
    assert all(len(store.load_manifest(b)["item_ids"]) <= 2 for b in made)
    assert all(len({cell_of(i) for i in store.load_manifest(b)["item_ids"]}) == len(store.load_manifest(b)["item_ids"])
               for b in made)
    assert len({l.item_id for l in store.read_labels() if not l.is_repeat}) == 8

def test_two_due_repeats_of_one_cell_go_in_separate_batches(tmp_path, monkeypatch):
    # Twelve cells of two versions each: two batches label the pool, so its two repeats fall due together at
    # the tail. The cell names are searched for a pool whose two repeat ids are versions of one cell.
    use_phases(tmp_path, monkeypatch, SYN_PHASE)
    skip = {(k, p) for k in range(12) for p in ("claude", "ai_mode")}
    for attempt in range(1000):
        pool = syn_items(12, skip, name=f"x{attempt}c")
        if len({cell_of(i) for i in store.repeat_set(pool)}) == 1:
            break
    else:
        pytest.fail("no pool of these sizes has both repeat ids in one cell")
    store.append_pool_items("synthetic-train", pool)
    made = run_label_loop()
    assert [len(store.load_manifest(b)["repeat_ids"]) for b in made] == [0, 0, 1, 1]
    assert all(len({cell_of(i) for i in store.load_manifest(b)["item_ids"]}) == len(store.load_manifest(b)["item_ids"])
               for b in made)

# Loop robustness: crashes between storing and closing, ruling T7-f, abandoned generator batches, the CLI.

def crash_on_first_close(monkeypatch):
    """Make the next store.close_batch raise, as a crash or Ctrl-C after the reply's data is stored."""
    real, crashed = store.close_batch, []
    def close(*args, **kwargs):
        if not crashed:
            crashed.append(args[0])
            raise RuntimeError("crash between storing the reply and closing its batch")
        return real(*args, **kwargs)
    monkeypatch.setattr(store, "close_batch", close)

def test_a_generator_reply_ingested_again_after_a_crash_closes_its_batch(smoke_cells, tmp_path, monkeypatch, capsys):
    workflow.next_batch()
    reply = SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001")
    crash_on_first_close(monkeypatch)
    with pytest.raises(RuntimeError):
        workflow.ingest(reply)
    pool = (tmp_path / "pools" / "synthetic-train.jsonl").read_bytes()
    assert store.open_batches() == ["G0001"] and len(store.read_pool("synthetic-train")) == 8
    (tmp_path / "reply.txt").write_text(reply)
    assert cli.main(["ingest", "--file", str(tmp_path / "reply.txt")]) == 0
    assert capsys.readouterr().out == "G0001: 2 of 2 cells accepted, 0 chats added.\n"
    assert (tmp_path / "pools" / "synthetic-train.jsonl").read_bytes() == pool and store.open_batches() == []
    assert store.load_manifest("G0001")["accepted_cell_ids"] == ["c0001", "c0002"]
    with pytest.raises(workflow.AllDone):
        workflow.next_batch()

def test_after_a_crash_an_abandoned_generator_batch_does_not_stall_its_cells(smoke_cells, tmp_path, monkeypatch):
    workflow.next_batch()
    crash_on_first_close(monkeypatch)
    with pytest.raises(RuntimeError):
        workflow.ingest(SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001"))
    pool = (tmp_path / "pools" / "synthetic-train.jsonl").read_bytes()
    workflow.abandon("G0001")
    workflow.next_batch()
    assert store.load_manifest("G0002")["cell_ids"] == ["c0001", "c0002"]
    # A new paste gets new chats: here c0001 chatgpt's last message differs, and c0002 comes back as it was.
    reply = SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0002").replace("Can you make it a little", "Could you make it")
    rep = workflow.ingest(reply)
    assert (rep["accepted"], rep["added"], rep["missing"]) == (2, 0, [])
    assert rep["errors"] == ["c0001: its chats are in synthetic-train already, from an earlier reply, and differ "
                             "from this reply's; the pool keeps the earlier ones"]
    assert (tmp_path / "pools" / "synthetic-train.jsonl").read_bytes() == pool
    with pytest.raises(workflow.AllDone):
        workflow.next_batch()

def test_after_a_crash_an_abandoned_label_batch_keeps_its_labels(three_items, monkeypatch):
    workflow.next_batch()
    crash_on_first_close(monkeypatch)
    with pytest.raises(RuntimeError):
        workflow.ingest(REPLY_L0001)
    with pytest.raises(ValueError, match="wc00 already has a label from batch L0001"):
        workflow.ingest(REPLY_L0001)
    workflow.abandon("L0001")
    made = run_label_loop()                  # at most the repeat: every item kept its label
    assert [store.load_manifest(b)["item_ids"] == store.load_manifest(b)["repeat_ids"] for b in made] == [True] * len(made)
    assert sorted(l.item_id for l in store.read_labels() if not l.is_repeat) == ["wc00", "wc01", "wc02"]

def test_a_repeat_waiting_in_a_pool_whose_numeric_target_is_met_is_taken(tmp_path, monkeypatch):
    # Ruling T7-f: once real-train has met its target, its waiting repeats are due at once, though unlabelled
    # items remain. The repeat id is put first in the pool, so that it is labelled within the target.
    use_phases(tmp_path, monkeypatch, {"name": "label-train", "kind": "label", "pools": {"real-train": 3}})
    pool = items(10)
    (rid,) = store.repeat_set(pool)
    store.freeze_pool("real-train", sorted(pool, key=lambda item: item.item_id != rid))
    made = run_label_loop()
    assert [store.load_manifest(b)["repeat_ids"] for b in made] == [[], [rid]]
    assert [(l.item_id, l.is_repeat) for l in store.read_labels() if l.item_id == rid] == [(rid, False), (rid, True)]

def test_an_abandoned_generator_batchs_cells_come_back(smoke_cells):
    workflow.next_batch()
    workflow.abandon("G0001")
    workflow.next_batch()
    assert store.load_manifest("G0002")["cell_ids"] == store.load_manifest("G0001")["cell_ids"] == ["c0001", "c0002"]

def test_cli_prints_unknown_batches_in_one_line_and_bugs_with_a_traceback(three_items, monkeypatch, capsys):
    assert issubclass(store.UnknownBatch, KeyError)
    assert cli.main(["abandon", "L0042"]) == 1 and capsys.readouterr().err == "unknown batch L0042\n"
    smoke_reply = (t.REPO_ROOT / "taxonomy" / "label-batch-smoke-test.reply.txt").read_text(encoding="utf-8")
    monkeypatch.setattr(workflow, "read_clipboard", lambda: smoke_reply)     # a batch id no data/ ever makes
    assert cli.main(["ingest"]) == 1 and capsys.readouterr().err == "unknown batch smoke-test-1\n"
    monkeypatch.setattr(workflow, "status", lambda: {}["a bug"])    # a KeyError that is no unknown batch
    with pytest.raises(KeyError):
        cli.main(["status"])
    monkeypatch.setenv("CHATCLS_DEBUG", "1")                         # and every refusal keeps its traceback
    with pytest.raises(store.UnknownBatch):
        cli.main(["abandon", "L0042"])
    workflow.next_batch()
    with pytest.raises(workflow.OpenBatch):
        cli.main(["next"])
