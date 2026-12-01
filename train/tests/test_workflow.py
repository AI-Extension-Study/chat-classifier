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

def test_ingest_twice_refused(three_items):
    workflow.next_batch(); workflow.ingest(REPLY_L0001)
    with pytest.raises(store.AlreadyIngested):
        workflow.ingest(REPLY_L0001)
    assert len(store.read_labels()) == 3

def test_unknown_batch_refused(three_items):
    with pytest.raises(KeyError):
        workflow.ingest("BATCH,L0042\n1,0,asking,specific_info\nEND,1")
    assert store.read_labels() == []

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
    assert rep["missing"] == ["c0002"] and workflow.next_batch()["n"] == 1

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
    assert (rep["accepted"], rep["missing"], rep["skipped"], rep["errors"]) == (2, [], skips, [])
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
    assert "Open batch: none" in text and not (tmp_path / "batches").exists()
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
