# test_rounds.py  (conftest.py points CHATCLS_DATA at tmp_path and CHATCLS_BATCHING at helpers.BATCHING;
# each test writes its own phases file)
import dataclasses, hashlib, json, os, re, shutil, subprocess
import pytest
from chatcls import cli, rounds, store, taxonomy as t, workflow
from chatcls.cells import cell_to_dict
from chatcls.items import Item, Turn
from helpers import SMOKE_CELLS, SMOKE_GEN_REPLY, use_batching

GEN_TRAIN = {"name": "gen-train", "kind": "gen", "cells": "cells-train", "pool": "synthetic-train",
             "template": "generate-batch-prompt.txt"}
GEN_TEST = {"name": "gen-test", "kind": "gen", "cells": "cells-test", "pool": "synthetic-test",
            "template": "generate-batch-prompt.test.txt"}
LABEL_REAL = {"name": "label-train", "kind": "label", "pools": {"real-train": "all"}}
TEMPLATE = (t.REPO_ROOT / "train" / "config" / "export-instructions.md").read_text(encoding="utf-8")
MODEL = "chatgpt.com GPT-5.2 Instant"

def use_phases(tmp_path, monkeypatch, *phases):
    path = tmp_path / "phases.json"
    path.write_text(json.dumps(list(phases)))
    monkeypatch.setenv("CHATCLS_PHASES", str(path))

def items(n, prefix="wc"):
    return [Item(f"{prefix}{k:02d}", "wildchat", "chatgpt", (Turn("user", f"question {k}"),)) for k in range(n)]

def cells(n, prefix="c"):
    return [dataclasses.replace(SMOKE_CELLS[0], cell_id=f"{prefix}{k:04d}") for k in range(1, n + 1)]

def label_reply(batch_id, n=None, rows=None):
    """A reply with a valid row for each of the batch's items, or for the first `rows` of them only."""
    n = len(store.load_manifest(batch_id)["item_ids"]) if n is None else n
    lines = [f"{k},0,asking,specific_info" for k in range(1, (rows or n) + 1)]
    return "\n".join([f"BATCH,{batch_id}", *lines, f"END,{n}"])

def gen_reply(batch_id):
    """A complete reply to a generator batch: one one-turn chat for each of its cells on each platform."""
    lines = [f"BATCH,{batch_id}"]
    cell_ids = store.load_manifest(batch_id)["cell_ids"]
    for cell in cell_ids:
        for p in t.PLATFORMS:
            lines += [f"<<<CHAT {cell} {p}>>>", f"[user]: a question from {cell} on {p}", f"<<<END {cell} {p}>>>"]
    return "\n".join(lines + [f"END,{4 * len(cell_ids)}"])

def reply(batch_id):
    return gen_reply(batch_id) if batch_id.startswith("G") else label_reply(batch_id)

def write_file(tmp_path, name, *parts, model=f"MODEL: {MODEL}"):
    path = tmp_path / name
    path.write_text("\n\n".join(([model] if model else []) + list(parts)) + "\n", encoding="utf-8")
    return path

def round_ids(folder):
    ids = json.loads((folder / "round.json").read_text(encoding="utf-8"))["batch_ids"]
    return ids["gen"] + ids["label"]

def events(kind):
    return [e for e in store.read_round_events() if e["event"] == kind]

@pytest.fixture
def small(tmp_path, monkeypatch):
    """gen-train over 3 cells, 2 a batch, and label-train over a frozen 8-item real-train (target 5, 2 a batch)
    and the still empty synthetic-train."""
    use_phases(tmp_path, monkeypatch, GEN_TRAIN,
               {"name": "label-train", "kind": "label", "pools": {"real-train": 5, "synthetic-train": "all"}})
    store.freeze_records("cells-train", [cell_to_dict(c) for c in cells(3)])
    store.freeze_pool("real-train", items(8))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=2, gen_cells_per_batch=2)

# export

def test_export_of_a_fresh_setup_writes_every_batch_it_can_make(small, tmp_path):
    out = rounds.export()
    folder = tmp_path / "exports" / "round-1"
    assert (out["round"], out["folder"], out["abandoned"]) == (1, folder, [])
    # Every generator cell, and real-train up to its target; nothing for the empty synthetic pool. Five batches are
    # open together, though max_open_batches is 3.
    made = {b: store.load_manifest(b) for b in store.batch_ids()}
    assert {b: r.get("cell_ids", r.get("item_ids")) for b, r in made.items()} == {
        "G0001": ["c0001", "c0002"], "G0002": ["c0003"],
        "L0001": ["wc00", "wc01"], "L0002": ["wc02", "wc03"], "L0003": ["wc04"]}
    assert all(r["round"] == 1 for r in made.values()) and store.open_batches() == list(made)
    order = ["G0001", "G0002", "L0001", "L0002", "L0003"]
    pastes = {b: store.paste_path(b).read_bytes() for b in order}
    assert all(paste.endswith(b"\n") for paste in pastes.values())
    assert (folder / "ALL.md").read_bytes() == b"".join(
        f"===== BEGIN {b} =====\n".encode() + pastes[b] + f"===== END {b} =====\n\n".encode() for b in order)
    assert sorted(p.name for p in (folder / "batches").iterdir()) == [f"{b}.txt" for b in order]
    assert all((folder / "batches" / f"{b}.txt").read_bytes() == pastes[b] for b in order)
    filled = (TEMPLATE.replace("{{ROUND}}", "1").replace("{{N_BATCHES}}", "5").replace("{{N_GEN}}", "2")
              .replace("{{N_LABEL}}", "3").replace("{{RUN_URL}}", (folder / "RUN.html").as_uri()))
    assert (folder / "INSTRUCTIONS.md").read_text(encoding="utf-8") == filled and "{{" not in filled
    assert filled.startswith("# Round 1: 5 batches for ChatGPT\n\nYou are Claude in Chrome.")
    assert "- The runner page. It holds the 5 batches: 2 ask ChatGPT" in filled
    assert f"if there is none, open file://{folder}/RUN.html. Keep exactly one runner tab." in filled
    assert "The file is round-1-replies-5-of-5.md in the Downloads folder." in filled
    page = (folder / "RUN.html").read_text(encoding="utf-8")
    raw = re.search(r'<script type="application/json" id="round-data">(.*?)</script>', page, re.S).group(1)
    assert "<" not in raw and ">" not in raw and "&" not in raw          # no batch text can end the element early
    assert json.loads(raw) == [{"id": b, "kind": made[b]["kind"], "n": len(made[b].get("cell_ids", made[b].get("item_ids"))),
                                "text": pastes[b].decode("utf-8")} for b in order]
    meta_raw = re.search(r'<script type="application/json" id="round-meta">(.*?)</script>', page, re.S).group(1)
    assert json.loads(meta_raw) == {"round": 1, "created_at": events("export")[0]["created_at"]}
    runner = t.REPO_ROOT / "train" / "runner"
    assert (runner / "ui.js").read_text(encoding="utf-8") in page and "const core = (() => {" in page
    assert "<title>Round 1 runner: 5 batches for ChatGPT</title>" in page and "{{" not in page.replace(raw, "")
    meta = json.loads((folder / "round.json").read_text(encoding="utf-8"))
    assert meta.pop("created_at") and meta == {
        "round": 1, "batch_ids": {"gen": ["G0001", "G0002"], "label": ["L0001", "L0002", "L0003"]},
        "batch_sizes": {"max_label_items": 2, "max_paste_chars": 60000, "gen_cells_per_batch": 2}}
    assert sorted(p.name for p in folder.iterdir()) == ["ALL.md", "INSTRUCTIONS.md", "RUN.html", "batches", "round.json"]
    (export,) = events("export")
    assert (export["round"], export["folder"], export["batch_ids"]) == (1, str(folder), meta["batch_ids"])
    assert out["chars"] == sum(len(p.decode("utf-8")) for p in pastes.values())

def test_a_template_with_an_unknown_placeholder_writes_no_folder(small, tmp_path, monkeypatch):
    template = tmp_path / "instructions.md"
    template.write_text(TEMPLATE.replace("{{N_LABEL}}", "{{N_LABELS}}"), encoding="utf-8")
    monkeypatch.setattr(rounds, "INSTRUCTIONS_FILE", template)
    with pytest.raises(ValueError, match="has a placeholder other than"):
        rounds.export()
    assert not (tmp_path / "exports").exists() and store.read_round_events() == [] and store.batch_ids() == []

def test_an_existing_folder_is_refused_and_nothing_is_made(small, tmp_path):
    (tmp_path / "exports" / "round-1").mkdir(parents=True)
    with pytest.raises(FileExistsError, match="round-1 exists"):
        rounds.export()
    assert store.batch_ids() == [] and store.read_round_events() == []
    elsewhere = tmp_path / "elsewhere" / "first"
    assert rounds.export(out=elsewhere)["folder"] == elsewhere and (elsewhere / "ALL.md").exists()
    with pytest.raises(FileExistsError, match="first exists"):
        rounds.export(out=elsewhere)

def test_an_export_with_no_import_since_the_last_one_is_waiting_on_an_import(small, tmp_path, capsys):
    rounds.export()
    made = store.batch_ids()
    out = rounds.export()
    assert (out["folder"], out["complete"], out["waiting"]) == (None, False, {1: made})
    assert store.batch_ids() == made and not (tmp_path / "exports" / "round-2").exists() and len(events("export")) == 1
    assert cli.main(["export"]) == 0
    assert capsys.readouterr().out == ("Nothing to export: the 5 batches of round 1 are waiting on an import "
                                       "(./bin/paste import FILE).\n")

def test_one_export_takes_a_repeat_that_falls_due_while_it_runs(tmp_path, monkeypatch):
    # The review's probe. The repeat gap counts label batch numbers, so label-test's batches make label-train's repeat
    # due after label-train's turn has passed; the export goes over the phases again until a pass makes nothing.
    use_phases(tmp_path, monkeypatch, LABEL_REAL, GEN_TEST,
               {"name": "label-test", "kind": "label", "pools": {"synthetic-test": "all"}})
    pool = items(4)
    (rid,) = store.repeat_set(pool)
    store.freeze_pool("real-train", sorted(pool, key=lambda item: item.item_id == rid))   # rid last, so in L0002
    store.freeze_records("cells-test", [cell_to_dict(c) for c in cells(2, "t")])
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=2)
    assert round_ids(rounds.export()["folder"]) == ["G0001", "L0001", "L0002"]
    # L0001 comes back absent, so real-train's target is not met and rid's repeat waits 3 batches after L0002.
    rounds.import_file(write_file(tmp_path, "r1.txt", gen_reply("G0001"), label_reply("L0002")))
    out = rounds.export()             # L0001 again, synthetic-test in L0003 to L0006, and rid's repeat in L0007
    made = {b: store.load_manifest(b) for b in round_ids(out["folder"])}
    assert list(made) == ["L0001", "L0003", "L0004", "L0005", "L0006", "L0007"]
    assert (made["L0007"]["item_ids"], made["L0007"]["repeat_ids"]) == ([rid], [rid])
    assert rounds.export()["waiting"] == {2: list(made)}            # so no third round with only the repeat

def test_open_batches_go_again_unchanged_and_one_refused_at_two_imports_is_abandoned(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    workflow.next_batch()                                           # L0001, made one at a time before any export
    paste = store.paste_path("L0001").read_bytes()
    assert round_ids(rounds.export()["folder"]) == ["L0001", "L0002"]
    assert store.load_manifest("L0001")["round"] == 1 and store.paste_path("L0001").read_bytes() == paste
    second = store.paste_path("L0002").read_bytes()
    rounds.import_file(write_file(tmp_path, "r1.txt", label_reply("L0001"), label_reply("L0002", rows=1)))
    out = rounds.export()                                           # round 2: L0002 again, refused once so far
    assert (out["round"], round_ids(out["folder"]), out["abandoned"]) == (2, ["L0002"], [])
    assert (out["folder"] / "batches" / "L0002.txt").read_bytes() == second
    assert store.load_manifest("L0002")["round"] == 1                # the round that first exported it
    rounds.import_file(write_file(tmp_path, "r2.txt", label_reply("L0002", rows=2)))
    out = rounds.export()                                           # round 3: L0002 refused at two imports
    assert out["abandoned"] == ["L0002"] and store.load_manifest("L0002")["abandoned_at"]
    assert round_ids(out["folder"]) == ["L0003"]
    assert store.load_manifest("L0003")["item_ids"] == store.load_manifest("L0002")["item_ids"]
    assert events("export")[-1]["abandoned"] == ["L0002"]

def test_a_bare_refused_line_at_two_imports_abandons_the_batch(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(3))
    rounds.export()
    for k, abandoned, again in ((1, [], ["L0001"]), (2, ["L0001"], ["L0002"])):
        out = rounds.import_file(write_file(tmp_path, f"r{k}.txt", f"Take {k}.", "REFUSED,L0001"))
        assert [(o["batch_id"], o["outcome"]) for o in out["outcomes"]] == [("L0001", "chatbot_refused")]
        out = rounds.export()
        assert (out["abandoned"], round_ids(out["folder"])) == (abandoned, again)
    assert store.load_manifest("L0002")["item_ids"] == store.load_manifest("L0001")["item_ids"]
    assert store.read_labels() == [] and workflow.set_aside() == {}

def test_a_numbered_refused_line_sets_the_item_aside_and_abandons_the_batch(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    rounds.export()                                                  # L0001: wc00-wc02, L0002: wc03-wc05
    # L0002's reply is stored, so its REFUSED line changes nothing.
    path = write_file(tmp_path, "r1.txt", label_reply("L0002"), "REFUSED,L0001,2", "REFUSED,L0002,1")
    assert cli.main(["import", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "L0001: the chatbot refused it over item 2: wc01 is set aside, and L0001 is abandoned, so the next export "
        "re-batches the rest.",
        "L0002: 3 of 3 items labelled.",
        "  REFUSED,L0002,1: a reply in the file was stored, so it changes nothing.",
        "Totals: 1 stored, 0 refused, 0 refused by the chatbot, 0 exported but absent from the file, 0 unknown ids, "
        "1 abandoned by a numbered REFUSED line (L0001)."]
    assert workflow.set_aside() == {"real-train": {"wc01": "skipped in L0001"}}
    assert store.load_manifest("L0001")["abandoned_at"] and store.open_batches() == []
    assert events("import")[0]["set_aside"] == {"L0001": [{"n": 2, "id": "wc01"}]}
    out = rounds.export()
    assert round_ids(out["folder"]) == ["L0003"] and store.load_manifest("L0003")["item_ids"] == ["wc00", "wc02"]

def test_a_numbered_refused_line_sets_a_generator_cell_aside(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, GEN_TRAIN)
    store.freeze_records("cells-train", [cell_to_dict(c) for c in cells(3)])
    use_batching(tmp_path / "batching.json", monkeypatch, gen_cells_per_batch=2)
    rounds.export()                                                  # G0001: c0001, c0002, G0002: c0003
    assert cli.main(["import", str(write_file(tmp_path, "r1.txt", gen_reply("G0002"), " `REFUSED, G0001 , 2` "))]) == 0
    assert capsys.readouterr().out.splitlines()[2] == (
        "G0001: the chatbot refused it over cell 2: c0002 is set aside, and G0001 is abandoned, so the next export "
        "re-batches the rest.")
    assert workflow.set_aside() == {"cells-train": {"c0002": "skipped in G0001"}}
    out = rounds.export()
    assert round_ids(out["folder"]) == ["G0003"] and store.load_manifest("G0003")["cell_ids"] == ["c0001"]

def test_a_numbered_refused_line_that_cannot_apply_counts_as_a_bare_one(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(3))
    rounds.export()                                                  # L0001: wc00-wc02
    path = write_file(tmp_path, "r1.txt", "REFUSED,L0001,9", "REFUSED,L0001,item 2", "REFUSED,L0001,0")
    assert cli.main(["import", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "L0001: the chatbot refused it (a REFUSED line); still open, so in the next export.",
        "  REFUSED,L0001,9: L0001 has 3 items, numbered 1 to 3; there is no 9; it sets nothing aside.",
        "  REFUSED,L0001,item 2: 'item 2' is not a number; it sets nothing aside.",
        "  REFUSED,L0001,0: L0001 has 3 items, numbered 1 to 3; there is no 0; it sets nothing aside.",
        "Totals: 0 stored, 0 refused, 1 refused by the chatbot, 0 exported but absent from the file, 0 unknown ids."]
    assert events("import")[0]["chatbot_refused"] == ["L0001"]
    out = rounds.export()                                            # one refusal so far
    assert (out["abandoned"], round_ids(out["folder"])) == ([], ["L0001"])
    rounds.import_file(write_file(tmp_path, "r2.txt", "REFUSED,L0001,7"))
    out = rounds.export()                                            # the second: abandoned, nothing set aside
    assert (out["abandoned"], round_ids(out["folder"])) == (["L0001"], ["L0002"])
    assert workflow.set_aside() == {} and store.read_set_aside() == []
    assert store.load_manifest("L0002")["item_ids"] == store.load_manifest("L0001")["item_ids"]

def test_nothing_to_export_once_every_phase_is_complete(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(2))
    for _ in range(5):
        folder = rounds.export()["folder"]
        if folder is None:
            break
        rounds.import_file(write_file(tmp_path, f"{folder.name}.txt", *[reply(b) for b in round_ids(folder)]))
    out = rounds.export()
    assert (out["folder"], out["complete"], out["waiting"]) == (None, True, {})
    assert cli.main(["export"]) == 0 and capsys.readouterr().out == "Nothing to export: every phase is complete.\n"
    with pytest.raises(workflow.AllDone):
        workflow.next_batch()

# import

def test_import_one_file_with_noise_copies_an_unknown_id_and_a_missing_batch(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, GEN_TRAIN, LABEL_REAL)
    store.freeze_records("cells-train", [cell_to_dict(c) for c in SMOKE_CELLS])
    store.freeze_pool("real-train", items(12))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    assert round_ids(rounds.export()["folder"]) == ["G0001", "L0001", "L0002", "L0003", "L0004"]
    good = "1,0,asking,specific_info\n2,1,doing,computer_programming\n3,0,expressing,greetings_and_chitchat\nEND,3"
    text = "\n".join([
        f"MODEL: {MODEL}",
        "Here are the replies.",
        "```",
        SMOKE_GEN_REPLY.replace("gen-smoke-test-1", "G0001").rstrip("\n"),
        "```",
        "Claude said: sure, here is the next one.",
        "```csv",
        "BATCH,L0001", good,
        "```",
        "REFUSED,L0002",
        "`BATCH,L0003`  ", good,                            # the good copy of L0003
        "BATCH,L0042", "1,0,asking,specific_info", "END,1",      # a batch this data dir never made
        "  BATCH,L0003", "1,0,asking,specific_info", "END,3",   # its last copy, cut short: refused
        ""])
    path = tmp_path / "replies.txt"
    path.write_bytes(text.replace("\n", "\r\n").encode("utf-8"))
    assert cli.main(["import", str(path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    (copy,) = (tmp_path / "imports").iterdir()
    assert re.fullmatch(r"\d{8}T\d{6}Z-replies\.txt", copy.name) and copy.read_bytes() == path.read_bytes()
    assert printed == [
        f"Labeller: {MODEL}, from the file's MODEL: line.",
        f"The file is kept as {copy}.",
        "G0001: 2 of 2 cells accepted, 8 chats added.",
        "L0001: 3 of 3 items labelled.",
        "L0002: the chatbot refused it (a REFUSED line); still open, so in the next export.",
        "L0003: 3 of 3 items labelled, from copy 1 of 2.",
        "  Copy 2 was not stored: rows stop at 1 of 3: the chatbot may have skipped an item and renumbered the rest, "
        "so no row can be trusted.",
        "L0042: unknown batch; nothing stored.",
        "Totals: 3 stored, 0 refused, 1 refused by the chatbot, 1 exported but absent from the file (still open, so in "
        "the next export: L0004), 1 unknown id (L0042).",
    ]
    assert {l.labeller for l in store.read_labels()} == {MODEL} and len(store.read_labels()) == 6
    assert store.load_manifest("G0001")["generator"] == MODEL and len(store.read_pool("synthetic-train")) == 8
    assert store.open_batches() == ["L0002", "L0004"]
    replies = tmp_path / "replies"                                   # the refused copy, its BATCH line cleaned
    assert (replies / "L0003.replaced-1.txt").read_bytes() == b"BATCH,L0003\r\n1,0,asking,specific_info\r\nEND,3\r\n"
    # A piece runs to the next BATCH line, fence and all, but without the user's REFUSED line.
    assert (replies / "L0001.txt").read_bytes() == ("BATCH,L0001\n" + good + "\n```\n").replace("\n", "\r\n").encode()
    (event,) = events("import")
    assert event.pop("at") and event == {
        "event": "import", "file": str(path), "copy": str(copy), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "labeller": MODEL, "counts": True,
        "stored": ["G0001", "L0001", "L0003"], "refused": {}, "not_stored": {}, "chatbot_refused": ["L0002"],
        "set_aside": {}, "notes": {}, "absent": ["L0004"], "unknown": ["L0042"], "closed": [], "abandoned": []}

def test_the_same_file_imported_again_is_refused(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(3))
    rounds.export()
    path = write_file(tmp_path, "r1.txt", label_reply("L0001", rows=1))     # refused: rows stop at 1 of 3
    rounds.import_file(path)
    (event,) = events("import")
    assert event["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    again = tmp_path / "copy-of-r1.txt"                                     # the same bytes under another name
    again.write_bytes(path.read_bytes())
    with pytest.raises(ValueError) as refused:
        rounds.import_file(again)
    assert str(refused.value) == (f"{again} was imported already, at {event['at']} (kept as {event['copy']}): "
                                  "importing it again would count it twice")
    assert len(events("import")) == 1 and len(list((tmp_path / "imports").iterdir())) == 1
    assert rounds.export()["abandoned"] == []                               # refused at one import, not two

def test_an_import_that_stops_halfway_can_be_run_again(tmp_path, monkeypatch):
    # The sha256 is logged only when an import completes.
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    rounds.export()                                                         # L0001, L0002
    path = write_file(tmp_path, "r1.txt", label_reply("L0001"), label_reply("L0002"))
    real = workflow.ingest
    def stop_at_l0002(text, labeller):
        if text.startswith("BATCH,L0002"):
            raise RuntimeError("stopped halfway")
        return real(text, labeller)
    monkeypatch.setattr(workflow, "ingest", stop_at_l0002)
    with pytest.raises(RuntimeError):
        rounds.import_file(path)
    assert events("import") == [] and store.open_batches() == ["L0002"]
    monkeypatch.setattr(workflow, "ingest", real)
    out = rounds.import_file(path)
    assert [(o["batch_id"], o["outcome"]) for o in out["outcomes"]] == [("L0001", "closed"), ("L0002", "stored")]

def test_an_import_that_names_no_batch_out_does_not_count_as_the_round_coming_back(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    rounds.export()                                                         # round 1: L0001, L0002
    out = rounds.import_file(write_file(tmp_path, "r1.txt", label_reply("L0001"), label_reply("L0002", rows=1)))
    assert events("import")[0]["counts"] and [o["outcome"] for o in out["outcomes"]] == ["stored", "refused"]
    # A second file for round 1: round 1 came back already, so nothing in this file is out, and its refusal of L0002
    # does not count.
    rounds.import_file(write_file(tmp_path, "r1b.txt", label_reply("L0002", rows=2)))
    assert not events("import")[1]["counts"]
    out = rounds.export()                                                   # round 2: L0002 again, refused once
    assert (out["abandoned"], round_ids(out["folder"])) == ([], ["L0002"])
    # A stray file that names only a closed and an unknown batch: round 2 stays out.
    stray = write_file(tmp_path, "stray.txt", label_reply("L0001"), "BATCH,L0042\n1,0,asking,specific_info\nEND,1")
    assert cli.main(["import", str(stray)]) == 0
    assert capsys.readouterr().out.splitlines()[-2:] == [
        "Totals: 0 stored, 0 refused, 0 refused by the chatbot, 1 exported but absent from the file (still open: "
        "L0002), 1 unknown id (L0042), 1 stored before (L0001).",
        "This file names no batch that is out (exported since the last import that counted), so it does not count as "
        "a round coming back: the batches out stay out, and no refusal in it counts toward abandoning."]
    assert not events("import")[2]["counts"]
    assert rounds.export()["waiting"] == {2: ["L0002"]}

def test_a_batch_whose_every_copy_is_refused_stays_open_and_counts_once(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(3))
    rounds.export()
    path = write_file(tmp_path, "r1.txt", label_reply("L0001", rows=1), "BATCH,L0001\nnope\nEND,3")
    assert cli.main(["import", str(path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[2:] == [
        "L0001: refused, so nothing is stored; still open, so in the next export.",
        "  Copy 2: no line is a row of the form n,work,intent,topic, so the chatbot did not answer in the asked format; "
        "the first line after the BATCH line is line 2: nope.",
        "  Copy 1: rows stop at 1 of 3: the chatbot may have skipped an item and renumbered the rest, so no row can be "
        "trusted.",
        "Totals: 0 stored, 1 refused, 0 refused by the chatbot, 0 exported but absent from the file, 0 unknown ids.",
    ]
    assert list(events("import")[0]["refused"]) == ["L0001"] and store.open_batches() == ["L0001"]
    assert rounds.export()["abandoned"] == []                        # one import refused it, not two

def test_when_the_last_copy_is_good_it_is_stored_and_the_others_are_left_unused(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(3))
    rounds.export()
    path = write_file(tmp_path, "r1.txt", label_reply("L0001"), label_reply("L0001").replace(",0,", ",1,"))
    assert cli.main(["import", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:4] == [
        "L0001: 3 of 3 items labelled, from copy 2 of 2.",
        "  Copy 1 was left unused, since a later copy was stored."]
    assert {l.work for l in store.read_labels()} == {"work"} and not (tmp_path / "replies" / "L0001.replaced-1.txt").exists()

def test_a_label_batch_whose_labels_an_interrupted_ingest_stored_is_to_be_abandoned(tmp_path, monkeypatch, capsys):
    # After a crash between storing a label batch's labels and closing it, its reply cannot be stored again. That is
    # no fault of the reply, so it never counts toward abandoning; the summary says to abandon the batch by hand.
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(3))
    rounds.export()
    real_close = store.close_batch
    def crash(*args, **kwargs):
        monkeypatch.setattr(store, "close_batch", real_close)
        raise RuntimeError("crash between storing the labels and closing the batch")
    monkeypatch.setattr(store, "close_batch", crash)
    with pytest.raises(RuntimeError):
        workflow.ingest(label_reply("L0001"))
    for k in (1, 2):
        path = write_file(tmp_path, f"r{k}.txt", f"Take {k}.", label_reply("L0001"))
        assert cli.main(["import", str(path)]) == 0
        assert capsys.readouterr().out.splitlines()[2:4] == [
            "L0001: its labels were stored by an ingest or import that stopped before closing it, so this reply is "
            "not stored; abandon it (./bin/paste abandon L0001), and its labels stay.",
            "Totals: 0 stored, 0 refused, 0 refused by the chatbot, 0 exported but absent from the file, 0 unknown ids, "
            "1 not stored for another reason (L0001)."]
        assert rounds.export()["abandoned"] == []
    assert events("import")[-1]["not_stored"] == {"L0001": ["wc00 already has a label from batch L0001"]}

def test_absent_names_only_the_batches_an_export_sent_out(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    rounds.export()                                                  # L0001, L0002
    assert rounds.import_file(write_file(tmp_path, "r1.txt", label_reply("L0001")))["absent"] == ["L0002"]
    workflow.abandon("L0002")
    workflow.next_batch()                                            # L0003, made one at a time
    assert rounds.import_file(write_file(tmp_path, "r2.txt", "REFUSED,L0002"))["absent"] == []

def test_closed_and_abandoned_batches_are_reported_and_left_alone(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    rounds.export()                                                  # L0001, L0002
    workflow.ingest(label_reply("L0001"))
    workflow.abandon("L0002")
    labels = store.read_labels()
    # REFUSED lines, bare or numbered, for a closed, an abandoned and an unknown batch change nothing either.
    path = write_file(tmp_path, "late.txt", label_reply("L0001"), label_reply("L0002"), "REFUSED,L0001",
                      "REFUSED,L0001,1", "REFUSED,L0002,1", "REFUSED,L0042,1")
    assert cli.main(["import", str(path)]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[2:5] == ["L0001: its reply was stored before; nothing more is stored.",
                            "L0002: the batch was abandoned; nothing is stored.",
                            "L0042: unknown batch; nothing stored."]
    assert store.read_labels() == labels and store.read_set_aside() == []
    event = events("import")[0]
    assert (event["closed"], event["abandoned"], event["stored"]) == (["L0001"], ["L0002"], [])
    # The same with no reply in the file: the lines alone change nothing either.
    assert cli.main(["import", str(write_file(tmp_path, "late2.txt", "REFUSED,L0001,1", "REFUSED,L0002,2"))]) == 0
    assert capsys.readouterr().out.splitlines()[2:4] == ["L0001: its reply was stored before; nothing more is stored.",
                                                         "L0002: the batch was abandoned; nothing is stored."]
    assert store.read_set_aside() == [] and events("import")[1]["set_aside"] == {}

def test_a_file_of_only_refused_lines(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    rounds.export()
    path = write_file(tmp_path, "refused.txt", "REFUSED,L0001\r\n  `REFUSED,L0002`")
    assert cli.main(["import", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[2:] == [
        "L0001: the chatbot refused it (a REFUSED line); still open, so in the next export.",
        "L0002: the chatbot refused it (a REFUSED line); still open, so in the next export.",
        "Totals: 0 stored, 0 refused, 2 refused by the chatbot, 0 exported but absent from the file, 0 unknown ids."]
    assert store.open_batches() == ["L0001", "L0002"] and not (tmp_path / "replies").exists()

@pytest.mark.parametrize("text, message", [
    ("MODEL: Claude Sonnet 4.5\n\nno reply here\n```\n", "has no BATCH, line and no REFUSED, line, so it holds no reply"),
    ("BATCH,L0001\n1,0,asking,specific_info\nEND,1\n", "the file has no MODEL: line; add it or pass --labeller"),
    ("MODEL:\nBATCH,L0001\n1,0,asking,specific_info\nEND,1\n", "the file has no MODEL: line; add it or pass --labeller"),
    ("a title\nMODEL: Claude Sonnet 4.5\nBATCH,L0001\n1,0,asking,specific_info\nEND,1\n",
     "the file has no MODEL: line; add it or pass --labeller"),
])
def test_a_file_without_a_reply_or_a_model_name_is_refused_and_nothing_is_written(tmp_path, monkeypatch, text, message):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(1))
    rounds.export()
    path = tmp_path / "r.txt"
    path.write_text(text, encoding="utf-8")
    before = store.read_round_events()
    with pytest.raises(ValueError, match=re.escape(message)):
        rounds.import_file(path)
    assert store.read_round_events() == before and not (tmp_path / "imports").exists()
    assert store.open_batches() == ["L0001"] and not (tmp_path / "replies").exists()

def test_the_labeller_comes_from_the_model_line_or_from_the_option(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(6))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=3)
    rounds.export()
    # A byte order mark, a blank line, backticks and spaces around the MODEL line, and any case.
    path = tmp_path / "r1.txt"
    path.write_bytes(("﻿\n  `model:  chatgpt.com GPT-5.2 Instant `\n" + label_reply("L0001") + "\n").encode("utf-8"))
    assert rounds.import_file(path)["labeller"] == MODEL
    out = rounds.import_file(write_file(tmp_path, "r2.txt", label_reply("L0002")), labeller="Sonnet 4.5 ")
    assert out["labeller"] == "Sonnet 4.5"
    assert [l.labeller for l in store.read_labels()] == [MODEL] * 3 + ["Sonnet 4.5"] * 3
    with pytest.raises(ValueError, match="the labeller name is blank"):
        rounds.import_file(write_file(tmp_path, "r3.txt", "REFUSED,L0001"), labeller="  ")

def test_a_file_that_is_not_utf8_is_refused(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(1))
    path = tmp_path / "r.txt"
    path.write_bytes(b"MODEL: x\nBATCH,L0001\n\xff\n")
    with pytest.raises(ValueError, match=f"{re.escape(str(path))} is not UTF-8 text"):
        rounds.import_file(path)
    assert not (tmp_path / "imports").exists()

def test_cli_import_refuses_in_one_line(tmp_path, monkeypatch, capsys):
    use_phases(tmp_path, monkeypatch, LABEL_REAL)
    store.freeze_pool("real-train", items(1))
    rounds.export()
    path = write_file(tmp_path, "r.txt", label_reply("L0001"), model=None)
    assert cli.main(["import", str(path)]) == 1
    assert capsys.readouterr().err == "the file has no MODEL: line; add it or pass --labeller\n"
    assert cli.main(["import", str(path), "--labeller", "Sonnet 4.5"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "Labeller: Sonnet 4.5, from --labeller."

def test_cli_export_prints_the_batches_by_phase_and_kind(small, tmp_path, capsys):
    assert cli.main(["export"]) == 0
    chars = sum(len(store.paste_path(b).read_text(encoding="utf-8")) for b in store.batch_ids())
    assert capsys.readouterr().out == (
        f"Round 1: 5 batches, {chars:,} characters, in {tmp_path / 'exports' / 'round-1'}\n"
        "  gen-train: 2 generator batches\n"
        "  label-train: 3 label batches\n"
        "Open RUN.html from that folder in Chrome, and paste INSTRUCTIONS.md into Claude in Chrome. At the end the page "
        "downloads round-1-replies-5-of-5.md; read it with ./bin/paste import FILE.\n")
    # G0002, L0002 and L0003 go again; G0001's 8 chats give 4 new label batches, one version of each cell a batch.
    rounds.import_file(write_file(tmp_path, "r1.txt", gen_reply("G0001"), label_reply("L0001")))
    assert cli.main(["export", "--out", str(tmp_path / "r2")]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Round 2: 7 batches, ") and f"characters, in {tmp_path / 'r2'}\n" in out
    assert ("  gen-train: 1 generator batch, from an earlier round\n"
            "  label-train: 6 label batches, 2 of them from earlier rounds\n") in out

# T10-b and the whole cycle

def test_rounds_run_from_a_fresh_setup_to_all_done(tmp_path, monkeypatch):
    use_phases(tmp_path, monkeypatch,
               GEN_TRAIN, {"name": "label-train", "kind": "label", "pools": {"real-train": 6, "synthetic-train": "all"}},
               GEN_TEST, {"name": "label-test", "kind": "label", "pools": {"real-test": 5, "synthetic-test": "all"}})
    store.freeze_records("cells-train", [cell_to_dict(c) for c in cells(3)])
    store.freeze_records("cells-test", [cell_to_dict(c) for c in cells(2, "t")])
    pool = items(10)
    chosen = store.repeat_set(pool)
    store.freeze_pool("real-train", sorted(pool, key=lambda item: item.item_id not in chosen))   # its repeat gets labelled
    store.freeze_pool("real-test", items(8, "rt"))
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=4, gen_cells_per_batch=2)
    made = []
    for k in range(1, 8):
        out = rounds.export()
        if out["folder"] is None:
            break
        assert out["round"] == k
        made.append([store.load_manifest(b) for b in round_ids(out["folder"])])
        rounds.import_file(write_file(tmp_path, f"round-{k}.txt", *[reply(b) for b in round_ids(out["folder"])]))
    else:
        pytest.fail("the rounds did not end")
    assert out["complete"] and len(made) == 3
    with pytest.raises(workflow.AllDone):
        workflow.next_batch()
    first, second, third = made
    assert {(r["kind"], r["pool"]) for r in first} == {("gen", "synthetic-train"), ("gen", "synthetic-test"),
                                                       ("label", "real-train"), ("label", "real-test")}
    new_items = {r["pool"] for r in second if r["kind"] == "label" and not r["repeat_ids"]}
    assert new_items == {"synthetic-train", "synthetic-test"}
    assert any(r["pool"] == "real-train" and r["repeat_ids"] for r in second) and all(r["kind"] == "label" for r in second)
    assert all(r["item_ids"] == r["repeat_ids"] for r in third)      # the synthetic chats' repeats
    labels = store.read_labels()
    first_labels = {l.item_id for l in labels if not l.is_repeat}
    for name, n in (("real-train", 6), ("real-test", 5), ("synthetic-train", 12), ("synthetic-test", 8)):
        ids = {i.item_id for i in store.read_pool(name)}
        assert len(ids & first_labels) == n, name
        assert {l.item_id for l in labels if l.is_repeat} & ids == store.repeat_set(store.read_pool(name)) & first_labels


# The runner page (train/runner/): its logic has node tests, and its file imports whole.

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")


@needs_node
def test_the_runner_core_passes_its_node_tests():
    done = subprocess.run([NODE, "--test", str(t.REPO_ROOT / "train" / "runner")], capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr


@needs_node
def test_a_round_run_through_the_runner_page_comes_back_whole(small, tmp_path):
    """The batches inside an exported RUN.html, each given a good reply through the page's own logic, make a file that
    imports with nothing refused, absent or unknown, and the page's script parses."""
    folder = rounds.export()["folder"]
    out = tmp_path / "replies.md"
    done = subprocess.run([NODE, str(t.REPO_ROOT / "train" / "tests" / "runner_e2e.mjs"), str(folder / "RUN.html"), str(out),
                           MODEL], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["L0001", "G0001", "G0002", "L0002", "L0003"]     # a largest label batch first
    imported = rounds.import_file(out)
    assert imported["labeller"] == MODEL
    (event,) = events("import")
    assert sorted(event["stored"]) == sorted(round_ids(folder))
    assert (event["refused"], event["chatbot_refused"], event["absent"], event["unknown"]) == ({}, [], [], [])
    page = (folder / "RUN.html").read_text(encoding="utf-8")
    script = tmp_path / "page.js"
    script.write_text(page.rsplit("<script>", 1)[1].split("</script>")[0], encoding="utf-8")
    check = subprocess.run([NODE, "--check", str(script)], capture_output=True, text=True)
    assert check.returncode == 0, check.stderr



def test_refresh_runner_rewrites_the_page_and_instructions_and_keeps_the_round_key(small, tmp_path, monkeypatch, capsys):
    folder = rounds.export()["folder"]
    page, instructions = (folder / "RUN.html").read_bytes(), (folder / "INSTRUCTIONS.md").read_bytes()
    assert rounds.refresh_runner() == folder
    assert (folder / "RUN.html").read_bytes() == page and (folder / "INSTRUCTIONS.md").read_bytes() == instructions
    # A changed ui.js reaches the round, with the same batches and the same round key (round and created_at).
    runner = tmp_path / "runner"
    runner.mkdir()
    for name in ("page.html", "core.mjs", "ui.js"):
        (runner / name).write_text((t.REPO_ROOT / "train" / "runner" / name).read_text(encoding="utf-8"), encoding="utf-8")
    (runner / "ui.js").write_text("// fixed\n" + (runner / "ui.js").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(rounds, "RUNNER_DIR", runner)
    assert cli.main(["refresh-runner", "--round", "1"]) == 0
    assert capsys.readouterr().out.startswith(f"Wrote RUN.html and INSTRUCTIONS.md again in {folder}.")
    new = (folder / "RUN.html").read_text(encoding="utf-8")
    assert "// fixed\n" in new and new.replace("// fixed\n", "", 1) == page.decode("utf-8")
    assert sorted(p.name for p in folder.iterdir()) == ["ALL.md", "INSTRUCTIONS.md", "RUN.html", "batches", "round.json"]
    with pytest.raises(ValueError, match="round 2 was never exported"):
        rounds.refresh_runner(2)


@needs_node
@pytest.mark.skipif(not os.environ.get("CHATCLS_PLAYWRIGHT"), reason="set CHATCLS_PLAYWRIGHT to a package.json whose node_modules hold playwright")
def test_the_runner_page_works_in_a_browser(small, tmp_path):
    """train/runner/browser_check.mjs on an exported RUN.html: clipboard both ways, one batch at a time, the next batch
    copied after a stored reply, a second open and a second tab, a reload, release, the download, and no text shown."""
    folder = rounds.export()["folder"]
    done = subprocess.run([NODE, str(t.REPO_ROOT / "train" / "runner" / "browser_check.mjs"), str(folder / "RUN.html"), str(tmp_path)],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr

