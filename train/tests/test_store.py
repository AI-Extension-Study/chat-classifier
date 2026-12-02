# test_store.py  (conftest.py's autouse fixture sets CHATCLS_DATA to tmp_path)
import dataclasses, hashlib, json, pytest
from chatcls import store
from chatcls.items import Item, Turn
from chatcls.taxonomy import REPO_ROOT

def items(n, prefix="i"):
    return [Item(f"{prefix}{k}", "wildchat", "chatgpt", (Turn("user", f"q{k}"),)) for k in range(n)]

def test_freeze_twice_refused_and_hashed(tmp_path):
    p = store.freeze_pool("real-test", items(3))
    before = p.read_bytes()
    with pytest.raises(store.PoolExists):
        store.freeze_pool("real-test", items(4))
    assert p.read_bytes() == before
    assert len(json.loads((tmp_path / "MANIFEST.json").read_text())["pools"]["real-test"]["sha256"]) == 64

def test_append_refuses_duplicate_ids():
    store.append_pool_items("synthetic-train", items(2))
    with pytest.raises(ValueError):
        store.append_pool_items("synthetic-train", items(1))

def test_save_reply_twice_refused():
    store.save_reply("L0001", "a")
    with pytest.raises(store.AlreadyIngested):
        store.save_reply("L0001", "b")
    store.save_reply("L0001", "c", replace=True)

def test_batch_ids_count_per_kind():
    store.save_batch(store.next_batch_id("label"), "x", {"kind": "label"})
    assert store.next_batch_id("label") == "L0002" and store.next_batch_id("gen") == "G0001"

def test_repeat_set_is_five_percent_and_stable():
    pool = items(100)
    assert len(store.repeat_set(pool)) == 5 and store.repeat_set(pool) == store.repeat_set(list(reversed(pool)))

def test_due_repeats_waits_three_batches():
    pool = items(100); rid = sorted(store.repeat_set(pool))[0]
    first = store.LabelRecord(rid, "L0001", 1, "work", "asking", "specific_info", "seeking_information", "chatgpt-medium", "t", False)
    assert rid not in store.due_repeats(pool, [first], current_seq=3)
    assert rid in store.due_repeats(pool, [first], current_seq=4)
    again = store.LabelRecord(rid, "L0004", 2, "work", "asking", "specific_info", "seeking_information", "chatgpt-medium", "t", True)
    assert rid not in store.due_repeats(pool, [first, again], current_seq=9)

# The tests below pin the store's own guards: no half-written file, no change to a frozen pool,
# no bad or doubled label, no reused batch id, no lost reply.

def test_data_dir_defaults_to_the_repo(tmp_path, monkeypatch):
    assert store.data_dir() == tmp_path
    monkeypatch.delenv("CHATCLS_DATA")
    assert store.data_dir() == REPO_ROOT / "data"

def test_reports_dir_defaults_to_the_repo(monkeypatch):
    # conftest.py points it at a folder of its own in every test, so no test reads or writes the committed reports/.
    assert store.reports_dir() != REPO_ROOT / "reports" and store.reports_dir().is_dir()
    monkeypatch.delenv("CHATCLS_REPORTS")
    assert store.reports_dir() == REPO_ROOT / "reports"

def test_a_versions_record_is_the_model_sha256_in_its_metrics():
    assert store.recorded_sha256(1) is None                      # no reports/v1/metrics.json
    metrics = store.reports_dir() / "v1" / "metrics.json"
    metrics.parent.mkdir()
    metrics.write_text(json.dumps({"model": {"file": "v1-x.bin", "sha256": "ab" * 32}, "passes": False}))
    assert store.recorded_sha256(1) == "ab" * 32 and store.recorded_sha256(2) is None
    # A record that names no sha256 is refused, never read as no record.
    for broken in ("{", json.dumps({"model": {"file": "v1-x.bin"}}), json.dumps([1])):
        metrics.write_text(broken)
        with pytest.raises(ValueError, match="names no model sha256"):
            store.recorded_sha256(1)

def test_frozen_pool_reads_back_and_its_hash_is_the_file(tmp_path):
    p = store.freeze_pool("real-test", items(3))
    assert p == tmp_path / "pools" / "real-test.jsonl" and store.read_pool("real-test") == items(3)
    entry = json.loads((tmp_path / "MANIFEST.json").read_text())["pools"]["real-test"]
    assert entry == {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": 3}

def test_failed_freeze_leaves_no_file(tmp_path):
    # A lone surrogate cannot be encoded as UTF-8, so writing the third line fails. A direct write
    # would leave a two-line pool that reads back without complaint.
    bad = items(2) + [Item("i2", "wildchat", "chatgpt", (Turn("user", "\ud800"),))]
    with pytest.raises(UnicodeEncodeError):
        store.freeze_pool("real-test", bad)
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []
    store.freeze_pool("real-test", items(2))

def test_failed_append_keeps_the_pool(tmp_path):
    store.append_pool_items("synthetic-train", items(2))
    p = tmp_path / "pools" / "synthetic-train.jsonl"
    before = p.read_bytes()
    bad = items(1, "j") + [Item("j1", "synthetic", "gemini", (Turn("user", "\ud800"),))]
    with pytest.raises(UnicodeEncodeError):
        store.append_pool_items("synthetic-train", bad)
    assert p.read_bytes() == before and [x.name for x in p.parent.iterdir()] == ["synthetic-train.jsonl"]

def test_append_keeps_old_bytes_and_refuses_ids_repeated_within_a_call(tmp_path):
    store.append_pool_items("synthetic-train", items(2))
    before = (tmp_path / "pools" / "synthetic-train.jsonl").read_bytes()
    store.append_pool_items("synthetic-train", items(2, "j"))
    assert (tmp_path / "pools" / "synthetic-train.jsonl").read_bytes().startswith(before)
    assert [i.item_id for i in store.read_pool("synthetic-train")] == ["i0", "i1", "j0", "j1"]
    with pytest.raises(ValueError):
        store.append_pool_items("synthetic-train", items(1, "k") * 2)

def test_frozen_pool_takes_no_appends():
    p = store.freeze_pool("real-test", items(3))
    before = p.read_bytes()
    with pytest.raises(store.PoolExists):
        store.append_pool_items("real-test", items(1, "j"))
    assert p.read_bytes() == before

def test_freeze_refuses_repeated_ids_and_empty_pools(tmp_path):
    with pytest.raises(ValueError):
        store.freeze_pool("real-test", items(2) + items(1))
    with pytest.raises(ValueError):
        store.freeze_pool("real-test", [])
    assert not (tmp_path / "pools" / "real-test.jsonl").exists()

def test_lost_pool_is_rebuilt_only_as_it_was():
    # MANIFEST.json is committed and data/ is not, so a pool file can go missing while its hash stays.
    store.freeze_pool("real-test", items(3)).unlink()
    with pytest.raises(store.PoolExists):
        store.freeze_pool("real-test", items(4))
    store.freeze_pool("real-test", items(3))
    assert store.read_pool("real-test") == items(3)

def test_records_freeze_like_pools(tmp_path):
    rows = [{"cell_id": "tr00001", "style": "a line\u2028separator"}, {"cell_id": "tr00002", "style": "x"}]
    p = store.freeze_records("cells-train", rows)
    assert store.read_records("cells-train") == rows
    with pytest.raises(store.PoolExists):
        store.freeze_records("cells-train", rows[:1])
    pools = json.loads((tmp_path / "MANIFEST.json").read_text())["pools"]
    assert pools["cells-train"] == {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "n": 2}

def test_record_manifest_merges_and_leaves_pools_alone(tmp_path):
    store.freeze_pool("real-test", items(3))
    store.record_manifest("wildchat", {"revision": "abc", "rows": 10})
    store.record_manifest("wildchat", {"rows": 12})
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert manifest["wildchat"] == {"revision": "abc", "rows": 12} and "real-test" in manifest["pools"]
    with pytest.raises(ValueError):
        store.record_manifest("pools", {"real-test": {"sha256": "0" * 64}})

def label(item_id, batch_id="L0001", repeat=False, **changes):
    record = store.LabelRecord(item_id, batch_id, 1, "work", "asking", "specific_info",
                               "seeking_information", "chatgpt-medium", "t", repeat)
    return dataclasses.replace(record, **changes)

def test_labels_append_and_read_back():
    assert store.read_labels() == []
    store.append_labels([label("a"), label("b")])
    store.append_labels([label("a", "L0004", repeat=True)])
    assert store.read_labels() == [label("a"), label("b"), label("a", "L0004", repeat=True)]

def test_an_items_first_label_is_its_first_record_that_is_not_a_repeat():
    # a's repeat is written before its first label, and a later batch labels a again; b has a repeat only.
    records = [label("a", "L0001", repeat=True), label("a", "L0002", intent="doing"), label("c", "L0002"),
               label("a", "L0003", intent="expressing"), label("b", "L0004", repeat=True)]
    assert store.first_labels(records) == {"a": records[1], "c": records[2]}
    assert store.first_labels([]) == {}

def test_bad_or_doubled_labels_refused_whole(tmp_path):
    store.append_labels([label("a")])
    before = (tmp_path / "labels.jsonl").read_bytes()
    for bad in ([label("c"), label("d", topic_group="writing")],     # Table 3 puts specific_info elsewhere
                [label("c"), label("d", intent="Asking")],            # stored lowercase, as parsed
                [label("c"), label("d", work="1")],
                [label("c"), label("d", topic="weather")],
                [label("c"), label("d", is_repeat="no")],
                [label("c"), label("d", batch_id="G0001")],           # not a label batch
                [label("c"), label("c")],                             # one item twice in one batch
                [label("c"), label("a")]):                            # already stored
        with pytest.raises(ValueError):
            store.append_labels(bad)
    assert (tmp_path / "labels.jsonl").read_bytes() == before

def test_batch_lifecycle(tmp_path):
    store.save_batch("L0001", "paste one", {"kind": "label", "item_ids": ["a"]})
    store.save_batch("L0002", "paste two", {"kind": "label"})
    assert (tmp_path / "batches" / "L0001.txt").read_text() == "paste one"
    assert store.load_manifest("L0001") == {"kind": "label", "item_ids": ["a"]}
    assert store.open_batches() == ["L0001", "L0002"]
    store.close_batch("L0001", "2026-11-30T15:00:00+00:00")
    store.abandon_batch("L0002")
    assert store.open_batches() == []
    assert store.load_manifest("L0001")["ingested_at"] == "2026-11-30T15:00:00+00:00"
    assert store.load_manifest("L0002")["abandoned_at"] and store.next_batch_id("label") == "L0003"
    with pytest.raises(store.AlreadyIngested):
        store.abandon_batch("L0001")
    with pytest.raises(ValueError):
        store.close_batch("L0002", "2026-11-30T16:00:00+00:00")
    with pytest.raises(FileExistsError):
        store.save_batch("L0001", "paste again", {"kind": "label"})
    with pytest.raises(KeyError):
        store.load_manifest("L0042")

def test_replaced_replies_are_kept(tmp_path):
    store.save_reply("L0001", "first")
    store.save_reply("L0001", "second", replace=True)
    assert store.save_reply("L0001", "third", replace=True).read_text() == "third"
    kept = [(tmp_path / "replies" / f"L0001.replaced-{k}.txt").read_text() for k in (1, 2)]
    assert kept == ["first", "second"]

def test_names_cannot_leave_the_data_dir():
    for bad in ("../L0001", "L0001/../L0002", "L1", "gen-smoke-test-1"):
        with pytest.raises(ValueError):
            store.save_reply(bad, "x")
        with pytest.raises(store.UnknownBatch):
            store.load_manifest(bad)
    with pytest.raises(ValueError):
        store.freeze_pool("../real-test", items(1))

def test_repeat_share_is_exact():
    assert len(store.repeat_set(items(100), share=0.07)) == 7      # ceil(0.07 * 100) is 8 in floats

def test_a_pool_never_frozen_and_never_written_reads_as_empty_only_when_asked():
    assert store.read_pool("synthetic-train", missing_ok=True) == []
    with pytest.raises(FileNotFoundError):
        store.read_pool("synthetic-train")
    store.freeze_pool("real-train", items(2)).unlink()     # frozen, then its file lost: that is never "empty"
    with pytest.raises(FileNotFoundError):
        store.read_pool("real-train", missing_ok=True)

def test_closing_adds_fields_in_the_same_write():
    store.save_batch("G0001", "paste", {"kind": "gen", "cell_ids": ["c1", "c2"]})
    for clash in ({"cell_ids": []}, {"ingested_at": "t0"}, {"abandoned_at": "t0"}):
        with pytest.raises(ValueError):
            store.close_batch("G0001", "t1", clash)           # what the batch was made with stays as it was
    assert store.open_batches() == ["G0001"]
    store.close_batch("G0001", "t1", {"accepted_cell_ids": ["c1"], "skips": [["c2", "claude"]]})
    assert store.load_manifest("G0001") == {"kind": "gen", "cell_ids": ["c1", "c2"], "accepted_cell_ids": ["c1"],
                                            "skips": [["c2", "claude"]], "ingested_at": "t1"}
    store.save_batch("L0001", "paste one", {"kind": "label"})
    assert store.batch_ids() == ["G0001", "L0001"] and store.open_batches() == ["L0001"]
    assert store.paste_path("L0001").read_text() == "paste one"

def test_set_aside_records_append_and_read_back(tmp_path):
    assert store.read_set_aside() == []
    rec = {"pool": "real-train", "id": "wc00", "set_aside": True, "strikes": 0, "batch_id": "L0001", "n": 1, "at": "t"}
    back = {**rec, "set_aside": False, "strikes": 2, "batch_id": None, "n": None}
    store.append_set_aside([rec])
    before = (tmp_path / "set_aside.jsonl").read_bytes()
    store.append_set_aside([back])
    assert (tmp_path / "set_aside.jsonl").read_bytes().startswith(before)
    assert store.read_set_aside() == [rec, back]
    before = (tmp_path / "set_aside.jsonl").read_bytes()
    for bad in ({**rec, "set_aside": "yes"}, {**rec, "strikes": -1}, {**rec, "strikes": True}, {**rec, "pool": "../x"},
                {**rec, "id": ""}, {**rec, "batch_id": "../L0001"}, {k: v for k, v in rec.items() if k != "at"}):
        with pytest.raises(ValueError):
            store.append_set_aside([rec, bad])       # one bad record means none is written
    assert (tmp_path / "set_aside.jsonl").read_bytes() == before

def test_a_frozen_pool_whose_bytes_changed_is_refused(tmp_path):
    p = store.freeze_pool("real-test", items(3))
    recorded = hashlib.sha256(p.read_bytes()).hexdigest()
    p.write_bytes(p.read_bytes().replace(b'"q1"', b'"q9"'))
    with pytest.raises(store.PoolChanged) as changed:
        store.read_pool("real-test")
    assert recorded in str(changed.value) and hashlib.sha256(p.read_bytes()).hexdigest() in str(changed.value)
    r = store.freeze_records("cells-train", [{"cell_id": "tr00001"}])
    r.write_bytes(b'{"cell_id": "tr00002"}\n')
    with pytest.raises(store.PoolChanged):
        store.read_records("cells-train")
    assert issubclass(store.PoolChanged, ValueError)       # the paste loop prints it in one line
    # An append-only pool has no recorded hash, and is read as it is.
    store.append_pool_items("synthetic-train", items(1, "j"))
    s = tmp_path / "pools" / "synthetic-train.jsonl"
    s.write_bytes(s.read_bytes().replace(b'"q0"', b'"q5"'))
    assert store.read_pool("synthetic-train")[0].turns[0].text == "q5"

def test_keep_import_never_overwrites_a_copy_made_in_the_same_second(tmp_path, monkeypatch):
    class Frozen(store.datetime):
        @classmethod
        def now(cls, tz=None):
            return store.datetime(2026, 11, 30, 21, 5, 9, tzinfo=tz)
    monkeypatch.setattr(store, "datetime", Frozen)
    paths = [store.keep_import("replies.txt", data) for data in (b"a", b"b", b"c")]
    assert [p.name for p in paths] == ["20261130T210509Z-replies.txt", "20261130T210509Z-2-replies.txt",
                                       "20261130T210509Z-3-replies.txt"]
    assert [p.read_bytes() for p in paths] == [b"a", b"b", b"c"] and all(p.parent == tmp_path / "imports" for p in paths)

def test_round_events_only_grow_and_take_two_kinds():
    store.append_round_event({"event": "export", "round": 1})
    store.append_round_event({"event": "import", "stored": []})
    assert store.read_round_events() == [{"event": "export", "round": 1}, {"event": "import", "stored": []}]
    with pytest.raises(ValueError, match="its event must be one of export, import"):
        store.append_round_event({"event": "other"})
    assert len(store.read_round_events()) == 2
