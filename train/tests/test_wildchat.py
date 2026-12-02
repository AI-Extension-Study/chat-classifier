import json
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chatcls.wildchat import iter_rows, sample_items, split_pools, template_key
from chatcls import cli, store, wildchat
from chatcls.items import Turn

def row(h, ip, turns, language="English", country="United States", toxic=False):
    return {"conversation_hash": h, "hashed_ip": ip, "language": language, "country": country, "toxic": toxic,
            "conversation": [{"role": r, "content": c} for r, c in turns]}

def test_filter_by_language_country_toxicity(tmp_path):
    rows = [row("h1", "a", [("user", "q")]), row("h2", "b", [("user", "q")], language="French"),
            row("h3", "c", [("user", "q")], country="Canada"), row("h4", "d", [("user", "q")], toxic=True)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "x.parquet")
    assert [r["conversation_hash"] for r in iter_rows([tmp_path / "x.parquet"])] == ["h1"]

def test_one_item_per_conversation_ending_on_a_user_turn():
    rows = [row(f"h{k}", f"ip{k}", [("user", f"q{k}a"), ("assistant", "a"), ("user", f"q{k}b"), ("assistant", "b")]) for k in range(20)]
    out = sample_items(rows, seed=1)
    assert len(out) == 20 and all(item.turns[-1].role == "user" for _, item in out)
    assert sample_items(rows, seed=1) == out

def test_empty_user_turns_never_targets():
    out = sample_items([row("h", "ip", [("user", "   "), ("assistant", "a"), ("user", "real")])], seed=3)
    assert out[0][1].turns[-1].text == "real"

def test_template_dedupe():
    base = "As a prompt generator for a generative AI called Midjourney, you will create image prompts " * 3
    rows = [row(f"h{k}", f"ip{k}", [("user", base + f" concept {k}")]) for k in range(5)]
    assert len(sample_items(rows, seed=1)) == 1
    assert template_key("Hello   World 2024") == template_key("hello world 1999")

def test_ip_cap_and_split():
    rows = [row(f"h{k}", "heavy" if k < 5 else f"ip{k}", [("user", f"distinct question number {k} " + "x" * k)]) for k in range(40)]
    test, train = split_pools(sample_items(rows, seed=1), n_test=10, n_train=10, seed=1)
    ips_test = {i.meta["hashed_ip"] for i in test}; ips_train = {i.meta["hashed_ip"] for i in train}
    assert len(test) == 10 and len(train) == 10 and not ips_test & ips_train
    assert sum(i.meta["hashed_ip"] == "heavy" for i in test + train) <= 2

# The tests below pin what the brief leaves open, and the guards that keep a wrong or doubled item
# out of a frozen pool.

def test_null_fails_the_filter(tmp_path):
    rows = [row("h1", "a", [("user", "q")]), row("h2", "b", [("user", "q")], country=None),
            row("h3", "c", [("user", "q")], toxic=None)]
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "x.parquet")
    assert [r["conversation_hash"] for r in iter_rows([tmp_path / "x.parquet"])] == ["h1"]

def test_rows_come_in_the_order_of_the_files(tmp_path):
    # "First one kept" in the dedupe makes the row order part of what lands in the pools.
    for name in ("a", "b"):
        pq.write_table(pa.Table.from_pylist([row(name, "ip", [("user", "q")])]), tmp_path / f"{name}.parquet")
    assert [r["conversation_hash"] for r in iter_rows([tmp_path / "b.parquet", tmp_path / "a.parquet"])] == ["b", "a"]

def test_target_is_drawn_from_every_user_turn_and_depends_on_the_seed():
    rows = [row(f"h{k}", f"ip{k}", [("user", f"first {'x' * k}"), ("assistant", "a"), ("user", f"second {'x' * k}")]) for k in range(20)]
    out = sample_items(rows, seed=1)
    assert {item.item_id.rsplit("-", 1)[1] for _, item in out} == {"0", "2"}
    assert sample_items(rows, seed=2) != out

def test_item_id_meta_and_ten_turns_before_the_target():
    turns = [("user", "") if k % 2 == 0 else ("assistant", f"a{k}") for k in range(24)] + [("user", "the question")]
    [(ip, item)] = sample_items([row("abc", "ip9", turns)], seed=5)
    assert (ip, item.item_id, item.source, item.platform) == ("ip9", "wc-abc-24", "wildchat", "chatgpt")
    assert item.meta == {"hashed_ip": "ip9", "conversation_hash": "abc"}
    assert item.turns == tuple(Turn(r, c) for r, c in turns[14:])

@pytest.mark.parametrize("bad", [
    row("h", "ip", [("system", "x"), ("user", "q")]),
    row("h", "ip", [("User", "q")]),
    row("h", "ip", [("assistant", None), ("user", "q")]),
    row("h", None, [("user", "q")]),
    row(None, "ip", [("user", "q")]),
    {**row("h", "ip", []), "conversation": None},
])
def test_malformed_rows_refused(bad):
    with pytest.raises(ValueError):
        sample_items([bad], seed=1)

def test_one_item_per_conversation_hash():
    # WildChat's card: conversation_hash hashes the content, so two conversations with the same
    # content share it, and their items would share an id.
    out = sample_items([row("h", "ip1", [("user", "hi")]), row("h", "ip2", [("user", "hi")])], seed=1)
    assert [(ip, item.item_id) for ip, item in out] == [("ip1", "wc-h-0")]

def test_short_messages_are_not_templates():
    # A short message repeated by different users ("hi") is real usage, so it keeps its weight.
    assert len(sample_items([row(f"h{k}", f"ip{k}", [("user", "hi")]) for k in range(3)], seed=1)) == 3

def test_a_repeated_49_character_target_stays_twice():
    # 51 characters as typed, 49 once the whitespace run is collapsed: the threshold counts the latter.
    text = "X" * 24 + "   " + "y" * 24
    assert template_key(text) == "x" * 24 + " " + "y" * 24
    assert len(sample_items([row("h1", "ip1", [("user", text)]), row("h2", "ip2", [("user", text)])], seed=1)) == 2

def test_a_repeated_50_character_target_is_kept_once():
    first, again = "X" * 24 + " " + "y" * 25, "x" * 24 + "\n\n" + "Y" * 25    # both normalize to 50 characters
    out = sample_items([row("h1", "ip1", [("user", first)]), row("h2", "ip2", [("user", again)])], seed=1)
    assert [item.item_id for _, item in out] == ["wc-h1-0"]

def test_template_key_normalizes_before_cutting():
    assert template_key("A" + " \n\t " * 100 + "b2") == "a b0"
    assert template_key("x" * 500) == "x" * 200

def test_ip_cap_binds():
    # 4 hashed_ips with 5 items each: only the cap keeps one of them from filling the test pool.
    sampled = sample_items([row(f"h{k}", f"ip{k % 4}", [("user", "q" * (k + 1))]) for k in range(20)], seed=1)
    test, train = split_pools(sampled, n_test=4, n_train=4, seed=1)
    assert len(test) == 4 and len(train) == 4
    assert max(Counter(i.meta["hashed_ip"] for i in test + train).values()) == 2

def test_the_ip_that_fills_test_gives_train_nothing():
    # Every hashed_ip has 2 items and test takes 3, so one hashed_ip has room for 1 item in test only.
    sampled = sample_items([row(f"h{k}", f"ip{k // 2}", [("user", "q" * (k + 1))]) for k in range(8)], seed=1)
    for seed in range(20):
        test, train = split_pools(sampled, n_test=3, n_train=2, seed=seed)
        assert len(test) == 3 and len(train) == 2
        assert not {i.meta["hashed_ip"] for i in test} & {i.meta["hashed_ip"] for i in train}

def test_split_refuses_when_items_run_out():
    sampled = sample_items([row(f"h{k}", f"ip{k}", [("user", "q" * (k + 1))]) for k in range(3)], seed=1)
    with pytest.raises(ValueError):
        split_pools(sampled, n_test=2, n_train=2, seed=1)

def fake_snapshot(calls, keep=14):
    def fake(**kwargs):
        calls.append(kwargs)
        for name in wildchat.WILDCHAT_FILES[:keep]:
            (kwargs["local_dir"] / name).parent.mkdir(parents=True, exist_ok=True)
            (kwargs["local_dir"] / name).write_bytes(b"")
    return fake

def test_download_fetches_only_the_pinned_parquet_files_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(wildchat, "snapshot_download", fake_snapshot(calls))
    dest = tmp_path / "wc"
    paths = wildchat.download(dest)
    assert calls == [{"repo_id": "allenai/WildChat-1M", "repo_type": "dataset",
                      "revision": "7d6490e462285cf85d91eabea0f9a954fbddcd1f",
                      "allow_patterns": ["data/*.parquet"], "local_dir": dest}]
    assert paths == [dest / "data" / f"train-{k:05d}-of-00014.parquet" for k in range(14)]
    assert wildchat.download(dest) == paths and len(calls) == 1

def test_download_refuses_a_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(wildchat, "snapshot_download", fake_snapshot([], keep=13))
    with pytest.raises(FileNotFoundError, match="00013"):
        wildchat.download(tmp_path / "wc")

def test_cli_freezes_both_pools_and_records_the_build(tmp_path, monkeypatch, capsys):
    rows = [row(f"h{k}", f"ip{k // 2}", [("user", "q" * (k + 1))]) for k in range(30)]
    rows.append(row("hx", "ipx", [("user", "q")], country="Canada"))    # fails the filter
    rows.append(row("hy", "ipy", [("user", " ")]))                      # passes, but has no target
    pq.write_table(pa.Table.from_pylist(rows), tmp_path / "w.parquet")
    dests = []
    monkeypatch.setattr(wildchat, "download", lambda dest: dests.append(dest) or [tmp_path / "w.parquet"])
    monkeypatch.setattr(cli, "REAL_TEST_SIZE", 4)
    monkeypatch.setattr(cli, "REAL_TRAIN_SIZE", 3)
    assert cli.main(["wildchat"]) == 0
    assert dests == [tmp_path / "external" / "wildchat-1m"]
    test, train = store.read_pool("real-test"), store.read_pool("real-train")
    assert len(test) == 4 and len(train) == 3
    assert not {i.meta["hashed_ip"] for i in test} & {i.meta["hashed_ip"] for i in train}
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert set(manifest["pools"]) == {"real-test", "real-train"}
    entry = manifest["wildchat"]
    assert (entry["revision"], entry["rows_after_filter"], entry["items_after_dedupe"]) == (wildchat.WILDCHAT_REVISION, 31, 30)
    assert entry["pool_sizes"] == {"real-test": 4, "real-train": 3}
    assert set(entry["versions"]) == {"python", "numpy", "pandas", "pyarrow", "huggingface_hub"}
    out = capsys.readouterr().out
    assert "rows after the filter: 31" in out and "items after dedupe: 30" in out
    with pytest.raises(store.PoolExists):
        cli.main(["wildchat"])
