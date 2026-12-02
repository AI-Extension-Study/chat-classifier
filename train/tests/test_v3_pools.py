# test_v3_pools.py: v3's pool names, each item's unit, the dev split by unit, reading the pools, and v3-pools.
# conftest.py points CHATCLS_DATA at a temporary folder; the downloads are fakes, and no test reaches the network.
import hashlib
import io
import json
from collections import defaultdict

import pytest

from chatcls import cli, store, wildchat
from chatcls.items import Item, Turn
from chatcls.v3 import pools, search
from chatcls.v3 import wildchat as v3_wildchat
from helpers import write_orcas, write_parquet

US = "United States"
FOUR = (pools.WILDCHAT_TEST, pools.WILDCHAT_TRAIN, pools.SEARCH_TEST, pools.SEARCH_TRAIN)


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(wildchat, "snapshot_download", refuse)
    monkeypatch.setattr(search, "snapshot_download", refuse)
    monkeypatch.setattr(search, "urlopen", refuse)


def wc(n, ip):
    return Item(f"wc-h{n}-0", "wildchat", "chatgpt", (Turn("user", f"question {n}"),),
                meta={"hashed_ip": ip, "conversation_hash": f"h{n}", "country": US})


def query(source, text, meta=None):
    key = search.normalize(text)
    return Item(f"{source}-{hashlib.sha256(key.encode('utf-8')).hexdigest()[:16]}", source, "search",
                (Turn("user", text),), meta=meta)


def syn(cell, platform):
    return Item(f"syn-{cell}-{platform}", "synthetic", platform, (Turn("user", f"a chat for {cell}"),),
                intended={"main": "fact_lookup", "commercial": False}, meta={"generator": "deepseek-flash"})


def test_the_pool_names():
    assert (pools.WILDCHAT_TRAIN, pools.WILDCHAT_TEST, pools.SEARCH_TRAIN, pools.SEARCH_TEST, pools.SYNTHETIC_TRAIN,
            pools.SYNTHETIC_TEST, pools.CELLS_TRAIN, pools.CELLS_TEST) == (
        "v3-wildchat-train", "v3-wildchat-test", "v3-search-train", "v3-search-test", "v3-synthetic-train",
        "v3-synthetic-test", "v3-cells-train", "v3-cells-test")
    assert pools.TRAIN_POOLS == ("v3-wildchat-train", "v3-search-train", "v3-synthetic-train")
    assert pools.TEST_POOLS == ("v3-wildchat-test", "v3-search-test", "v3-synthetic-test")
    assert pools.DEV_SHARE == 0.2


def test_units_are_the_user_the_query_and_the_cell():
    assert pools.unit_of(wc(1, "ip7")) == "user:ip7"
    assert pools.unit_of(query("nq", "who wrote hamlet")) == "query:who wrote hamlet"
    assert pools.unit_of(query("orcas", "  Chase\tLogin ", {"host": "www.chase.com"})) == "query:chase login"
    assert pools.unit_of(query("msmarco", "Capital of Peru", {"query_type": "location"})) == "query:capital of peru"
    assert pools.unit_of(syn("v3tr00012", "ai_mode")) == "cell:v3tr00012"
    for item in [Item("x-1", "sharegpt", "chatgpt", (Turn("user", "hi"),)),                # another source
                 Item("chat-7", "synthetic", "gemini", (Turn("user", "hi"),)),             # a synthetic id with no cell
                 Item("wc-h1-0", "wildchat", "chatgpt", (Turn("user", "hi"),), meta={}),   # a WildChat item with no user
                 Item("nq-1", "nq", "search", (Turn("user", "a"), Turn("user", "b")))]:   # a query of two turns
        with pytest.raises(ValueError):
            pools.unit_of(item)


def test_groups_and_strata():
    items = [wc(1, "a"), query("nq", "q1"), query("msmarco", "q2", {"query_type": "person"}),
             query("orcas", "q3", {"host": "q3.com"}), syn("v3te00001", "gemini")]
    assert [pools.group_of(item) for item in items] == ["wildchat", "nq", "msmarco", "orcas", "synthetic"]
    assert [pools.stratum_of(item) for item in items] == ["wildchat", "nq", "msmarco", "orcas", "synthetic-gemini"]
    with pytest.raises(ValueError):
        pools.group_of(Item("x-1", "sharegpt", "chatgpt", (Turn("user", "hi"),)))


def test_dev_takes_a_fifth_of_units_by_hash_and_keeps_each_unit_whole():
    items = []
    for k in range(5000):
        n, kind = 1 + k % 3, (k // 3) % 3
        if kind == 0:     # a user's chats
            items += [wc(f"{k}-{j}", f"ip{k}") for j in range(n)]
        elif kind == 1:   # one query, written n ways in n sources
            items += [query(source, f"Query {k}" + " " * j) for j, source in enumerate(("nq", "msmarco", "orcas")[:n])]
        else:             # a cell's versions
            items += [syn(f"v3tr{k:05d}", platform) for platform in ("chatgpt", "gemini", "claude")[:n]]
    sides = defaultdict(set)
    for item in items:
        sides[pools.unit_of(item)].add(pools.is_dev(item))
    assert len(sides) == 5000 and all(len(side) == 1 for side in sides.values())
    assert 0.18 <= sum(side == {True} for side in sides.values()) / 5000 <= 0.22
    answers = [pools.is_dev(item) for item in items]
    assert [pools.is_dev(item) for item in reversed(items)] == answers[::-1]

    def rule(unit):    # the first 8 hex digits of sha256("v3-dev:" + unit), over 2^32, below DEV_SHARE
        return int(hashlib.sha256(f"v3-dev:{unit}".encode("utf-8")).hexdigest()[:8], 16) / 2 ** 32 < 0.2

    assert answers == [rule(pools.unit_of(item)) for item in items]


def test_no_item_id_is_in_two_v3_pools():
    hamlet = query("nq", "who wrote hamlet")
    store.freeze_pool(pools.WILDCHAT_TRAIN, [wc(1, "a"), wc(2, "b")])
    store.freeze_pool(pools.SEARCH_TRAIN, [hamlet])
    read = pools.read([pools.WILDCHAT_TRAIN, pools.SEARCH_TRAIN])
    assert [(item.item_id, item.meta["pool"]) for item in read] == [
        ("wc-h1-0", "v3-wildchat-train"), ("wc-h2-0", "v3-wildchat-train"), (hamlet.item_id, "v3-search-train")]
    assert read[0].meta == {"hashed_ip": "a", "conversation_hash": "h1", "country": US, "pool": "v3-wildchat-train"}
    assert read[2].meta == {"pool": "v3-search-train"}
    assert store.read_pool(pools.WILDCHAT_TRAIN) == [wc(1, "a"), wc(2, "b")]    # the pool's file is not changed
    store.freeze_pool(pools.WILDCHAT_TEST, [wc(2, "b")])
    with pytest.raises(ValueError, match="wc-h2-0"):
        pools.read([pools.WILDCHAT_TRAIN, pools.WILDCHAT_TEST])
    with pytest.raises(ValueError):
        pools.read([pools.SEARCH_TRAIN, pools.SEARCH_TRAIN])
    # A pool not made yet reads as empty only with missing_ok.
    assert pools.read([pools.SYNTHETIC_TRAIN], missing_ok=True) == []
    with pytest.raises(FileNotFoundError):
        pools.read([pools.SYNTHETIC_TRAIN])


def wc_row(h, ip, text, language="English", country=US, toxic=False):
    return {"conversation_hash": h, "hashed_ip": ip, "language": language, "country": country, "toxic": toxic,
            "conversation": [{"role": "user", "content": text}]}


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    """Small inputs for v3-pools: a WildChat file, and Natural Questions, MS MARCO and ORCAS files behind the real
    search.download with fake fetches; v1's real-test with users x0 and x1; sizes the files can fill. Returns what
    each download was asked for."""
    made = tmp_path / "made"
    made.mkdir()
    rows = [wc_row(f"u{k}-{j}", f"u{k}", f"a question from the US {k} {j}") for k in range(12) for j in range(2)]
    rows += [wc_row(f"c{k}-{j}", f"c{k}", f"a question from Canada {k} {j}", country="Canada")
             for k in range(12) for j in range(2)]
    rows += [wc_row("x0-1", "x0", "a real-test user's other question"), wc_row("x1-1", "x1", "and another"),
             wc_row("fr", "f0", "une question", language="French", country="France"),
             wc_row("tox", "t0", "a toxic question", toxic=True)]
    write_parquet(made / "wildchat.parquet", rows)
    store.freeze_pool("real-test", [Item(f"wc-{ip}-0", "wildchat", "chatgpt", (Turn("user", "q"),),
                                         meta={"hashed_ip": ip, "conversation_hash": ip}) for ip in ("x0", "x1")])
    hub = {"nq_open/train-00000-of-00001.parquet": [{"question": f"who wrote book number {k}", "answer": ["someone"]}
                                                    for k in range(20)]}
    msmarco = [{"query": f"a {kind} query {k}", "query_type": kind.upper()} for kind in search.MSMARCO_TYPES for k in range(4)]
    for n, name in enumerate(search.SOURCES["msmarco"]["files"]):     # 20 rows over the 7 files
        hub[name] = msmarco[3 * n:3 * n + 3]
    for name, file_rows in hub.items():
        write_parquet(made / name.replace("/", "-"), file_rows)
    orcas = [(str(k), f"site{k} login", f"D{k}", f"https://www.site{k}.com/login") for k in range(15)]
    data = write_orcas(made / "orcas.tsv.gz", orcas + [("99", "how to tie a tie", "D99", "https://www.wikihow.com/Tie-a-Tie")])
    calls = {"wildchat": [], "hub": [], "orcas": []}

    def snapshot(**kwargs):
        calls["hub"].append(kwargs["repo_id"])
        for name in kwargs["allow_patterns"]:
            (kwargs["local_dir"] / name).parent.mkdir(parents=True, exist_ok=True)
            (kwargs["local_dir"] / name).write_bytes((made / name.replace("/", "-")).read_bytes())

    def urlopen(url, timeout):
        calls["orcas"].append(url)
        return io.BytesIO(data)

    monkeypatch.setattr(wildchat, "download", lambda dest: calls["wildchat"].append(dest) or [made / "wildchat.parquet"])
    monkeypatch.setattr(search, "snapshot_download", snapshot)
    monkeypatch.setattr(search, "urlopen", urlopen)
    monkeypatch.setitem(search.SOURCES["orcas"], "sha256", hashlib.sha256(data).hexdigest())
    monkeypatch.setattr(v3_wildchat, "N_TEST", 6)
    monkeypatch.setattr(v3_wildchat, "N_TRAIN", 10)
    monkeypatch.setattr(search, "SIZES", {"nq": 10, "msmarco": 10, "orcas": 8})
    return calls


def line(out, start):
    """The printed line that starts with start, leading spaces aside."""
    return next(text.strip() for text in out.splitlines() if text.strip().startswith(start))


def test_v3_pools_prints_the_counts_and_freezes_only_with_freeze(tmp_path, inputs, capsys):
    manifest = (tmp_path / "MANIFEST.json").read_bytes()
    assert cli.main(["v3-pools"]) == 0
    out = capsys.readouterr().out
    assert inputs["wildchat"] == [tmp_path / "external" / "wildchat-1m"]
    assert inputs["hub"] == ["google-research-datasets/nq_open", "microsoft/ms_marco"]
    assert inputs["orcas"] == [search.SOURCES["orcas"]["url"]]
    assert not any((tmp_path / "pools" / f"{name}.jsonl").exists() for name in FOUR)
    assert (tmp_path / "MANIFEST.json").read_bytes() == manifest
    # 24 US and 24 Canadian chats and two of the real-test users'; the French and the toxic ones are dropped.
    assert line(out, "rows after the v3 filter").endswith(": 50")
    assert line(out, "users in those rows:") == "users in those rows: 26; outside real-test: 24; US users among them: 12"
    assert line(out, "items after dedupe") == "items after dedupe: 50"
    assert line(out, "users in the sample:") == "users in the sample: 26; outside real-test: 24; US users among them: 12"
    assert line(out, "v3-wildchat-test:") == "v3-wildchat-test: 6 items from 3 US users"
    assert line(out, "v3-wildchat-train:") == "v3-wildchat-train: 10 items from 5 users"
    assert line(out, "nq:").startswith("nq: 20 rows, 20 candidates, 10 sampled: ")
    assert line(out, "msmarco:").startswith("msmarco: 20 rows, 20 candidates (description 4, numeric 4, entity 4, "
                                            "location 4, person 4), 10 sampled: ")
    assert line(out, "orcas:").startswith("orcas: 16 rows, 15 candidates, 8 sampled: ")
    assert "Nothing frozen" in out

    assert cli.main(["v3-pools", "--freeze"]) == 0
    frozen = capsys.readouterr().out
    assert line(frozen, "Froze ").startswith("Froze v3-wildchat-test (6 items), v3-wildchat-train (10), v3-search-test (")
    assert [text for text in frozen.splitlines() if not text.startswith("Froze ")] == \
        [text for text in out.splitlines() if not text.startswith("Nothing frozen")]
    wc_test, wc_train, search_test, search_train = (store.read_pool(name) for name in FOUR)
    assert (len(wc_test), len(wc_train), len(search_test) + len(search_train)) == (6, 10, 28)
    wc_users = [{item.meta["hashed_ip"] for item in pool} for pool in (wc_test, wc_train)]
    assert not wc_users[0] & wc_users[1] and not (wc_users[0] | wc_users[1]) & {"x0", "x1"}
    assert {item.meta["country"] for item in wc_test} == {US}
    assert search.split(search_test + search_train) == (search_test, search_train)
    assert {item.source for item in search_test + search_train} == {"nq", "msmarco", "orcas"}
    recorded = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))
    assert set(recorded["pools"]) == {"real-test", *FOUR}
    entry = recorded["v3_wildchat"]
    assert (entry["repo"], entry["revision"], entry["seed"]) == (wildchat.WILDCHAT_REPO, wildchat.WILDCHAT_REVISION, 20261202)
    assert (entry["filter"], entry["test_country"]) == ({"language": "English", "toxic": False}, US)
    assert (entry["rows_after_filter"], entry["items_after_dedupe"], entry["users"], entry["users_in_rows"]) == (50, 50, 26, 26)
    assert (entry["users_in_rows_outside_real_test"], entry["us_users_in_rows_outside_real_test"]) == (24, 12)
    assert (entry["users_outside_real_test"], entry["us_users_outside_real_test"]) == (24, 12)
    assert entry["pool_sizes"] == {"v3-wildchat-test": 6, "v3-wildchat-train": 10}
    entry = recorded["v3_search"]
    assert (entry["seed"], entry["sizes"], entry["test_share"]) == (20261202, {"nq": 10, "msmarco": 10, "orcas": 8}, 0.2)
    assert entry["pool_sizes"] == {"v3-search-test": len(search_test), "v3-search-train": len(search_train)}
    nq, orcas = entry["sources"]["nq"], entry["sources"]["orcas"]
    assert (nq["repo"], nq["revision"], nq["licence"], nq["use"]) == (
        "google-research-datasets/nq_open", "5dd9790a83002ad084ddeb7c420dc716852c6f28", search.SOURCES["nq"]["licence"], True)
    assert (nq["rows"], nq["candidates"], nq["sample"]) == (20, 20, 10)
    assert (orcas["url"], orcas["use"], orcas["rows"], orcas["candidates"], orcas["sample"]) == (
        search.SOURCES["orcas"]["url"], True, 16, 15, 8)
    assert sum(entry["sources"][name]["test"] for name in search.SOURCES) == len(search_test)

    # A second --freeze is refused before anything is read again, and changes nothing.
    manifest = (tmp_path / "MANIFEST.json").read_bytes()
    assert cli.main(["v3-pools", "--freeze"]) == 1
    assert "v3-wildchat-test" in capsys.readouterr().err
    assert (tmp_path / "MANIFEST.json").read_bytes() == manifest and len(inputs["wildchat"]) == 2


def test_a_source_not_in_use_is_skipped(tmp_path, inputs, capsys, monkeypatch):
    monkeypatch.setitem(search.SOURCES["orcas"], "use", False)
    assert set(search.download(tmp_path / "external")) == {"nq", "msmarco"} and inputs["orcas"] == []
    # sample takes nothing from it, and needs no size for it.
    assert search.sample(["who wrote hamlet"], [], [("youtube", "https://www.youtube.com/")],
                         sizes={"nq": 1, "msmarco": 0}) == [query("nq", "who wrote hamlet")]
    assert cli.main(["v3-pools", "--freeze"]) == 0
    out = capsys.readouterr().out
    assert inputs["orcas"] == []
    assert line(out, "orcas:").startswith("orcas: not used")
    assert "Navigational comes from synthetic chats only" in out
    items = store.read_pool(pools.SEARCH_TEST) + store.read_pool(pools.SEARCH_TRAIN)
    assert len(items) == 20 and {item.source for item in items} == {"nq", "msmarco"}
    orcas = json.loads((tmp_path / "MANIFEST.json").read_text(encoding="utf-8"))["v3_search"]["sources"]["orcas"]
    assert orcas["use"] is False and not {"rows", "candidates", "sample", "test", "train"} & set(orcas)
