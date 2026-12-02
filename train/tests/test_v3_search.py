# test_v3_search.py: v3's search-query sources: their pins and licences, the readers, the navigational rule, the
# sample and the split by query. Parquet and TSV files are written in tmp_path; the downloads are fakes, and no test
# reaches the network.
import hashlib
import io
from collections import Counter

import pytest

from chatcls.items import Item, Turn, render_item
from chatcls.v3 import search
from helpers import write_orcas, write_parquet

ORCAS_URL = "https://msmarco-gkbqakfehxgtezgg.b01.azurefd.net/msmarcoranking/orcas.tsv.gz"
MSMARCO_FILES = [f"v2.1/train-{k:05d}-of-00007.parquet" for k in range(7)]
NO_SIZES = {"nq": 0, "msmarco": 0, "orcas": 0}


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(search, "urlopen", refuse)
    monkeypatch.setattr(search, "snapshot_download", refuse)


def item_id(source, query):
    return f"{source}-{hashlib.sha256(search.normalize(query).encode('utf-8')).hexdigest()[:16]}"


def in_test(query):
    """The split's rule, written out: the first 8 hex digits of the salted sha256, over 2^32, below the share."""
    digest = hashlib.sha256(("v3-search-test:" + search.normalize(query)).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 2 ** 32 < 0.2


def test_the_sizes_types_share_and_seed():
    assert search.SIZES == {"nq": 3000, "msmarco": 3000, "orcas": 4000}
    assert search.MSMARCO_TYPES == ("description", "numeric", "entity", "location", "person")
    assert (search.TEST_SHARE, search.SEED) == (0.2, 20261202)


def test_each_source_is_pinned_and_names_its_licence_and_terms():
    # Read 2026-12-02 (task 3's report): Natural Questions is CC BY-SA 3.0; MS MARCO and ORCAS are for non-commercial
    # research only. All three allow this study's use.
    nq, msmarco, orcas = (search.SOURCES[name] for name in ("nq", "msmarco", "orcas"))
    assert list(search.SOURCES) == ["nq", "msmarco", "orcas"]
    assert (nq["repo"], nq["config"], nq["revision"]) == ("google-research-datasets/nq_open", "nq_open",
                                                          "5dd9790a83002ad084ddeb7c420dc716852c6f28")
    assert (msmarco["repo"], msmarco["config"], msmarco["revision"]) == ("microsoft/ms_marco", "v2.1",
                                                                         "a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a")
    assert (orcas["url"], orcas["sha256"]) == (ORCAS_URL, "b0345e7b61e410b0727a1f58ec5bfcded6f97fb8f1d59ead7b2e74b0fb3f30ba")
    assert "CC BY-SA 3.0" in nq["licence"] and "non-commercial research" in msmarco["licence"] + orcas["licence"]
    assert [source["terms"] for source in (nq, msmarco, orcas)] == [
        "https://huggingface.co/datasets/google-research-datasets/nq_open", "https://microsoft.github.io/msmarco/",
        "https://microsoft.github.io/msmarco/ORCAS"]
    assert all(source["use"] is True for source in (nq, msmarco, orcas))


def test_normalize_lowercases_collapses_whitespace_and_strips():
    assert search.normalize("  What's   the\tCapital\n of PERU ") == "what's the capital of peru"


def test_a_query_in_two_sources_is_kept_once_from_the_first():
    nq = ["what is a roth ira", "who wrote hamlet", "Who wrote  Hamlet"]
    msmarco = [("What is a  Roth IRA", "description"), ("how do index funds work", "description"),
               ("population of peru", "numeric"), ("YouTube", "entity"), ("capital of peru", "location"),
               ("who founded chase bank", "person")]
    orcas = [("youtube", "https://www.youtube.com/"), ("WHAT IS A ROTH IRA", "https://www.rothira.com/what-is-a-roth-ira"),
             ("chase login", "https://www.chase.com/personal/login"), ("ups tracking", "https://www.ups.com/track")]
    items = search.sample(nq, msmarco, orcas, sizes={"nq": 2, "msmarco": 5, "orcas": 2})
    found = {search.normalize(item.turns[0].text): item for item in items}
    assert len(found) == len(items) == 9
    assert {query: item.source for query, item in found.items()} == {
        "what is a roth ira": "nq", "who wrote hamlet": "nq", "how do index funds work": "msmarco",
        "population of peru": "msmarco", "youtube": "msmarco", "capital of peru": "msmarco",
        "who founded chase bank": "msmarco", "chase login": "orcas", "ups tracking": "orcas"}
    # The first time a source has a query, its writing is kept.
    assert found["who wrote hamlet"].turns[0].text == "who wrote hamlet"
    # A repeat is no candidate of a later source, and counts once in its own: so each has one query fewer.
    for sizes in ({"nq": 3, "msmarco": 5, "orcas": 2}, {"nq": 2, "msmarco": 5, "orcas": 3}):
        with pytest.raises(ValueError, match="fewer"):
            search.sample(nq, msmarco, orcas, sizes=sizes)


def test_navigational_candidates_name_the_clicked_host():
    candidates = [("chase login", "https://www.chase.com/personal/login"), ("youtube", "https://m.youtube.com/"),
                  ("bbc news", "https://www.bbc.co.uk/news")]
    others = [("how to tie a tie", "https://www.wikihow.com/Tie-a-Tie"), ("go", "https://go.com/")]
    assert all(search.navigational(query, url) for query, url in candidates)
    assert not any(search.navigational(query, url) for query, url in others)
    # Case and the query's spaces do not matter; www and the host's last label never count.
    assert search.navigational("You Tube", "https://www.YouTube.com/")
    assert not search.navigational("www", "https://www.example.org/")
    assert not search.navigational("dot com", "https://www.example.com/")
    assert not search.navigational("chase login", "not a url")
    items = search.sample([], [], candidates + others, sizes={**NO_SIZES, "orcas": 3})
    assert {item.turns[0].text: item.meta for item in items} == {
        "chase login": {"host": "www.chase.com"}, "youtube": {"host": "m.youtube.com"}, "bbc news": {"host": "www.bbc.co.uk"}}


def test_msmarco_is_drawn_evenly_over_its_query_types(tmp_path):
    many = {"DESCRIPTION": 40, "NUMERIC": 12, "ENTITY": 9, "LOCATION": 8, "PERSON": 7}
    rows = [{"query": f"{kind.lower()} query {k}", "query_type": kind, "query_id": len(kind) * 100 + k}
            for kind, n in many.items() for k in range(n)]
    path = write_parquet(tmp_path / "train.parquet", rows)
    read = list(search.read_msmarco([path]))
    assert len(read) == 76 and read[0] == ("description query 0", "description")
    sizes = {**NO_SIZES, "msmarco": 25}
    items = search.sample([], read, [], sizes=sizes)
    assert Counter(item.meta["query_type"] for item in items) == {kind: 5 for kind in search.MSMARCO_TYPES}
    assert all(item.meta["query_type"] in item.turns[0].text for item in items)
    assert search.sample([], read, [], sizes=sizes) == items
    assert search.sample([], read, [], seed=1, sizes=sizes) != items
    # Too few of one type, and a size that is not five equal parts, are refused.
    with pytest.raises(ValueError, match="person"):
        search.sample([], read, [], sizes={**NO_SIZES, "msmarco": 40})
    with pytest.raises(ValueError, match="five"):
        search.sample([], read, [], sizes={**NO_SIZES, "msmarco": 26})
    # A type outside the five is refused, by the reader and by the sample.
    bad = write_parquet(tmp_path / "bad.parquet", rows + [{"query": "q", "query_type": "OTHER", "query_id": 1}])
    with pytest.raises(ValueError, match="OTHER"):
        list(search.read_msmarco([bad]))
    with pytest.raises(ValueError, match="other"):
        search.sample([], read + [("q", "other")], [], sizes=sizes)


def test_the_search_split_is_by_query_and_sends_about_a_fifth_to_test():
    items = search.sample([f"question number {k}" for k in range(5000)], [], [], sizes={**NO_SIZES, "nq": 5000})
    test, train = search.split(items)
    assert len(test) + len(train) == 5000 and 0.18 <= len(test) / 5000 <= 0.22
    assert {item.item_id for item in test} == {item.item_id for item in items if in_test(item.turns[0].text)}
    assert {item.item_id for item in train} == {item.item_id for item in items} - {item.item_id for item in test}
    # Each part keeps the order it was given, and the order changes no item's side.
    test_ids = {item.item_id for item in test}
    assert test == [item for item in items if item.item_id in test_ids]
    assert search.split(items[::-1]) == (test[::-1], train[::-1])
    # By the query: the same query written another way, from another source, goes to the same side.
    for item in items[:300]:
        text = "  " + item.turns[0].text.upper().replace(" ", "\t")
        other = Item(item_id("orcas", text), "orcas", "search", (Turn("user", text),), meta={"host": "www.example.com"})
        assert search.split([other]) == (([other], []) if item.item_id in test_ids else ([], [other]))


def test_search_items_are_one_user_turn_on_platform_search(tmp_path):
    nq = write_parquet(tmp_path / "nq.parquet", [{"question": "who wrote  Hamlet", "answer": ["Shakespeare"]}])
    msmarco = write_parquet(tmp_path / "msmarco.parquet",
                            [{"query": f"A {kind} query ", "query_type": kind.upper()} for kind in search.MSMARCO_TYPES])
    orcas = tmp_path / "orcas.tsv.gz"
    write_orcas(orcas, [("7", "Chase  Login", "D1", "https://www.chase.com/personal/login")])
    items = search.sample(search.read_nq([nq]), search.read_msmarco([msmarco]), search.read_orcas(orcas),
                          sizes={"nq": 1, "msmarco": 5, "orcas": 1})
    assert len(items) == 7
    for item in items:
        assert (item.platform, len(item.turns), item.turns[0].role, item.intended) == ("search", 1, "user", None)
        assert item.item_id == item_id(item.source, item.turns[0].text)
        render_item(1, item)
    by_source = {}
    for item in items:
        by_source.setdefault(item.source, []).append((item.turns[0].text, item.meta))
    assert by_source == {
        "nq": [("who wrote  Hamlet", None)],
        "msmarco": [(f"A {kind} query ", {"query_type": kind}) for kind in search.MSMARCO_TYPES],
        "orcas": [("Chase  Login", {"host": "www.chase.com"})]}


def test_a_file_without_the_expected_columns_is_refused(tmp_path):
    nq = write_parquet(tmp_path / "nq.parquet", [{"text": "who wrote hamlet"}])
    with pytest.raises(ValueError, match="has no question column"):
        list(search.read_nq([nq]))
    msmarco = write_parquet(tmp_path / "msmarco.parquet", [{"query": "who wrote hamlet", "query_id": 1}])
    with pytest.raises(ValueError, match="has no query_type column"):
        list(search.read_msmarco([msmarco]))
    nulls = write_parquet(tmp_path / "nulls.parquet", [{"question": "who wrote hamlet"}, {"question": None}])
    with pytest.raises(ValueError, match="None"):
        list(search.read_nq([nulls]))
    good = ("2", "youtube", "D2", "https://www.youtube.com/")
    for row in [("1", "chase login", "D1"), ("1", "chase login", "D1", "https://www.chase.com/", "x"), ("",)]:
        path = tmp_path / f"orcas-{len(row)}.tsv.gz"
        write_orcas(path, [good, row])
        with pytest.raises(ValueError, match="line 2"):
            list(search.read_orcas(path))
    # The real file's \r\n line ends are not part of the url, and a plain TSV reads the same.
    gz, plain = tmp_path / "orcas.tsv.gz", tmp_path / "orcas.tsv"
    write_orcas(gz, [good])
    plain.write_bytes(b"2\tyoutube\tD2\thttps://www.youtube.com/\n")
    assert list(search.read_orcas(gz)) == list(search.read_orcas(plain)) == [("youtube", "https://www.youtube.com/")]


def fake_snapshot(calls, write=True):
    def fake(**kwargs):
        calls.append(kwargs)
        for name in kwargs["allow_patterns"] if write else ():
            (kwargs["local_dir"] / name).parent.mkdir(parents=True, exist_ok=True)
            (kwargs["local_dir"] / name).write_bytes(b"")
    return fake


def fake_urlopen(opened, data):
    def fake(url, timeout):
        opened.append(url)
        return io.BytesIO(data)
    return fake


def test_download_fetches_each_source_once_at_its_pin(tmp_path, monkeypatch):
    calls, opened = [], []
    data = write_orcas(tmp_path / "made.tsv.gz", [("1", "chase login", "D1", "https://www.chase.com/")])
    monkeypatch.setattr(search, "snapshot_download", fake_snapshot(calls))
    monkeypatch.setattr(search, "urlopen", fake_urlopen(opened, data))
    monkeypatch.setitem(search.SOURCES["orcas"], "sha256", hashlib.sha256(data).hexdigest())
    dest = tmp_path / "external"
    paths = search.download(dest)
    assert calls == [
        {"repo_id": "google-research-datasets/nq_open", "repo_type": "dataset",
         "revision": "5dd9790a83002ad084ddeb7c420dc716852c6f28",
         "allow_patterns": ["nq_open/train-00000-of-00001.parquet"], "local_dir": dest / "nq"},
        {"repo_id": "microsoft/ms_marco", "repo_type": "dataset", "revision": "a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a",
         "allow_patterns": MSMARCO_FILES, "local_dir": dest / "msmarco"}]
    assert opened == [ORCAS_URL]
    assert paths == {"nq": [dest / "nq" / "nq_open" / "train-00000-of-00001.parquet"],
                     "msmarco": [dest / "msmarco" / name for name in MSMARCO_FILES],
                     "orcas": [dest / "orcas" / "orcas.tsv.gz"]}
    assert paths["orcas"][0].read_bytes() == data and [p.name for p in (dest / "orcas").iterdir()] == ["orcas.tsv.gz"]
    assert search.download(dest) == paths and len(calls) == 2 and len(opened) == 1


def test_an_orcas_file_with_another_sha256_is_refused(tmp_path, monkeypatch):
    opened = []
    monkeypatch.setattr(search, "urlopen", fake_urlopen(opened, b"other bytes"))
    for name in ("nq", "msmarco"):
        monkeypatch.setitem(search.SOURCES[name], "use", False)
    with pytest.raises(ValueError, match="sha256"):
        search.download(tmp_path)
    assert list((tmp_path / "orcas").iterdir()) == []    # nothing half-written is left
    (tmp_path / "orcas" / "orcas.tsv.gz").write_bytes(b"changed by hand")
    with pytest.raises(ValueError, match="sha256"):
        search.download(tmp_path)                        # a file already there is checked too
    assert len(opened) == 1


def test_a_hub_download_that_leaves_a_file_out_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(search, "snapshot_download", fake_snapshot([], write=False))
    monkeypatch.setitem(search.SOURCES["orcas"], "use", False)
    with pytest.raises(FileNotFoundError, match="train-00000-of-00001"):
        search.download(tmp_path)
