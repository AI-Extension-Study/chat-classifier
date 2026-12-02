# test_v3_wildchat.py: v3's WildChat filter, sample and split. Parquet files are written in tmp_path, conftest.py points
# CHATCLS_DATA at a temporary folder, and nothing downloads.
from collections import Counter

import pytest

from chatcls import store, wildchat
from chatcls.items import Item, Turn
from chatcls.v3 import wildchat as v3_wildchat
from helpers import write_parquet

US, CANADA = "United States", "Canada"


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the network")

    monkeypatch.setattr(wildchat, "snapshot_download", refuse)


def row(h, ip, text, language="English", country=US, toxic=False):
    return {"conversation_hash": h, "hashed_ip": ip, "language": language, "country": country, "toxic": toxic,
            "conversation": [{"role": "user", "content": text}]}


def users(pool):
    return {item.meta["hashed_ip"] for item in pool}


def real_test_item(ip):
    return Item(f"wc-{ip}-0", "wildchat", "chatgpt", (Turn("user", "a question"),),
                meta={"hashed_ip": ip, "conversation_hash": ip})


def test_the_constants():
    assert (v3_wildchat.SEED, v3_wildchat.N_TEST, v3_wildchat.N_TRAIN) == (20261202, 5000, 25000)


def test_the_v3_filter_keeps_english_non_toxic_rows_of_any_country(tmp_path):
    path = write_parquet(tmp_path / "w.parquet", [
        row("us", "a", "q1"), row("ca", "b", "q2", country=CANADA), row("fr", "c", "q3", language="French", country="France"),
        row("tox", "d", "q4", toxic=True)])
    assert v3_wildchat.FILTER == {"language": "English", "toxic": False}
    assert [r["conversation_hash"] for r in wildchat.iter_rows([path], v3_wildchat.FILTER)] == ["us", "ca"]
    assert [r["conversation_hash"] for r in wildchat.iter_rows([path])] == ["us"]


def test_the_split_leaves_out_real_test_users_and_takes_test_from_us_users_only(tmp_path):
    rows = [row(f"h{k}-{j}", f"ip{k}", f"question {k} {j}", country=US if k % 2 == 0 else CANADA)
            for k in range(40) for j in range(2)]
    rows.append(row("mixed-ca", "mixed", "a question from Canada", country=CANADA))
    rows.append(row("mixed-us", "mixed", "a question from the US"))
    rows.append(row("nowhere", "ip-none", "a question with no country", country=None))
    sampled = v3_wildchat.sample([write_parquet(tmp_path / "w.parquet", rows)])
    store.freeze_pool("real-test", [real_test_item(ip) for ip in ("ip0", "ip1", "ip2", "elsewhere")])
    excluded = v3_wildchat.excluded_users()
    assert excluded == {"ip0", "ip1", "ip2", "elsewhere"}
    for seed in range(20):
        test, train = v3_wildchat.split(sampled, excluded, seed=seed, n_test=16, n_train=40)
        assert (len(test), len(train)) == (16, 40)
        assert not (users(test) | users(train)) & excluded and not users(test) & users(train)
        assert {item.meta["country"] for item in test} == {US}
        assert CANADA in {item.meta["country"] for item in train}
    # The US users outside real-test hold 18 * 2 + 1 = 37 US items (mixed's Canadian one does not count), so a test
    # pool of 38 cannot be filled, while one of 37 can.
    with pytest.raises(ValueError):
        v3_wildchat.split(sampled, excluded, n_test=38, n_train=1)
    test, _ = v3_wildchat.split(sampled, excluded, n_test=37, n_train=1)
    assert len(test) == 37 and "mixed" in users(test)
    # An item that sample did not give a country is refused rather than read as not from the US.
    with pytest.raises(ValueError, match="country"):
        v3_wildchat.split(wildchat.sample_items(rows, v3_wildchat.SEED), set(), n_test=2, n_train=2)


def test_a_user_gives_to_one_pool_and_at_most_two_items(tmp_path):
    rows = [row(f"h{k}", f"ip{k % 7}", f"question number {k}", country=US if k % 3 else CANADA) for k in range(60)]
    rows += [row("fr", "ip-fr", "une question", language="French", country="France"),
             row("tox", "ip-tox", "a toxic question", toxic=True)]
    sampled = v3_wildchat.sample([write_parquet(tmp_path / "w.parquet", rows)])
    assert {item.meta["conversation_hash"]: item.meta["country"] for _, item in sampled} == {
        f"h{k}": US if k % 3 else CANADA for k in range(60)}
    ip, item = sampled[0]
    assert (ip, item.item_id, item.meta) == ("ip0", "wc-h0-0", {"hashed_ip": "ip0", "conversation_hash": "h0", "country": CANADA})
    for seed in range(20):
        test, train = v3_wildchat.split(sampled, set(), seed=seed, n_test=4, n_train=6)
        assert (len(test), len(train)) == (4, 6)
        assert max(Counter(item.meta["hashed_ip"] for item in test + train).values()) <= 2
        assert not users(test) & users(train)
        assert all(item.meta["country"] == US for item in test)


def test_the_sample_is_v1s_sample_over_the_v3_filter_with_the_country_added(tmp_path):
    rows = [{**row(f"h{k}", f"ip{k}", "", country=CANADA if k % 2 else US),
             "conversation": [{"role": "user", "content": f"first {k}"}, {"role": "assistant", "content": "a"},
                              {"role": "user", "content": f"second {k}"}]} for k in range(30)]
    path = write_parquet(tmp_path / "w.parquet", rows)
    for seed in (1, 2):
        v1 = wildchat.sample_items(wildchat.iter_rows([path], v3_wildchat.FILTER), seed)
        assert v3_wildchat.sample([path], seed) == [
            (ip, Item(item.item_id, item.source, item.platform, item.turns, item.intended,
                      {**item.meta, "country": CANADA if int(item.meta["conversation_hash"][1:]) % 2 else US}))
            for ip, item in v1]
    assert v3_wildchat.sample([path], 1) != v3_wildchat.sample([path], 2)


def test_the_counts_name_the_users_in_the_rows_and_in_the_sample(tmp_path):
    # d's only chat has no user text and e's repeats a's first conversation, so the sample drops both users; a has a
    # US and a Canadian chat; x is a real-test user; the French row fails the filter.
    rows = [row("a1", "a", "q a1"), row("a2", "a", "q a2", country=CANADA), row("b1", "b", "q b1", country=CANADA),
            row("c1", "c", "q c1"), row("x1", "x", "q x1"), row("d1", "d", "  "), row("a1", "e", "q a1"),
            row("fr", "f", "une question", language="French", country="France")]
    path = write_parquet(tmp_path / "w.parquet", rows)
    assert v3_wildchat.row_counts([path], {"x"}) == {
        "rows_after_filter": 7, "users_in_rows": 6, "users_in_rows_outside_real_test": 5,
        "us_users_in_rows_outside_real_test": 4}
    assert v3_wildchat.counts(v3_wildchat.sample([path]), {"x"}) == {
        "items_after_dedupe": 5, "users": 4, "users_outside_real_test": 3, "us_users_outside_real_test": 2}
