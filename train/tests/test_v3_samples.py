# test_v3_samples.py: v3's check sets and the pilot set (v3/samples.py). conftest.py points CHATCLS_DATA at a temporary
# folder; the pools are made up, each as large as the draws need.
import random
from collections import Counter

import pytest

from chatcls import store, taxonomy as t
from chatcls.v3 import pools, samples, search
from helpers import v3_query, v3_synthetic, v3_wildchat

SOURCES = ("nq", "msmarco", "orcas")


def freeze(split, wildchat, queries, cells, sources=SOURCES):
    """Freeze a split's three pools: wildchat messages, two a user; queries of each source; cells of four versions."""
    if split == "train":
        names, offset, prefix = (pools.WILDCHAT_TRAIN, pools.SEARCH_TRAIN, pools.SYNTHETIC_TRAIN), 10_000, "v3tr"
    else:
        names, offset, prefix = (pools.WILDCHAT_TEST, pools.SEARCH_TEST, pools.SYNTHETIC_TEST), 0, "v3te"
    store.freeze_pool(names[0], [v3_wildchat(offset + k, user=f"user{(offset + k) // 2}") for k in range(wildchat)])
    store.freeze_pool(names[1], [v3_query(source, offset + k) for source in sources for k in range(queries)])
    store.freeze_pool(names[2], [v3_synthetic(f"{prefix}{k:05d}", name) for k in range(1, cells + 1) for name in t.PLATFORMS])


def strata(items):
    return Counter(pools.stratum_of(item) for item in items)


def trap(monkeypatch, refused):
    """Make store.read_pool raise on the pools in refused; returns the names it was asked for."""
    asked, real = [], store.read_pool

    def read_pool(name, missing_ok=False):
        asked.append(name)
        if name in refused:
            raise AssertionError(f"{name} was read")
        return real(name, missing_ok=missing_ok)

    monkeypatch.setattr(store, "read_pool", read_pool)
    return asked


def test_check_1_is_stratified_and_the_pilot_is_its_first_60_percent(monkeypatch):
    freeze("train", wildchat=400, queries=60, cells=80)
    check1 = samples.check1_items()
    assert samples.CHECK1 == {"wildchat": 200, "nq": 33, "msmarco": 33, "orcas": 34, "synthetic-chatgpt": 50,
                              "synthetic-gemini": 50, "synthetic-claude": 50, "synthetic-ai_mode": 50}
    assert strata(check1) == samples.CHECK1 and len(check1) == 500 == len({item.item_id for item in check1})
    # Stratum by stratum in CHECK1's order, each its own seeded draw from its training items sorted by id, train and
    # dev units alike.
    assert list(dict.fromkeys(pools.stratum_of(item) for item in check1)) == list(samples.CHECK1)
    everything = pools.read(pools.TRAIN_POOLS)
    draws = {stratum: random.Random(f"{samples.SEED}:{stratum}").sample(
                 sorted((item for item in everything if pools.stratum_of(item) == stratum), key=lambda item: item.item_id), k)
             for stratum, k in samples.CHECK1.items()}
    assert check1 == [item for drawn in draws.values() for item in drawn] and samples.SEED == 20261203
    assert {item.meta["pool"] for item in check1} == set(pools.TRAIN_POOLS)
    assert {pools.is_dev(item) for item in check1} == {True, False}
    assert samples.check1_items() == check1
    # The pilot set: the first round(0.6 k) of each stratum's draw, 300 in all.
    pilot = samples.pilot_items()
    assert samples.PILOT_SHARE == 0.6 and len(pilot) == 300
    assert pilot == [item for drawn in draws.values() for item in drawn[:round(0.6 * len(drawn))]]
    assert strata(pilot) == {"wildchat": 120, "nq": 20, "msmarco": 20, "orcas": 20, "synthetic-chatgpt": 30,
                             "synthetic-gemini": 30, "synthetic-claude": 30, "synthetic-ai_mode": 30}
    # A stratum with fewer items than its draw stops it, naming the stratum.
    monkeypatch.setitem(samples.CHECK1, "nq", 61)
    with pytest.raises(ValueError, match="nq"):
        samples.check1_items()


def test_the_pilot_and_check_1_never_read_a_test_pool(monkeypatch):
    freeze("train", wildchat=400, queries=60, cells=80)
    freeze("test", wildchat=600, queries=60, cells=200)
    asked = trap(monkeypatch, pools.TEST_POOLS)
    assert len(samples.check1_items()) == 500 and len(samples.pilot_items()) == 300
    assert set(asked) == set(pools.TRAIN_POOLS)
    with pytest.raises(AssertionError, match="was read"):
        samples.check2_items()                         # the trap holds: check 2 reads the test pools


def test_check_2_draws_only_from_test_pools(monkeypatch):
    freeze("train", wildchat=400, queries=60, cells=80)
    freeze("test", wildchat=600, queries=60, cells=200)
    asked = trap(monkeypatch, pools.TRAIN_POOLS)
    check2 = samples.check2_items()
    assert samples.CHECK2 == {"wildchat": 300, "nq": 33, "msmarco": 33, "orcas": 34, "synthetic-chatgpt": 150,
                              "synthetic-gemini": 150, "synthetic-claude": 150, "synthetic-ai_mode": 150}
    assert strata(check2) == samples.CHECK2 and len(check2) == 1000 == len({item.item_id for item in check2})
    assert {item.meta["pool"] for item in check2} == set(pools.TEST_POOLS) and set(asked) == set(pools.TEST_POOLS)
    assert samples.check2_items() == check2


def test_without_orcas_its_share_goes_to_nq_and_msmarco(monkeypatch):
    monkeypatch.setitem(search.SOURCES["orcas"], "use", False)
    freeze("train", wildchat=400, queries=60, cells=80, sources=("nq", "msmarco"))
    freeze("test", wildchat=600, queries=60, cells=200, sources=("nq", "msmarco"))
    check1, pilot, check2 = samples.check1_items(), samples.pilot_items(), samples.check2_items()
    without = lambda sizes: {stratum: k for stratum, k in sizes.items() if stratum != "orcas"}
    assert strata(check1) == {**without(samples.CHECK1), "nq": 50, "msmarco": 50} and len(check1) == 500
    assert strata(pilot) == {"wildchat": 120, "nq": 30, "msmarco": 30, **{f"synthetic-{name}": 30 for name in t.PLATFORMS}}
    assert len(pilot) == 300
    assert strata(check2) == {**without(samples.CHECK2), "nq": 50, "msmarco": 50} and len(check2) == 1000
    assert samples.CHECK1["orcas"] == 34 and samples.CHECK2["orcas"] == 34      # the constants stay as they are


def test_pools_with_orcas_queries_while_orcas_is_not_used_are_refused(monkeypatch):
    # The draw would leave ORCAS's queries out while the votes label them: the pools and search.SOURCES disagree.
    freeze("train", wildchat=400, queries=60, cells=80)
    monkeypatch.setitem(search.SOURCES["orcas"], "use", False)
    with pytest.raises(ValueError, match="orcas"):
        samples.check1_items()
