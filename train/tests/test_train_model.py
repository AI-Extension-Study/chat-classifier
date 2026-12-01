"""Training v1: the split, the heads, C, the learning curve, the choice of base and the model file. The pools, labels
and set-asides are faked as in test_relabel.py, and the phases as in test_evaluate.py; the bases are toy ones over
helpers.py's tokenizer, and nothing downloads."""

import dataclasses
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from chatcls import cli, embed, features, model_file, store, train_model
from chatcls.gen_replies import cell_id_of
from chatcls.items import Item, Turn
from chatcls.stats import cohen_kappa
from chatcls.taxonomy import GROUP_OF, INTENTS, PLATFORMS, TOPIC_GROUPS
from helpers import TOKENS, toy_tokenizer, write_base

# A topic in each group, so that a label can name its group.
TOPIC_OF = {group: next(topic for topic, g in GROUP_OF.items() if g == group) for group in TOPIC_GROUPS}
# A target's words carry its labels: a word per topic group and a plural per intent.
GROUP_WORDS = ("the", "cat", "sat", "on", "mat", "a", "dog")
INTENT_WORDS = ("cats", "dogs", "mats")
# Toy bases of 2, 4 and 8 dimensions over the 12 toy tokens, each at a revision of its own: the more dimensions, the
# larger the file.
BASES = {f"org/toy-{d}": embed.Base(f"org/toy-{d}", toy_tokenizer().to_str(),
                                    np.random.default_rng(d).standard_normal((len(TOKENS), d)).astype(np.float32), "mit",
                                    f"rev{d}")
         for d in (2, 4, 8)}
HEADS = {"intent": list(INTENTS), "topic_group": list(TOPIC_GROUPS)}


def label(item_id, intent, group, batch="L0001", repeat=False):
    return store.LabelRecord(item_id, batch, 1, "non_work", intent, TOPIC_OF[group], group,
                             "api.deepseek.com deepseek-flash", "2026-12-01T00:00:00+00:00", repeat)


def turns(k, intent, group, words):
    """Toy item k's turns. The target is its group's word and its intent's plural, then "the" up to `words` words
    (2 to 4 words by k when words is None); every third item has a user turn and an assistant turn before it."""
    pad = (k % 3 if words is None else words - 2)
    target = Turn("user", " ".join([GROUP_WORDS[TOPIC_GROUPS.index(group)], INTENT_WORDS[INTENTS.index(intent)]]
                                   + ["the"] * pad))
    context = (Turn("user", "a dog sat"), Turn("assistant", "the cat sat on a mat")) if k % 3 == 0 else ()
    return context + (target,)


def toy_pools(n_real=40, n_cells=15, words=None):
    """real-train: n_real WildChat items, two per user (hashed_ip), as wildchat.split_pools allows. synthetic-train:
    n_cells cells on the four platforms. The test pools hold labelled items too, so that a split which read them would
    take them. The labels cycle through the intents and the groups, so every label has training items."""
    pools = {"real-train": [], "synthetic-train": [], "real-test": [], "synthetic-test": []}
    labels = []

    def add(pool, item_id, source, platform, meta=None):
        k = len(labels)
        intent, group = INTENTS[k % 3], TOPIC_GROUPS[k % 7]
        pools[pool].append(Item(item_id, source, platform, turns(k, intent, group, words), meta=meta))
        labels.append(label(item_id, intent, group))

    for k in range(n_real):
        add("real-train", f"wc-{k:04d}-0", "wildchat", "chatgpt", {"hashed_ip": f"ip{k // 2:04d}", "conversation_hash": f"{k:04d}"})
    for cell in range(1, n_cells + 1):
        for platform in PLATFORMS:
            add("synthetic-train", f"syn-tr{cell:05d}-{platform}", "synthetic", platform)
    for k in range(5):
        add("real-test", f"wc-test{k:04d}-0", "wildchat", "chatgpt", {"hashed_ip": f"ip-test{k}", "conversation_hash": f"test{k:04d}"})
    for cell in (1, 2):
        for platform in PLATFORMS:
            add("synthetic-test", f"syn-te{cell:05d}-{platform}", "synthetic", platform)
    return pools, labels


# train/config/phases.json's phases: gen-train writes synthetic-train from the cells of cells-train.
PHASES = [
    {"name": "gen-train", "kind": "gen", "cells": "cells-train", "pool": "synthetic-train",
     "template": "generate-batch-prompt.txt"},
    {"name": "label-train", "kind": "label", "pools": {"real-train": 3000, "synthetic-train": "all"}},
    {"name": "gen-test", "kind": "gen", "cells": "cells-test", "pool": "synthetic-test",
     "template": "generate-batch-prompt.test.txt"},
    {"name": "label-test", "kind": "label", "pools": {"real-test": 2500, "synthetic-test": "all"}}]


class Faked:
    """store.read_pool, store.read_labels, workflow.set_aside and workflow.load_phases (PHASES), answered from these
    values, with every pool read recorded."""

    def __init__(self, monkeypatch, pools, labels, aside=None):
        self.pools, self.labels, self.aside, self.read = pools, labels, aside or {}, []
        monkeypatch.setattr(train_model.store, "read_pool", self.read_pool)
        monkeypatch.setattr(train_model.store, "read_labels", lambda: list(self.labels))
        monkeypatch.setattr(train_model.workflow, "set_aside", lambda: self.aside)
        monkeypatch.setattr(train_model.workflow, "load_phases", lambda: PHASES)

    def read_pool(self, name, missing_ok=False):
        self.read.append(name)
        return list(self.pools[name])


@pytest.fixture
def toy_bases(monkeypatch):
    """BASES in place of the Hub: fetch_base answers from it, and its names are the candidates."""
    monkeypatch.setattr(train_model.embed, "fetch_base", BASES.__getitem__)
    monkeypatch.setattr(train_model.embed, "CANDIDATES", tuple(BASES))


def ids(items):
    return [item.item_id for item in items]


def predict(W, b, X, labels):
    return [labels[k] for k in np.argmax(X @ W.T + b, axis=1)]


# The split

def test_the_split_reads_only_the_training_pools_and_drops_set_asides(monkeypatch):
    pools, labels = toy_pools()
    # wc-0001 has only a repeat label and wc-0002 no label. wc-0003 has a second first label from a later batch, which
    # does not count.
    labels = [record for record in labels if record.item_id not in ("wc-0001-0", "wc-0002-0")]
    labels += [label("wc-0001-0", "asking", "writing", repeat=True),
               label("wc-0003-0", "expressing", "multimedia", batch="L0009")]
    aside = {"real-train": {"wc-0004-0": "skipped in L0002"},
             "synthetic-train": {"syn-tr00002-gemini": "failed in L0003, L0007"},
             "real-test": {"wc-test0000-0": "skipped in L0004"}}
    faked = Faked(monkeypatch, pools, labels, aside)
    train, dev, first = train_model.split()
    assert train_model.TRAIN_POOLS == ("real-train", "synthetic-train")
    assert sorted(set(faked.read)) == ["real-train", "synthetic-train"]
    found = ids(train + dev)
    expected = {item.item_id for pool in ("real-train", "synthetic-train") for item in pools[pool]}
    expected -= {"wc-0001-0", "wc-0002-0", "wc-0004-0", "syn-tr00002-gemini"}
    assert len(found) == len(set(found)) and set(found) == expected
    assert set(first) == expected and not any(record.is_repeat for record in first.values())
    assert first["wc-0003-0"] == next(record for record in labels if record.item_id == "wc-0003-0")
    assert train_model.targets(dev, first) == {head: [getattr(first[item.item_id], head) for item in dev]
                                               for head in HEADS}


def test_a_synthetic_cell_stays_on_one_side_of_the_split(monkeypatch):
    pools, labels = toy_pools(n_real=50, n_cells=40)
    pools["synthetic-train"] = [item for item in pools["synthetic-train"] if item.item_id != "syn-tr00007-claude"]
    Faked(monkeypatch, pools, labels)
    train, dev, _ = train_model.split()
    sides = {}
    for side, items in (("train", train), ("dev", dev)):
        for item in items:
            sides.setdefault(cell_id_of(item) or item.item_id, set()).add(side)
    assert all(len(found) == 1 for found in sides.values())
    dev_cells = {cell_id_of(item) for item in dev if item.source == "synthetic"}
    assert len(dev_cells) == 8                                                # 20% of 40 cells
    assert sum(item.source == "synthetic" for item in dev) == 4 * 8 - ("tr00007" in dev_cells)
    assert sum(item.source == "wildchat" for item in dev) == 10               # 20% of 25 users, two items each
    assert [ids(part) for part in train_model.split()[:2]] == [ids(train), ids(dev)]     # seeded
    assert set(ids(train_model.split(seed=7)[1])) != set(ids(dev))


def test_a_wildchat_users_items_stay_on_one_side_of_the_split(monkeypatch):
    # 25 users with two items each. Drawing 10 of the 50 items one by one splits some user's pair (only 5 of 25 pairs
    # are in dev, so the chance that none is split is under 1e-5); drawing users keeps every pair together.
    pools, labels = toy_pools(n_real=50)
    Faked(monkeypatch, pools, labels)
    train, dev, _ = train_model.split()
    sides = {}
    for side, items in (("train", train), ("dev", dev)):
        for item in items:
            if item.source == "wildchat":
                sides.setdefault(item.meta["hashed_ip"], set()).add(side)
    assert len(sides) == 25 and sorted(ip for ip, found in sides.items() if len(found) > 1) == []
    assert sum(found == {"dev"} for found in sides.values()) == 5                # 20% of the users
    # A user and a cell are never one unit, even when a hashed_ip reads like a cell id.
    user = Item("wc-x-0", "wildchat", "chatgpt", (Turn("user", "a dog"),), meta={"hashed_ip": "tr00001"})
    assert train_model._unit(user) != train_model._unit(pools["synthetic-train"][0])      # syn-tr00001-chatgpt


def test_a_cell_set_aside_in_cells_train_drops_its_items_from_the_split(monkeypatch):
    pools, labels = toy_pools()
    # cells-train is the cells pool behind synthetic-train (phases.json's gen-train). A set-aside in cells-test leaves
    # synthetic-train alone, even under a training cell's id.
    aside = {"cells-train": {"tr00003": "failed in G0004, G0009"}, "cells-test": {"tr00005": "skipped in G0012"}}
    Faked(monkeypatch, pools, labels, aside)
    train, dev, _ = train_model.split()
    found = set(ids(train + dev))
    assert not found & {f"syn-tr00003-{p}" for p in PLATFORMS}
    assert {f"syn-tr00005-{p}" for p in PLATFORMS} <= found
    assert len(found) == len(pools["real-train"]) + len(pools["synthetic-train"]) - len(PLATFORMS)


@pytest.mark.parametrize("change", [{"platform": "claude"}, {"item_id": "syn--gemini"}],
                         ids=["an id that does not end with its platform", "no cell between syn- and the platform"])
def test_a_synthetic_item_with_no_cell_in_its_id_is_refused(monkeypatch, change):
    # Drawn alone, such an item could put its cell's versions on both sides of the split.
    pools, labels = toy_pools()
    old = pools["synthetic-train"][5]                                     # syn-tr00002-gemini
    new = pools["synthetic-train"][5] = dataclasses.replace(old, **change)
    labels = [dataclasses.replace(record, item_id=new.item_id) if record.item_id == old.item_id else record
              for record in labels]
    Faked(monkeypatch, pools, labels)
    with pytest.raises(ValueError, match=f"{new.item_id} has no cell"):
        train_model.split()


@pytest.mark.parametrize("meta", [None, {"conversation_hash": "0003"}, {"hashed_ip": ""}],
                         ids=["no meta", "no hashed_ip", "empty hashed_ip"])
def test_a_wildchat_item_without_a_hashed_ip_is_refused(monkeypatch, meta):
    pools, labels = toy_pools()
    pools["real-train"][3] = dataclasses.replace(pools["real-train"][3], meta=meta)
    Faked(monkeypatch, pools, labels)
    with pytest.raises(ValueError, match="wc-0003-0"):
        train_model.split()


# The heads and C

def test_heads_separate_a_separable_toy_set_and_keep_the_label_order():
    groups = list(TOPIC_GROUPS)
    assert groups != sorted(groups)              # scikit-learn's classes_ come sorted; W's rows must not
    rng = np.random.default_rng(20261201)
    X = np.repeat(np.eye(7) * 3, 20, axis=0) + rng.normal(0, 0.3, (140, 7))
    y = [group for group in groups for _ in range(20)]
    W, b = train_model.fit_head(X, y, groups, C=1.0)
    assert W.shape == (7, 7) and b.shape == (7,)
    assert predict(W, b, X, groups) == y
    W2, b2 = train_model.fit_head(X, y, groups[::-1], C=1.0)
    np.testing.assert_array_equal(W2, W[::-1])
    np.testing.assert_array_equal(b2, b[::-1])
    # A label no training item has could never be predicted, and a label outside the list has no row: both are refused.
    keep = [k for k, group in enumerate(y) if group != "multimedia"]
    with pytest.raises(ValueError, match="no training item is labelled multimedia"):
        train_model.fit_head(X[keep], [y[k] for k in keep], groups, C=1.0)
    with pytest.raises(ValueError, match="multimedia are not among"):
        train_model.fit_head(X, y, [group for group in groups if group != "multimedia"], C=1.0)


def test_C_is_chosen_by_dev_kappa_and_a_tie_takes_the_smaller(monkeypatch):
    assert train_model.C_GRID == (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    labels = list(INTENTS)
    Xdev, ydev = np.eye(3), labels                       # one dev row per label
    # Heads whose dev predictions have kappa 0 (all asking), 0.5 (asking, doing, asking) and 1.
    kappa_0 = (np.zeros((3, 3)), np.array([1.0, 0.0, 0.0]))
    kappa_half = (np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]), np.zeros(3))
    kappa_1 = (np.eye(3), np.zeros(3))
    assert [cohen_kappa(ydev, predict(W, b, Xdev, labels)) for W, b in (kappa_0, kappa_half, kappa_1)] == [0, 0.5, 1]
    tried = []

    def fit(by_C):
        def fake(X, y, labels, C):
            tried.append(C)
            return by_C[C]
        return fake

    # 3 and 30 both reach kappa 1: 3 wins.
    monkeypatch.setattr(train_model, "fit_head", fit(dict(zip(train_model.C_GRID, (kappa_0, kappa_half, kappa_half,
                                                                                    kappa_1, kappa_half, kappa_1)))))
    assert train_model.choose_C(np.zeros((3, 3)), labels, Xdev, ydev, labels) == 3.0
    assert sorted(tried) == list(train_model.C_GRID)
    monkeypatch.setattr(train_model, "fit_head", fit({C: kappa_half for C in train_model.C_GRID}))
    assert train_model.choose_C(np.zeros((3, 3)), labels, Xdev, ydev, labels) == 0.1


# The learning curve

def blobs(n, seed, rare_from=None):
    """n rows of 10 features, where an item's intent and topic group each add 1.5 to a feature of their own, plus
    noise. With rare_from, expressing and other_unknown come only from that row on, so the rows before it lack them."""
    rng = np.random.default_rng(seed)
    if rare_from is None:
        intent, group = rng.integers(0, 3, n), rng.integers(0, 7, n)
    else:
        intent, group = rng.integers(0, 2, n), rng.integers(0, 6, n)
        intent[rare_from:], group[rare_from:] = 2, 6
    X = rng.normal(0, 1, (n, 10))
    X[np.arange(n), intent] += 1.5
    X[np.arange(n), 3 + group] += 1.5
    return X, {"intent": [INTENTS[k] for k in intent], "topic_group": [TOPIC_GROUPS[k] for k in group]}


def curve_and_fits(monkeypatch, Xtr, ytr, Xdev, ydev):
    """learning_curve's points, and each fit_head call it made as (rows of X, rows of y, labels, C), in order."""
    fits, fit_head = [], train_model.fit_head

    def recording(X, y, labels, C):
        fits.append((len(X), len(y), list(labels), C))
        return fit_head(X, y, labels, C)

    monkeypatch.setattr(train_model, "fit_head", recording)
    curve = train_model.learning_curve(Xtr, ytr, Xdev, ydev)
    monkeypatch.setattr(train_model, "fit_head", fit_head)
    return curve, fits


def on_its_rows(curve):
    """The fits a curve takes: at each point, both heads at every C, each on exactly the point's n rows."""
    return [(point["n"], point["n"], labels, C) for point in curve for labels in HEADS.values() for C in train_model.C_GRID]


def test_the_learning_curve_reports_each_size_and_the_last_doubling_gain(monkeypatch):
    assert train_model.CURVE_SIZES == (400, 800, 1600)
    # The first 1,600 training rows hold no expressing and no other_unknown, which fit_head refuses, so only random
    # subsets of 400, 800 and 1,600 rows can be fitted.
    Xtr, ytr = blobs(2000, 1, rare_from=1600)
    Xdev, ydev = blobs(300, 2)
    curve, fits = curve_and_fits(monkeypatch, Xtr, ytr, Xdev, ydev)
    # The CURVE_SIZES below 2,000, then half of 2,000, then all of it.
    assert [point["n"] for point in curve] == [400, 800, 1000, 1600, 2000]
    assert all(set(point) == {"n", "kappa_intent", "kappa_topic_group"} for point in curve)
    # Each point is fitted on its n rows alone; a curve fitted on all the rows at every point would gain nothing.
    assert fits == on_its_rows(curve)
    # The last point is all the training rows, each head at its chosen C.
    for head, labels in HEADS.items():
        W, b = train_model.fit_head(Xtr, ytr[head], labels, train_model.choose_C(Xtr, ytr[head], Xdev, ydev[head], labels))
        assert curve[-1][f"kappa_{head}"] == cohen_kappa(ydev[head], predict(W, b, Xdev, labels))
    # The last doubling ends at all the training rows: 1,000 to 2,000, not 800 to 1,600.
    assert train_model.last_doubling(curve) == {
        "from": 1000, "to": 2000, "gain_intent": curve[4]["kappa_intent"] - curve[2]["kappa_intent"],
        "gain_topic_group": curve[4]["kappa_topic_group"] - curve[2]["kappa_topic_group"]}
    assert train_model.learning_curve(Xtr, ytr, Xdev, ydev) == curve                    # seeded
    point = lambda n, kappa: {"n": n, "kappa_intent": kappa, "kappa_topic_group": kappa / 2}
    assert train_model.last_doubling([point(300, 0.5)]) is None                          # one size: no doubling


def test_an_odd_number_of_training_rows_has_its_half_and_its_last_doubling(monkeypatch):
    # 801 rows: the half, 801 // 2 = 400, is a CURVE_SIZES size already and appears once, and the last doubling is
    # 400 to 801, not 400 to 800.
    Xtr, ytr = blobs(801, 3)
    Xdev, ydev = blobs(300, 2)
    curve, fits = curve_and_fits(monkeypatch, Xtr, ytr, Xdev, ydev)
    assert [point["n"] for point in curve] == [400, 800, 801]
    assert fits == on_its_rows(curve)
    assert train_model.last_doubling(curve) == {
        "from": 400, "to": 801, "gain_intent": curve[2]["kappa_intent"] - curve[0]["kappa_intent"],
        "gain_topic_group": curve[2]["kappa_topic_group"] - curve[0]["kappa_topic_group"]}
    # On the real split's size: 2,481 // 2 = 1,240, so the doubling is 1,240 to 2,481.
    point = lambda n, kappa: {"n": n, "kappa_intent": kappa, "kappa_topic_group": kappa / 2}
    assert train_model.last_doubling([point(400, 0.5), point(800, 0.6), point(1240, 0.64), point(1600, 0.65),
                                      point(2481, 0.68)]) == {
        "from": 1240, "to": 2481, "gain_intent": pytest.approx(0.04), "gain_topic_group": pytest.approx(0.02)}


# The base

def test_a_smaller_base_within_a_hundredth_wins(monkeypatch):
    def choose(table):
        """choose_base over candidates scored as table says: name -> ((kappa intent, kappa topic group), bytes)."""
        def score(name, train, dev, first):
            (intent, topic_group), size = table[name]
            return train_model.Candidate(name, {"intent": 1.0, "topic_group": 3.0},
                                         {"intent": intent, "topic_group": topic_group}, size)
        monkeypatch.setattr(train_model, "score_base", score)
        return train_model.choose_base([], [], {}, list(table))

    assert (train_model.BASE_MARGIN, train_model.MAX_BYTES) == (0.01, 10_000_000)
    # Mean kappa: small 0.6955, mid 0.700, big 0.706. mid is 0.006 below big and smaller, so it wins; small is 0.0105
    # below.
    out = choose({"org/small": ((0.70, 0.691), 2_800_000), "org/mid": ((0.71, 0.69), 4_700_000),
                  "org/big": ((0.72, 0.692), 8_500_000)})
    assert (out["pick"], out["best"], out["dropped"]) == ("org/mid", "org/big", {})
    assert out["candidates"]["org/big"].kappa == {"intent": 0.72, "topic_group": 0.692}
    assert out["candidates"]["org/big"].mean_kappa == pytest.approx(0.706)
    assert out["candidates"]["org/small"].bytes == 2_800_000
    # Exactly a hundredth below counts as within, though 0.71 - 0.70 is 0.010000000000000009 in floats.
    out = choose({"org/small": ((0.70, 0.70), 2_800_000), "org/big": ((0.71, 0.71), 8_500_000)})
    assert out["pick"] == "org/small"
    # A file over 10 MB is dropped with the reason, however good; 10,000,000 bytes fit.
    out = choose({"org/huge": ((0.9, 0.9), 10_000_001), "org/big": ((0.71, 0.71), 10_000_000)})
    assert out["pick"] == "org/big" and list(out["dropped"]) == ["org/huge"]
    assert "10,000,001 bytes" in out["dropped"]["org/huge"]
    with pytest.raises(ValueError, match="org/huge"):
        choose({"org/huge": ((0.9, 0.9), 10_000_001)})


def test_each_candidate_is_scored_on_the_dev_items_at_its_chosen_C(monkeypatch, toy_bases):
    Faked(monkeypatch, *toy_pools())
    train, dev, first = train_model.split()
    out = train_model.choose_base(train, dev, first)
    assert list(out["candidates"]) == list(BASES) and out["dropped"] == {}
    for name, candidate in out["candidates"].items():
        p = candidate.prepared
        assert p.base is BASES[name] and p.Xtr.shape == (len(train), 2 * BASES[name].vectors.shape[1] + 2)
        assert p.ytr == train_model.targets(train, first) and p.ydev == train_model.targets(dev, first)
        # The dev rows' scalars are standardized with the training rows' mean and std.
        mean, std = p.raw_train[:, -2:].mean(axis=0), p.raw_train[:, -2:].std(axis=0)
        np.testing.assert_allclose(p.Xdev[:, -2:], (p.raw_dev[:, -2:] - mean) / std, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(p.Xdev[:, :-2], p.raw_dev[:, :-2])
        for head, labels in HEADS.items():
            assert candidate.C[head] == train_model.choose_C(p.Xtr, p.ytr[head], p.Xdev, p.ydev[head], labels)
            W, b = train_model.fit_head(p.Xtr, p.ytr[head], labels, candidate.C[head])
            assert candidate.kappa[head] == cohen_kappa(p.ydev[head], predict(W, b, p.Xdev, labels))
    sizes = [candidate.bytes for candidate in out["candidates"].values()]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3
    # A limit between the two largest files drops the largest.
    monkeypatch.setattr(train_model, "MAX_BYTES", (sizes[1] + sizes[2]) // 2)
    out = train_model.choose_base(train, dev, first)
    assert list(out["dropped"]) == ["org/toy-8"] and f"{sizes[2]:,} bytes" in out["dropped"]["org/toy-8"]
    assert out["pick"] in ("org/toy-2", "org/toy-4")


# The model file

def test_build_refits_each_head_on_train_plus_dev_at_its_C_and_no_test_item_reaches_it(monkeypatch, toy_bases):
    pools, labels = toy_pools()
    Faked(monkeypatch, pools, labels)
    train, dev, first = train_model.split()
    chosen = train_model.choose_base(train, dev, first, ["org/toy-4"])["candidates"]["org/toy-4"]
    fits, featurized = [], []
    fit_head, featurize = train_model.fit_head, features.featurize

    def recording_fit(X, y, labels, C):
        fits.append((len(X), list(y), C, fit_head(X, y, labels, C)))
        return fits[-1][-1]

    monkeypatch.setattr(train_model, "fit_head", recording_fit)
    monkeypatch.setattr(features, "featurize", lambda items, embedder: featurized.extend(ids(items)) or featurize(items, embedder))
    path = train_model.build(1, "org/toy-4")
    assert path == store.data_dir() / "models" / "v1-toy-4.bin"
    assert set(featurized) == set(ids(train + dev))
    assert not set(featurized) & set(ids(pools["real-test"] + pools["synthetic-test"]))
    # The last two fits are the file's heads: every training and dev item, at the C chosen on dev.
    targets = train_model.targets(train + dev, first)
    assert [fit[:3] for fit in fits[-2:]] == [(len(train) + len(dev), targets[head], chosen.C[head]) for head in HEADS]
    model = model_file.read_model(path)
    assert (model.header["classifier_version"], model.header["base"]) == (1, "org/toy-4")
    embedder = features.Embedder(BASES["org/toy-4"].tokenizer_json, *features.quantize(BASES["org/toy-4"].vectors))
    raw = features.featurize(train + dev, embedder)
    assert model.header["scalar_mean"] == raw[:, -2:].mean(axis=0).tolist()
    assert model.header["scalar_std"] == raw[:, -2:].std(axis=0).tolist()
    assert model.header["scalar_mean"] != features.featurize(train, embedder)[:, -2:].mean(axis=0).tolist()
    for (_, _, _, (W, b)), head in zip(fits[-2:], HEADS):
        for item in train + dev:
            z = W @ model.features(item) + b
            np.testing.assert_allclose(model.predict(item)[head][1], np.exp(z - z.max()) / np.exp(z - z.max()).sum(),
                                       rtol=0, atol=1e-5)


def test_a_scalar_constant_in_training_is_divided_by_1(monkeypatch, toy_bases):
    # Every target has 2 words, so log_words is log1p(2) on every row, where np.std gives about 1e-16, not 0.
    Faked(monkeypatch, *toy_pools(words=2))
    train, dev, _ = train_model.split()
    embedder = features.Embedder(BASES["org/toy-4"].tokenizer_json, *features.quantize(BASES["org/toy-4"].vectors))
    raw = features.featurize(train + dev, embedder)
    assert (raw[:, -2] == np.log1p(2)).all() and 0 < raw[:, -2:].std(axis=0)[0] < 1e-9
    header = model_file.read_model(train_model.build(1, "org/toy-4")).header
    assert header["scalar_std"][0] == 1.0 and header["scalar_mean"][0] == pytest.approx(np.log1p(2), abs=1e-12)
    assert header["scalar_std"][1] == raw[:, -2:].std(axis=0)[1] > 0.1      # log_position varies, and is divided by its std


def test_a_version_is_written_once_and_again_only_with_the_same_bytes(monkeypatch, toy_bases):
    faked = Faked(monkeypatch, *toy_pools())
    path = train_model.build(1, "org/toy-4")
    data = path.read_bytes()
    assert train_model.build(1, "org/toy-4") == path and path.read_bytes() == data        # the same training again
    # Another label gives other weights, so other bytes for version 1: refused, and the file stays.
    faked.labels[0] = label(faked.labels[0].item_id, "expressing", "multimedia")
    with pytest.raises(ValueError, match="version 1"):
        train_model.build(1, "org/toy-4")
    assert path.read_bytes() == data
    # Another base is another file for version 1: refused too.
    with pytest.raises(ValueError, match="version 1"):
        train_model.build(1, "org/toy-8")
    assert train_model.build(2, "org/toy-8").name == "v2-toy-8.bin"
    assert sorted(p.name for p in path.parent.iterdir()) == ["v1-toy-4.bin", "v2-toy-8.bin"]     # no temporary files


def test_a_version_recorded_in_its_report_takes_only_the_recorded_bytes(monkeypatch, toy_bases):
    faked = Faked(monkeypatch, *toy_pools())
    path = train_model.build(1, "org/toy-4")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    # model-eval records version 1 as the model sha256 in reports/v1/metrics.json, which git keeps, while git ignores
    # data/models/. With the file gone, only the record still knows version 1.
    record = store.reports_dir() / "v1" / "metrics.json"
    record.parent.mkdir()
    record.write_text(json.dumps({"model": {"file": path.name, "sha256": digest}}), encoding="utf-8")
    path.unlink()
    first = faked.labels[0]
    faked.labels[0] = label(first.item_id, "expressing", "multimedia")
    for base in ("org/toy-4", "org/toy-8"):
        with pytest.raises(ValueError, match="version 1 is recorded in") as refused:
            train_model.build(1, base)
        assert "new version number" in str(refused.value) and "delete" not in str(refused.value)
    assert list(path.parent.iterdir()) == []
    # The recorded bytes are written again.
    faked.labels[0] = first
    assert hashlib.sha256(train_model.build(1, "org/toy-4").read_bytes()).hexdigest() == digest


def test_a_file_over_10_MB_or_below_version_1_is_not_written(monkeypatch):
    rng = np.random.default_rng(1)
    q, scale = features.quantize(BASES["org/toy-4"].vectors)
    model = {"tokenizer_json": BASES["org/toy-4"].tokenizer_json, "q": q, "scale": scale,
             "scalar_mean": np.array([1.0, 0.5]), "scalar_std": np.array([0.5, 1.0]),
             "heads": {head: (labels, rng.standard_normal((len(labels), 10)), rng.standard_normal(len(labels)))
                       for head, labels in HEADS.items()}}
    size = len(model_file.write_model(store.data_dir() / "scratch.bin", version=1, base_name="org/toy-4", **model).read_bytes())
    monkeypatch.setattr(train_model, "MAX_BYTES", size - 1)
    with pytest.raises(ValueError, match=f"{size:,} bytes"):
        train_model.write_version(1, "org/toy-4", **model)
    assert not (store.data_dir() / "models").exists() or not list((store.data_dir() / "models").iterdir())
    monkeypatch.setattr(train_model, "MAX_BYTES", size)
    assert len(train_model.write_version(1, "org/toy-4", **model).read_bytes()) == size
    for version in (0, -1, True):
        with pytest.raises(ValueError, match="whole number from 1"):
            train_model.write_version(version, "org/toy-4", **model)
    assert sorted(p.name for p in (store.data_dir() / "models").iterdir()) == ["v1-toy-4.bin"]


# The command

def test_model_train_prints_the_bases_the_pick_the_curve_and_the_file(monkeypatch, toy_bases, capsys):
    faked = Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    assert cli.main(["model-train", "--version", "3"]) == 0
    assert set(faked.read) == {"real-train", "synthetic-train"}
    out = capsys.readouterr().out
    train, dev, first = train_model.split()
    choice = train_model.choose_base(train, dev, first)
    picked = choice["candidates"][choice["pick"]]
    curve = train_model.learning_curve(picked.prepared.Xtr, picked.prepared.ytr, picked.prepared.Xdev, picked.prepared.ydev)
    path = store.data_dir() / "models" / f"v3-{choice['pick'].split('/')[1]}.bin"
    assert out.startswith(f"Split: {len(train)} training and {len(dev)} dev items (dev: 20% of real-train's users "
                          "and of synthetic-train's cells).\n")
    for name, candidate in choice["candidates"].items():
        assert (f"  {name} at revision {BASES[name].revision}: intent {candidate.kappa['intent']:.3f} "
                f"(C {candidate.C['intent']:g}), topic group {candidate.kappa['topic_group']:.3f} "
                f"(C {candidate.C['topic_group']:g}), mean {candidate.mean_kappa:.3f}; {candidate.bytes:,} bytes\n") in out
    assert f"Picked {choice['pick']}" in out
    assert f"C: intent {picked.C['intent']:g}, topic group {picked.C['topic_group']:g}.\n" in out
    assert [point["n"] for point in curve] == [20, 40, len(train)]
    for point in curve:
        assert f"{point['n']:,}" in out and f"intent {point['kappa_intent']:.3f}, topic group {point['kappa_topic_group']:.3f}" in out
    gain = train_model.last_doubling(curve)
    assert f"Last doubling, {gain['from']:,} to {gain['to']:,} items: intent {gain['gain_intent']:+.3f}" in out
    assert out.endswith(f"Wrote {path}, {path.stat().st_size:,} bytes.\n")
    # --base trains that base alone; the same version with other bytes is one line on stderr and exit code 1.
    assert cli.main(["model-train", "--version", "4", "--base", "org/toy-2"]) == 0
    out = capsys.readouterr().out
    assert "Picked org/toy-2: the only candidate.\n" in out and "org/toy-4" not in out
    faked.labels[0] = label(faked.labels[0].item_id, "expressing", "multimedia")
    assert cli.main(["model-train", "--version", "4", "--base", "org/toy-2"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "version 4" in err


def test_model_train_names_its_file_by_the_path_from_the_repo_root(monkeypatch, toy_bases, tmp_path, capsys):
    # So that the printout goes into reports/v<N>/train.txt as it is, with no machine path in it.
    Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    monkeypatch.setattr(cli, "REPO_ROOT", tmp_path)
    monkeypatch.setenv("CHATCLS_DATA", str(tmp_path / "data"))
    assert cli.main(["model-train", "--version", "2", "--base", "org/toy-4"]) == 0
    size = (tmp_path / "data" / "models" / "v2-toy-4.bin").stat().st_size
    assert capsys.readouterr().out.endswith(f"\nWrote data/models/v2-toy-4.bin, {size:,} bytes.\n")


def test_a_base_with_no_pin_floats_and_model_train_prints_its_revision(monkeypatch, tmp_path, capsys):
    # The real fetch_base, with the Hub faked: model_info reports the latest revision, c0ffee.
    Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    write_base(tmp_path / "hub")
    asked = []
    monkeypatch.setattr(embed, "model_info", lambda repo_id, revision=None: asked.append(("model_info", revision))
                        or SimpleNamespace(sha="c0ffee", card_data=SimpleNamespace(license="mit")))
    monkeypatch.setattr(embed, "snapshot_download", lambda **kwargs: asked.append(("snapshot_download", kwargs["revision"]))
                        or str(tmp_path / "hub"))
    assert "org/floating" not in embed.REVISIONS
    assert cli.main(["model-train", "--version", "1", "--base", "org/floating"]) == 0
    assert asked == [("model_info", None), ("snapshot_download", "c0ffee")]
    assert "\n  org/floating at revision c0ffee: intent " in capsys.readouterr().out
