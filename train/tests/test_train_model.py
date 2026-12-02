"""Training v2: the split, the heads, the scaling and C, the learning curve, the choice of base, the shift with its dev
check, and the model file. The pools, labels and set-asides are faked as in test_relabel.py, and the phases as in
test_evaluate.py; the bases are toy ones over helpers.py's tokenizer, and nothing downloads."""

import dataclasses
import hashlib
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest

from chatcls import cli, embed, features, model_file, rebalance, store, train_model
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


@pytest.fixture
def any_residual(monkeypatch):
    """SHIFT_MAX_RESIDUAL lifted to 1, for a test about something else. Most of toy_pools' 40 WildChat items come in
    pairs with the same words, so the same features, and a pair's labels move together. So a toy shift can miss its
    target by a row, 2.5 points, where a row of the real 3,000 is 0.03."""
    monkeypatch.setattr(train_model, "SHIFT_MAX_RESIDUAL", 1.0)


def ids(items):
    return [item.item_id for item in items]


def predict(W, b, X, labels):
    return [labels[k] for k in np.argmax(X @ W.T + b, axis=1)]


def softmax(z):
    p = np.exp(z - z.max())
    return p / p.sum()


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


# The heads, the scaling and C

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


def raw_rows(seed, n=50):
    """n seeded feature rows shaped like the real ones: 8 embedding columns with mean about 0.05 and sd about 0.06,
    then the two scalars as log1p of counts."""
    rng = np.random.default_rng(seed)
    raw = rng.normal(0.05, 0.06, (n, 10))
    raw[:, -2:] = np.log1p(rng.integers(1, 40, (n, 2)))
    return raw


def a_head(seed):
    """Seeded W [7, 10] and b [7]."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal((7, 10)), rng.standard_normal(7)


def test_the_scalars_kind_folds_to_the_same_W_and_b():
    raw = raw_rows(1)
    scaling = train_model.scaling_of(raw, "scalars")
    # v1's scaling: the scalars standardized with _scalar_stats, the embedding columns as they are.
    mean, std = train_model._scalar_stats(raw)
    X = scaling.apply(raw)
    assert np.array_equal(X[:, :-2], raw[:, :-2]) and np.array_equal(X[:, -2:], (raw[:, -2:] - mean) / std)
    W, b = a_head(2)
    folded_W, folded_b = scaling.fold(W, b)
    # Equal, not close, so that a v1 file trained again through the fold would keep its bytes.
    assert np.array_equal(folded_W, W) and np.array_equal(folded_b, b)


def test_the_all_kind_folds_so_the_reader_gets_the_same_logits():
    raw = raw_rows(3)
    raw[:, 2] = 0.1
    assert 0 < raw.std(axis=0)[2] < train_model.MIN_STD            # about 4e-17 for a constant column, not 0
    scaling = train_model.scaling_of(raw, "all")
    X = scaling.apply(raw)
    # Every column standardized over raw's rows; the constant one only centred, since dividing it by 4e-17 would blow
    # it up.
    assert scaling.kind == "all" and scaling.divisor[2] == 1.0
    np.testing.assert_allclose(X.mean(axis=0), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.delete(X.std(axis=0), 2), 1, rtol=1e-12)
    W, b = a_head(4)
    folded_W, folded_b = scaling.fold(W, b)
    # The reader standardizes only the scalars, with the header's mean and std (model_file.ModelFile.features).
    mean, std = scaling.header()
    reader = raw.copy()
    reader[:, -2:] = (raw[:, -2:] - mean) / std
    np.testing.assert_allclose(reader @ folded_W.T + folded_b, X @ W.T + b, rtol=0, atol=1e-9, equal_nan=False)


def test_both_kinds_write_the_same_header():
    raw = raw_rows(5)
    scalars, every = (train_model.scaling_of(raw, kind).header() for kind in ("scalars", "all"))
    assert np.array_equal(scalars[0], every[0]) and np.array_equal(scalars[1], every[1])
    # _scalar_stats' to the last bit, as v1 wrote it, so the file's scalar_mean and scalar_std fit every head.
    mean, std = train_model._scalar_stats(raw)
    assert np.array_equal(scalars[0], mean) and np.array_equal(scalars[1], std)
    with pytest.raises(ValueError, match="'none'"):
        train_model.scaling_of(raw, "none")


def test_a_head_takes_the_kind_and_C_with_the_best_dev_kappa(monkeypatch):
    assert train_model.C_GRID == (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
    assert train_model.SCALINGS == ("scalars", "all")
    labels = list(INTENTS)
    # Three embedding columns, then the two scalars. The training rows' embedding columns have mean 0 and std 2, so
    # "all" halves them and "scalars" leaves them: a fit's first value, 2 or 1, gives its kind.
    raw_tr = np.array([[2.0, 2.0, 2.0, 0.0, 1.0], [-2.0, -2.0, -2.0, 1.0, 0.0]] * 2)
    # One dev row per label, high on a column of its own under either kind.
    raw_dev, ydev = np.hstack([10 * np.eye(3), np.zeros((3, 2))]), labels
    # Heads whose dev predictions have kappa 0 (all asking), 0.5 (asking, doing, asking) and 1, under either kind.
    pad = np.zeros((3, 2))
    kappa_0 = (np.zeros((3, 5)), np.array([1.0, 0.0, 0.0]))
    kappa_half = (np.hstack([[[1.0, 0.0, 1.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]], pad]), np.zeros(3))
    kappa_1 = (np.hstack([np.eye(3), pad]), np.zeros(3))
    for kind in train_model.SCALINGS:
        Xdev = train_model.scaling_of(raw_tr, kind).apply(raw_dev)
        heads = (kappa_0, kappa_half, kappa_1)
        assert [cohen_kappa(ydev, predict(W, b, Xdev, labels)) for W, b in heads] == [0, 0.5, 1]
    tried = []

    def choose(by_kind_and_C):
        """_best_config with each (kind, C)'s head from by_kind_and_C, kappa_half where it has none."""
        def fake(X, y, labels, C):
            tried.append(({2.0: "scalars", 1.0: "all"}[float(X[0, 0])], C))
            return by_kind_and_C.get(tried[-1], kappa_half)

        tried.clear()
        monkeypatch.setattr(train_model, "fit_head", fake)
        config = train_model._best_config(raw_tr, ["asking", "doing", "expressing", "asking"], raw_dev, ydev, labels)
        assert tried == [(kind, C) for kind in train_model.SCALINGS for C in train_model.C_GRID]
        return config

    # All tie: "scalars" at the smallest C.
    config = choose({})
    assert (config.kind, config.C, config.kappa) == ("scalars", 0.01, 0.5)
    # "all" strictly better at C 0.1. It ties at 10 after that, which does not move to the larger C.
    config = choose({("all", 0.1): kappa_1, ("all", 10.0): kappa_1, ("scalars", 0.3): kappa_0})
    assert (config.kind, config.C, config.kappa) == ("all", 0.1, 1.0)
    assert config.W is kappa_1[0] and config.b is kappa_1[1] and config.scaling.kind == "all"
    np.testing.assert_array_equal(config.scaling.apply(raw_tr)[:, :3], raw_tr[:, :3] / 2)   # the training rows' scaling
    # A tie between the kinds keeps "scalars", even where "all" reaches it at a smaller C.
    config = choose({("scalars", 3.0): kappa_1, ("all", 0.01): kappa_1})
    assert (config.kind, config.C) == ("scalars", 3.0)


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
    """learning_curve's points, and each fit_head call it made as (rows of X, rows of y, labels, C, kind), in order.
    The kind is "all" when every column of the fit's rows has mean 0; under "scalars" only the two scalars do."""
    fits, fit_head = [], train_model.fit_head

    def recording(X, y, labels, C):
        kind = "all" if np.allclose(X.mean(axis=0), 0, atol=1e-9) else "scalars"
        fits.append((len(X), len(y), list(labels), C, kind))
        return fit_head(X, y, labels, C)

    monkeypatch.setattr(train_model, "fit_head", recording)
    curve = train_model.learning_curve(Xtr, ytr, Xdev, ydev)
    monkeypatch.setattr(train_model, "fit_head", fit_head)
    return curve, fits


def on_its_rows(curve):
    """The fits a curve takes: at each point, both heads at every kind and C, each on exactly the point's n rows."""
    return [(point["n"], point["n"], labels, C, kind) for point in curve for labels in HEADS.values()
            for kind in train_model.SCALINGS for C in train_model.C_GRID]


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
    # The last point is all the training rows, each head at its chosen kind and C.
    for head, labels in HEADS.items():
        config = train_model._best_config(Xtr, ytr[head], Xdev, ydev[head], labels)
        scaling = train_model.scaling_of(Xtr, config.kind)
        W, b = train_model.fit_head(scaling.apply(Xtr), ytr[head], labels, config.C)
        assert curve[-1][f"kappa_{head}"] == cohen_kappa(ydev[head], predict(W, b, scaling.apply(Xdev), labels))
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
                                         {"intent": "scalars", "topic_group": "all"},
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
        assert p.base is BASES[name] and p.raw_train.shape == (len(train), 2 * BASES[name].vectors.shape[1] + 2)
        assert (ids(p.train_items), ids(p.dev_items), len(p.raw_dev)) == (ids(train), ids(dev), len(dev))
        assert p.ytr == train_model.targets(train, first) and p.ydev == train_model.targets(dev, first)
        # "scalars" standardizes the dev rows' scalars with the training rows' mean and std, and leaves the rest raw.
        mean, std = p.raw_train[:, -2:].mean(axis=0), p.raw_train[:, -2:].std(axis=0)
        Xdev = train_model.scaling_of(p.raw_train, "scalars").apply(p.raw_dev)
        np.testing.assert_allclose(Xdev[:, -2:], (p.raw_dev[:, -2:] - mean) / std, rtol=0, atol=1e-12)
        np.testing.assert_array_equal(Xdev[:, :-2], p.raw_dev[:, :-2])
        for head, labels in HEADS.items():
            config = train_model._best_config(p.raw_train, p.ytr[head], p.raw_dev, p.ydev[head], labels)
            assert (candidate.C[head], candidate.scaling[head]) == (config.C, config.kind)
            # Fitted on the training rows and scored on the dev rows, both scaled with the training rows' scaling.
            scaling = train_model.scaling_of(p.raw_train, config.kind)
            W, b = train_model.fit_head(scaling.apply(p.raw_train), p.ytr[head], labels, config.C)
            assert candidate.kappa[head] == cohen_kappa(p.ydev[head], predict(W, b, scaling.apply(p.raw_dev), labels))
    sizes = [candidate.bytes for candidate in out["candidates"].values()]
    assert sizes == sorted(sizes) and len(set(sizes)) == 3
    # A limit between the two largest files drops the largest.
    monkeypatch.setattr(train_model, "MAX_BYTES", (sizes[1] + sizes[2]) // 2)
    out = train_model.choose_base(train, dev, first)
    assert list(out["dropped"]) == ["org/toy-8"] and f"{sizes[2]:,} bytes" in out["dropped"]["org/toy-8"]
    assert out["pick"] in ("org/toy-2", "org/toy-4")


# The shift and the dev check

# WildChat's label mix in the skewed toy: each head leans on its first label.
WILDCHAT_MIX = {"intent": (0.7, 0.2, 0.1), "topic_group": (0.4, 0.2, 0.1, 0.1, 0.1, 0.05, 0.05)}


def skewed(n_users, n_cells, seed, side="tr", even=True):
    """One side of a toy split, with raw rows in place of chats: n_users WildChat users with two items each and n_cells
    cells on the four platforms, their raw feature rows [n, 10], and each head's labels. WildChat's labels follow
    WILDCHAT_MIX. The synthetic chats' are even, so the pooled shares are not WildChat's, or with even False follow
    WILDCHAT_MIX too, so that a head's prior is WildChat's. Each label adds 0.5 to a feature of its own (intent:
    columns 0 to 2; topic group: 3 to 9) over unit noise, a weak signal, so the most likely label leans on the prior's
    common one."""
    rng = np.random.default_rng(seed)
    items = [Item(f"wc-{side}{k:04d}-0", "wildchat", "chatgpt", (Turn("user", "a cat"),),
                  meta={"hashed_ip": f"ip-{side}{k // 2:04d}"}) for k in range(2 * n_users)]
    items += [Item(f"syn-{side}{cell:05d}-{platform}", "synthetic", platform, (Turn("user", "a cat"),))
              for cell in range(n_cells) for platform in PLATFORMS]
    real = np.array([item.source == "wildchat" for item in items])
    raw, y = rng.normal(0, 1, (len(items), 10)), {}
    for (head, labels), first in zip(HEADS.items(), (0, 3)):
        mixed = rng.choice(len(labels), len(items), p=WILDCHAT_MIX[head])
        codes = np.where(real | (not even), mixed, rng.integers(0, len(labels), len(items)))
        raw[np.arange(len(items)), first + codes] += 0.5
        y[head] = [labels[k] for k in codes]
    return items, raw, y


def no_model_file():
    models = store.data_dir() / "models"
    return not models.exists() or not list(models.iterdir())


def test_no_item_gets_logits_from_a_head_that_saw_its_unit(monkeypatch):
    assert train_model.FOLDS == 5
    items, raw, y = skewed(30, 20, 3)                       # 50 units: 30 users and 20 cells, 140 rows
    units = [train_model._unit(item) for item in items]
    marked = raw.copy()
    marked[:, 0] = np.arange(len(raw))                      # "scalars" leaves an embedding column as it is
    fits, fit_head = [], train_model.fit_head

    def numbered(X, y, labels, C):
        """A head whose logits name its fit: W is 0, and b is the fit's number for the first label."""
        fits.append(X[:, 0].astype(int))
        return np.zeros((len(labels), X.shape[1])), np.eye(len(labels))[0] * (len(fits) - 1)

    def folds(seed=train_model.SEED):
        """Each row's fold, read from its logits."""
        fits.clear()
        Z = train_model.out_of_fold_logits(marked, y["intent"], units, INTENTS, "scalars", 1.0, seed=seed)
        return Z[:, 0].astype(int)

    monkeypatch.setattr(train_model, "fit_head", numbered)
    fold = folds()
    assert len(fits) == 5 and sorted(set(fold)) == [0, 1, 2, 3, 4]
    for f, rows in enumerate(fits):
        held = np.flatnonzero(fold == f)
        # A fold's rows and its head's rows are all the rows, each once: every row gets logits once, from the one
        # head that left its fold out ...
        assert sorted([*held, *rows]) == list(range(len(raw)))
        # ... and no unit has rows on both sides.
        assert not {units[i] for i in held} & {units[i] for i in rows}
    # The distinct units, sorted, shuffled with the seed and dealt to the folds in turn.
    dealt = sorted(set(units))
    random.Random(f"{train_model.SEED}:folds").shuffle(dealt)
    assert fold.tolist() == [dealt.index(unit) % 5 for unit in units]
    assert np.array_equal(folds(), fold) and not np.array_equal(folds(seed=7), fold)
    # With real heads: a fold's logits are those of a head fitted at C on the other folds' rows, scaled over those rows.
    monkeypatch.setattr(train_model, "fit_head", fit_head)
    Z = train_model.out_of_fold_logits(raw, y["topic_group"], units, TOPIC_GROUPS, "all", 0.3)
    for f in range(5):
        held, rest = fold == f, fold != f
        scaling = train_model.scaling_of(raw[rest], "all")
        W, b = fit_head(scaling.apply(raw[rest]), [label for label, r in zip(y["topic_group"], rest) if r],
                        TOPIC_GROUPS, 0.3)
        np.testing.assert_allclose(Z[held], scaling.apply(raw[held]) @ W.T + b, rtol=0, atol=1e-9)


def test_the_shift_is_fitted_on_wildchat_rows_to_wildchat_shares(monkeypatch):
    items, raw, y = skewed(100, 50, 4)                      # 200 WildChat items and 200 synthetic ones
    real = np.array([item.source == "wildchat" for item in items])
    units = [train_model._unit(item) for item in items]
    sizes, searches = [], []
    fit_head, fit_shift = train_model.fit_head, rebalance.fit_shift
    monkeypatch.setattr(train_model, "fit_head",
                        lambda X, y, labels, C: sizes.append(len(X)) or fit_head(X, y, labels, C))
    monkeypatch.setattr(rebalance, "fit_shift", lambda Z, target: searches.append((Z, target)) or fit_shift(Z, target))
    for head, labels in HEADS.items():
        sizes.clear()
        searches.clear()
        d, residual = train_model.wildchat_shift(raw, y[head], items, labels, "all", 0.3)
        (Z, target), = searches
        # The heads behind the logits are fitted on every item, synthetic ones included: each row is in four of the
        # five fits.
        assert sum(sizes) == 4 * len(items)
        # The search gets the out-of-fold logits of the WildChat rows alone, aimed at WildChat's reference shares.
        assert len(Z) == real.sum() == 200
        np.testing.assert_array_equal(Z, train_model.out_of_fold_logits(raw, y[head], units, labels, "all", 0.3)[real])
        codes = np.array([labels.index(label) for label in y[head]])
        np.testing.assert_array_equal(target, rebalance.label_shares(codes[real], len(labels)))
        found = fit_shift(Z, target)
        assert np.array_equal(d, found[0]) and residual == found[1]
        # Logits from a head fitted on every row, or the shares pooled with the synthetic chats, would not pass.
        scaling = train_model.scaling_of(raw, "all")
        W, b = fit_head(scaling.apply(raw), y[head], labels, 0.3)
        assert np.abs(scaling.apply(raw[real]) @ W.T + b - Z).max() > 0.05
        assert np.abs(rebalance.label_shares(codes, len(labels)) - target).max() > 0.05


def test_a_label_with_no_wildchat_item_stops_the_run(monkeypatch, toy_bases, capsys):
    # fit_shift cannot aim at a share of 0, so the run stops, naming the label and the items the shift is fitted on.
    pools, labels = toy_pools()
    labels = [dataclasses.replace(record, intent="asking")
              if record.item_id.startswith("wc-") and record.intent == "expressing" else record for record in labels]
    Faked(monkeypatch, pools, labels)
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    train, dev, first = train_model.split()
    assert "expressing" in train_model.targets(train, first)["intent"]           # synthetic chats still have it
    # model-train prints what it had computed, up to the curve, then the stop as one line on stderr.
    assert cli.main(["model-train", "--version", "2", "--base", "org/toy-4"]) == 1
    printed = capsys.readouterr()
    assert printed.out.startswith("Split: ") and printed.out.splitlines()[-1].startswith("Last doubling, ")
    assert printed.err.count("\n") == 1
    assert "no WildChat item in the training split is labelled expressing" in printed.err
    # build has no dev check, so it meets the label missing from the final fit's items.
    with pytest.raises(train_model.Stopped, match="no WildChat item in train plus dev is labelled expressing"):
        train_model.build(2, "org/toy-4")
    assert no_model_file()


def test_a_dev_split_with_no_item_on_a_platform_stops_the_run(monkeypatch, toy_bases, capsys):
    # The dev check reports each platform's shares, and with no claude chat it has none to report there.
    pools, labels = toy_pools()
    pools["synthetic-train"] = [item for item in pools["synthetic-train"] if item.platform != "claude"]
    Faked(monkeypatch, pools, labels)
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    assert cli.main(["model-train", "--version", "2", "--base", "org/toy-4"]) == 1
    printed = capsys.readouterr()
    assert printed.out.startswith("Split: ") and printed.out.splitlines()[-1].startswith("Last doubling, ")
    assert printed.err.count("\n") == 1 and "the dev split has no synthetic claude items" in printed.err
    assert no_model_file()


def test_the_dev_check_reports_kappa_and_share_errors_with_and_without_the_shift(monkeypatch):
    # Every chat follows WildChat's mix, so the heads' most likely label leans on the common one there.
    train_items, raw_train, ytr = skewed(200, 100, 1, even=False)
    dev_items, raw_dev, ydev = skewed(50, 25, 2, side="dv", even=False)
    p = train_model.Prepared(None, None, None, train_items, dev_items, ytr, ydev, raw_train, raw_dev)
    candidate = train_model.Candidate("org/toy", {"intent": 1.0, "topic_group": 0.3},
                                      {"intent": "scalars", "topic_group": "all"}, {"intent": 0.0, "topic_group": 0.0},
                                      0, p)
    searched, fit_shift = [], rebalance.fit_shift
    monkeypatch.setattr(rebalance, "fit_shift", lambda Z, target: searched.append(len(Z)) or fit_shift(Z, target))
    check = train_model.rebalance_check(candidate)
    # Each head's shift is fitted on the training split's 400 WildChat rows; dev items only take the report.
    assert searched == [400, 400]
    real = np.array([item.source == "wildchat" for item in dev_items])
    groups = {"wildchat": real, **{platform: np.array([item.platform == platform for item in dev_items]) & ~real
                                   for platform in PLATFORMS}}
    for head, labels in HEADS.items():
        found = check["heads"][head]
        kind, C = candidate.scaling[head], candidate.C[head]
        d, residual = train_model.wildchat_shift(raw_train, ytr[head], train_items, labels, kind, C)
        assert np.array_equal(found["d"], d) and found["residual"] == residual <= train_model.SHIFT_MAX_RESIDUAL
        # The head at its chosen scaling and C, fitted on the training split, on dev without the shift and with it.
        scaling = train_model.scaling_of(raw_train, kind)
        W, b = train_model.fit_head(scaling.apply(raw_train), ytr[head], labels, C)
        Z = scaling.apply(raw_dev) @ W.T + b
        sides = [[labels[k] for k in np.argmax(logits, axis=1)] for logits in (Z, Z + d)]
        assert found["kappa"] == tuple(cohen_kappa(ydev[head], side) for side in sides)
        assert set(found["share_errors"]) == {"wildchat", *PLATFORMS}
        for group, mask in groups.items():
            reference = [label for label, m in zip(ydev[head], mask) if m]
            for side, errors in zip(sides, found["share_errors"][group]):
                model = [label for label, m in zip(side, mask) if m]
                assert errors == pytest.approx({label: (model.count(label) - reference.count(label)) / len(reference)
                                                for label in labels}, rel=0, abs=1e-12)
        # The head over-predicts its common label on WildChat; the shift brings the largest error there down.
        without, with_ = found["share_errors"]["wildchat"]
        assert without[labels[0]] > 0.05
        assert max(map(abs, with_.values())) < max(map(abs, without.values()))
    means = tuple(sum(check["heads"][head]["kappa"][side] for head in HEADS) / 2 for side in (0, 1))
    assert check["mean_kappa"] == means and check["kappa_drop"] == means[0] - means[1]
    assert check["stop"] == (check["kappa_drop"] > train_model.KAPPA_DROP)
    # A dev split with no item on a platform has no share there to report.
    keep = [k for k, item in enumerate(dev_items) if item.platform != "claude"]
    p.dev_items, p.raw_dev = [dev_items[k] for k in keep], raw_dev[keep]
    p.ydev = {head: [labels[k] for k in keep] for head, labels in ydev.items()}
    with pytest.raises(train_model.Stopped, match="no synthetic claude items"):
        train_model.rebalance_check(candidate)


def fake_kappas(monkeypatch, *kappas):
    """rebalance_check as it is, with the dev kappas it computes taken from kappas in the order it scores them: intent
    without the shift and with it, then topic group."""
    check = getattr(train_model.rebalance_check, "unfaked", train_model.rebalance_check)
    kappa = train_model.cohen_kappa

    def faked(candidate):
        given = iter(kappas)
        monkeypatch.setattr(train_model, "cohen_kappa", lambda a, b: next(given))
        try:
            return check(candidate)
        finally:
            monkeypatch.setattr(train_model, "cohen_kappa", kappa)

    faked.unfaked = check
    monkeypatch.setattr(train_model, "rebalance_check", faked)


def test_model_train_stops_before_writing_when_the_shift_costs_dev_kappa(monkeypatch, toy_bases, capsys):
    assert train_model.KAPPA_DROP == 0.02
    Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    # Dev mean kappa 0.665 without the shift and 0.6449 with it: a drop of 0.0201.
    fake_kappas(monkeypatch, 0.71, 0.69, 0.62, 0.5998)
    with pytest.raises(train_model.Stopped, match="from 0.6650 to 0.6449") as stopped:
        train_model.run(2, "org/toy-4")
    assert "0.0201" in str(stopped.value) and "v2 is not written" in str(stopped.value)
    # The stop carries what the run had computed, under run's keys: all but the shift and the file.
    assert set(stopped.value.partial) == {"train", "dev", "choice", "curve", "doubling", "check"}
    assert no_model_file()
    # model-train prints that, the dev check included, so that train.txt keeps it; then the stop as one line on
    # stderr, with exit code 1.
    assert cli.main(["model-train", "--version", "2", "--base", "org/toy-4"]) == 1
    printed = capsys.readouterr()
    assert printed.out.startswith("Split: ")
    assert "\nDev check, intent: kappa 0.710 without the shift, 0.690 with it; " in printed.out
    assert "\nDev check, topic group: kappa 0.620 without the shift, 0.600 with it; " in printed.out
    assert printed.out.endswith("\nDev mean kappa 0.665 without the shift, 0.645 with it (-0.0201); the run stops "
                                "when the shift lowers it by more than 0.02.\n")
    assert printed.err.count("\n") == 1 and "from 0.6650 to 0.6449" in printed.err
    assert no_model_file()
    # A drop of exactly 0.02, though 0.665 - 0.645 is 0.020000000000000018 in floats: the file is written.
    fake_kappas(monkeypatch, 0.71, 0.69, 0.62, 0.60)
    out = train_model.run(2, "org/toy-4")
    assert out["check"]["kappa_drop"] > 0.02 and out["check"]["stop"] is False
    assert sorted(path.name for path in (store.data_dir() / "models").iterdir()) == ["v2-toy-4.bin"]


def test_model_train_stops_when_a_shift_misses_its_target(monkeypatch, toy_bases, capsys):
    # The bar's share rule is +-3 points; a shift that leaves a share more than a point off its target does not do its
    # job, in the dev check or in the final fit.
    assert train_model.SHIFT_MAX_RESIDUAL == 0.01
    Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    train, dev, _ = train_model.split()
    on_train = sum(item.source == "wildchat" for item in train)            # the dev check's WildChat rows
    on_both = on_train + sum(item.source == "wildchat" for item in dev)    # the final fit's
    fit_shift = rebalance.fit_shift

    def leaving(rows, residual):
        """fit_shift as it is, but a search over `rows` WildChat rows reports `residual`."""
        def search(Z, target):
            d, found = fit_shift(Z, target)
            return d, (residual if len(Z) == rows else found)
        monkeypatch.setattr(rebalance, "fit_shift", search)

    for rows, where in ((on_train, "the training split"), (on_both, "train plus dev")):
        leaving(rows, 0.0101)
        assert cli.main(["model-train", "--version", "2", "--base", "org/toy-4"]) == 1
        printed = capsys.readouterr()
        assert printed.err.count("\n") == 1
        assert f"the intent shift fitted on {where} leaves a WildChat share 1.01 points" in printed.err
        # Both heads' dev check lines either way, and the final fit's shift lines, with the residual that stopped it,
        # when the stop comes there.
        assert "\nDev check, intent: " in printed.out and "\nDev check, topic group: " in printed.out
        shifts = [line for line in printed.out.splitlines() if line.startswith("Shift (train plus dev), ")]
        assert len(shifts) == (2 if rows == on_both else 0)
        assert all(line.endswith("; residual 1.01 points.") for line in shifts) and "Wrote" not in printed.out
        assert no_model_file()
    # A residual of exactly a point is within.
    leaving(on_both, 0.01)
    assert train_model.run(2, "org/toy-4")["shift"]["topic_group"]["residual"] == 0.01


def test_the_dev_checks_baseline_is_the_kappa_the_base_was_scored_on(monkeypatch, toy_bases, any_residual):
    # Nothing faked: without the shift, the dev check's kappa is the dev kappa choose_base scored at the chosen kind
    # and C, so the baseline cannot drift from base scoring. toy-2's topic group is not perfect, so the two cannot
    # agree by both being 1.
    Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    out = train_model.run(2, "org/toy-2")
    candidate = out["choice"]["candidates"]["org/toy-2"]
    assert candidate.kappa["topic_group"] < 0.9
    assert {head: found["kappa"][0] for head, found in out["check"]["heads"].items()} == candidate.kappa


# The model file

def test_build_refits_each_head_on_train_plus_dev_at_its_C_and_no_test_item_reaches_it(monkeypatch, toy_bases):
    pools, labels = toy_pools()
    Faked(monkeypatch, pools, labels)
    train, dev, first = train_model.split()
    chosen = train_model.choose_base(train, dev, first, ["org/toy-4"])["candidates"]["org/toy-4"]
    # The toy data picks one kind for each head, so the file below holds both.
    assert set(chosen.scaling.values()) == {"scalars", "all"}
    fits, featurized, shifts = [], [], []
    fit_head, featurize, fit_shift = train_model.fit_head, features.featurize, rebalance.fit_shift

    def recording_fit(X, y, labels, C):
        fits.append((X, list(y), C, fit_head(X, y, labels, C)))
        return fits[-1][-1]

    monkeypatch.setattr(train_model, "fit_head", recording_fit)
    monkeypatch.setattr(features, "featurize", lambda items, embedder: featurized.extend(ids(items)) or featurize(items, embedder))
    monkeypatch.setattr(rebalance, "fit_shift", lambda Z, target: shifts.append(fit_shift(Z, target)) or shifts[-1])
    path = train_model.build(1, "org/toy-4")
    assert path == store.data_dir() / "models" / "v1-toy-4.bin"
    assert set(featurized) == set(ids(train + dev))
    assert not set(featurized) & set(ids(pools["real-test"] + pools["synthetic-test"]))
    # The file's heads are the fits on every training and dev item (the out-of-fold fits behind the shift take fewer),
    # scaled with the head's kind over those rows, at the C chosen on dev.
    heads = [fit for fit in fits if len(fit[0]) == len(train + dev)]
    assert len(heads) == 2 and len(shifts) == 2
    embedder = features.Embedder(BASES["org/toy-4"].tokenizer_json, *features.quantize(BASES["org/toy-4"].vectors))
    raw = features.featurize(train + dev, embedder)
    targets = train_model.targets(train + dev, first)
    for (X, y, C, _), head in zip(heads, HEADS):
        assert np.array_equal(X, train_model.scaling_of(raw, chosen.scaling[head]).apply(raw))
        assert (y, C) == (targets[head], chosen.C[head])
    model = model_file.read_model(path)
    assert (model.header["classifier_version"], model.header["base"]) == (1, "org/toy-4")
    assert model.header["scalar_mean"] == raw[:, -2:].mean(axis=0).tolist()
    assert model.header["scalar_std"] == raw[:, -2:].std(axis=0).tolist()
    assert model.header["scalar_mean"] != features.featurize(train, embedder)[:, -2:].mean(axis=0).tolist()
    # The file's probabilities are the fitted head's on the rows it was fitted on, whatever the kind, with its shift:
    # d moves every row's logits alike, so it leaves the fold as it is.
    for (X, _, _, (W, b)), (d, _), head in zip(heads, shifts, HEADS):
        for item, x in zip(train + dev, X):
            np.testing.assert_allclose(model.predict(item)[head][1], softmax(W @ x + b + d), rtol=0, atol=1e-5)


def test_a_file_with_the_all_kind_gives_the_scaled_space_probabilities(monkeypatch, toy_bases):
    # The heads are fitted with every column standardized and folded into W and b, and the reader standardizes only
    # the scalars: a wrong fold changes the probabilities, with no error.
    Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "SCALINGS", ("all",))
    train, dev, _ = train_model.split()
    fits, shifts, fit_head, fit_shift = [], [], train_model.fit_head, rebalance.fit_shift
    monkeypatch.setattr(train_model, "fit_head", lambda X, y, labels, C: fits.append((X, fit_head(X, y, labels, C)))
                        or fits[-1][1])
    monkeypatch.setattr(rebalance, "fit_shift", lambda Z, target: shifts.append(fit_shift(Z, target)) or shifts[-1])
    model = model_file.read_model(train_model.build(1, "org/toy-4"))
    embedder = features.Embedder(BASES["org/toy-4"].tokenizer_json, *features.quantize(BASES["org/toy-4"].vectors))
    raw = features.featurize(train + dev, embedder)
    # The file's heads, fitted on train plus dev; the out-of-fold fits behind the shift take fewer rows.
    heads = [fit for fit in fits if len(fit[0]) == len(train + dev)]
    assert len(heads) == 2 and len(shifts) == 2
    for (X, (W, b)), (d, _), head in zip(heads, shifts, HEADS):
        # Every column standardized over those rows. The shift is in the expected logits, and it does not touch the
        # fold.
        np.testing.assert_array_equal(X, train_model.scaling_of(raw, "all").apply(raw))
        np.testing.assert_allclose(X.mean(axis=0), 0, rtol=0, atol=1e-12)
        for item, x in zip(train + dev, X):
            np.testing.assert_allclose(model.predict(item)[head][1], softmax(W @ x + b + d), rtol=0, atol=1e-5)


# A centred shift for each head, by its number of labels, large enough to move labels: what a faked search returns.
SHIFT = {3: np.array([0.9, -0.3, -0.6]), 7: np.array([-2.0, 1.0, 0.5, 0.5, 0.0, 0.0, 0.0])}


def test_the_file_carries_the_shift_in_its_intercepts(monkeypatch, toy_bases):
    Faked(monkeypatch, *toy_pools())
    train, dev, first = train_model.split()
    searched, fits, fit_head = [], [], train_model.fit_head
    monkeypatch.setattr(rebalance, "fit_shift", lambda Z, target: searched.append(len(Z)) or (SHIFT[Z.shape[1]], 0.0))
    monkeypatch.setattr(train_model, "fit_head",
                        lambda X, y, labels, C: fits.append((len(X), fit_head(X, y, labels, C))) or fits[-1][1])
    model = model_file.read_model(train_model.build(1, "org/toy-4"))
    # Each head's shift is searched over train plus dev's WildChat rows.
    assert searched == [sum(item.source == "wildchat" for item in train + dev)] * 2
    heads = [head for n, head in fits if n == len(train + dev)]
    chosen = train_model.choose_base(train, dev, first, ["org/toy-4"])["candidates"]["org/toy-4"]
    embedder = features.Embedder(BASES["org/toy-4"].tokenizer_json, *features.quantize(BASES["org/toy-4"].vectors))
    raw = features.featurize(train + dev, embedder)
    moved = 0
    for (W, b), (head, labels) in zip(heads, HEADS.items()):
        W, b = train_model.scaling_of(raw, chosen.scaling[head]).fold(W, b)
        d = SHIFT[len(labels)]
        for item in train + dev:
            # The reader's features: the scalars standardized with the header's stats, the rest raw.
            z = W @ model.features(item) + b + d
            label, probabilities = model.predict(item)[head]
            np.testing.assert_allclose(probabilities, softmax(z), rtol=0, atol=1e-5)
            assert label == labels[int(np.argmax(z))]
            moved += label != labels[int(np.argmax(z - d))]
    assert moved > 0                         # the shift moves labels, so a file without it would fail above


def test_a_scalar_constant_in_training_is_divided_by_1(monkeypatch, toy_bases, any_residual):
    # Every target has 2 words, so log_words is log1p(2) on every row, where np.std gives about 1e-16, not 0.
    Faked(monkeypatch, *toy_pools(words=2))
    train, dev, _ = train_model.split()
    embedder = features.Embedder(BASES["org/toy-4"].tokenizer_json, *features.quantize(BASES["org/toy-4"].vectors))
    raw = features.featurize(train + dev, embedder)
    assert (raw[:, -2] == np.log1p(2)).all() and 0 < raw[:, -2:].std(axis=0)[0] < 1e-9
    header = model_file.read_model(train_model.build(1, "org/toy-4")).header
    assert header["scalar_std"][0] == 1.0 and header["scalar_mean"][0] == pytest.approx(np.log1p(2), abs=1e-12)
    assert header["scalar_std"][1] == raw[:, -2:].std(axis=0)[1] > 0.1      # log_position varies, and is divided by its std


def test_a_version_is_written_once_and_again_only_with_the_same_bytes(monkeypatch, toy_bases, any_residual):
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


def test_a_version_recorded_in_its_report_takes_only_the_recorded_bytes(monkeypatch, toy_bases, any_residual):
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

def test_model_train_prints_the_bases_the_pick_the_curve_and_the_file(monkeypatch, toy_bases, capsys, any_residual):
    faked = Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    assert cli.main(["model-train", "--version", "3"]) == 0
    assert set(faked.read) == {"real-train", "synthetic-train"}
    out = capsys.readouterr().out
    train, dev, first = train_model.split()
    choice = train_model.choose_base(train, dev, first)
    picked = choice["candidates"][choice["pick"]]
    p = picked.prepared
    curve = train_model.learning_curve(p.raw_train, p.ytr, p.raw_dev, p.ydev)
    path = store.data_dir() / "models" / f"v3-{choice['pick'].split('/')[1]}.bin"
    assert out.startswith(f"Split: {len(train)} training and {len(dev)} dev items (dev: 20% of real-train's users "
                          "and of synthetic-train's cells).\n")
    for name, candidate in choice["candidates"].items():
        assert (f"  {name} at revision {BASES[name].revision}: intent {candidate.kappa['intent']:.3f} "
                f"(C {candidate.C['intent']:g}, {candidate.scaling['intent']}), topic group "
                f"{candidate.kappa['topic_group']:.3f} (C {candidate.C['topic_group']:g}, "
                f"{candidate.scaling['topic_group']}), mean {candidate.mean_kappa:.3f}; {candidate.bytes:,} bytes\n") in out
    assert f"Picked {choice['pick']}" in out
    assert (f"C and scaling: intent {picked.C['intent']:g} {picked.scaling['intent']}, topic group "
            f"{picked.C['topic_group']:g} {picked.scaling['topic_group']}.\n") in out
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


def test_model_train_prints_the_dev_check_and_the_shift(monkeypatch, toy_bases, capsys):
    faked = Faked(monkeypatch, *toy_pools())
    monkeypatch.setattr(train_model, "CURVE_SIZES", (20, 40))
    # A faked search whose shift moves labels, and dev kappas that differ with it, so that every number has a place of
    # its own. The final fit's search (train plus dev's WildChat rows, more than the training split's) gets another
    # shift, so the shift lines can only come from it: half the dev check's, with two entries a hair from 0, which
    # print +0.00.
    train, dev, first = train_model.split()
    rows = sum(item.source == "wildchat" for item in train + dev)
    final = {3: SHIFT[3] / 2, 7: np.array([-1.0, 0.5, 0.25, 0.25, -0.001, 0.0, 0.001])}
    monkeypatch.setattr(rebalance, "fit_shift", lambda Z, target: (final[Z.shape[1]], 0.004) if len(Z) == rows
                        else (SHIFT[Z.shape[1]], 0.002))
    fake_kappas(monkeypatch, 0.71, 0.70, 0.62, 0.61)
    assert cli.main(["model-train", "--version", "3", "--base", "org/toy-4"]) == 0
    assert set(faked.read) == {"real-train", "synthetic-train"}
    out = capsys.readouterr().out
    picked = train_model.choose_base(train, dev, first, ["org/toy-4"])["candidates"]["org/toy-4"]
    check = train_model.rebalance_check(picked)
    assert np.array_equal(check["heads"]["intent"]["d"], SHIFT[3])

    def largest(errors):
        """The largest share error by size, in points, and its label."""
        label = max(errors, key=lambda label: abs(errors[label]))
        return f"{round(errors[label] * 100, 1) + 0.0:+.1f}", label

    for head, kappas in (("intent", (0.71, 0.70)), ("topic_group", (0.62, 0.61))):
        errors = check["heads"][head]["share_errors"]
        (without, why), (with_, why_with) = map(largest, errors["wildchat"])
        platforms = "; ".join("{} {} ({}), {} ({})".format(platform, *largest(errors[platform][0]),
                                                             *largest(errors[platform][1])) for platform in PLATFORMS)
        assert (f"\nDev check, {head.replace('_', ' ')}: kappa {kappas[0]:.3f} without the shift, {kappas[1]:.3f} with "
                f"it; largest WildChat share error {without} points ({why}) without, {with_} ({why_with}) with; "
                f"synthetic, by platform, without and with: {platforms}.\n") in out
    # The faked shift moves the intent labels of dev's WildChat items, so its two sides differ.
    without, with_ = check["heads"]["intent"]["share_errors"]["wildchat"]
    assert without != with_
    assert ("\nDev mean kappa 0.665 without the shift, 0.655 with it (-0.0100); the run stops when the shift lowers it "
            "by more than 0.02.\n") in out
    assert ("\nShift (train plus dev), intent: asking +0.45, doing -0.15, expressing -0.30; residual 0.40 points.\n"
            "Shift (train plus dev), topic group: writing -1.00, practical_guidance +0.50, technical_help +0.25, "
            "multimedia +0.25, seeking_information +0.00, self_expression +0.00, other_unknown +0.00; residual 0.40 "
            "points.\nWrote ") in out
    # After the curve, the dev check, then the shift, then the file.
    order = ["\nLast doubling", "\nDev check, intent:", "\nDev check, topic group:", "\nDev mean kappa",
             "\nShift (train plus dev), intent:", "\nWrote "]
    assert [out.index(line) for line in order] == sorted(out.index(line) for line in order)


def test_model_train_never_prints_minus_zero():
    # A value that rounds to 0 prints with a plus sign: a -0.00 in train.txt would read as a shift down that is not
    # there.
    assert [cli._signed(x, 2) for x in (-0.001, -0.004, 0.0, -0.006)] == ["+0.00", "+0.00", "+0.00", "-0.01"]
    assert cli._signed(-0.00001, 4) == "+0.0000"
    assert cli._largest({"asking": -0.0004, "doing": 0.0002, "expressing": 0.0002}, " points") == "+0.0 points (asking)"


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
