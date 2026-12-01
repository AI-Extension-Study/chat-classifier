"""Evaluation and the bar. The pools, labels, set-asides and phases are faked as in test_train_model.py, and the model
is a lookup file over its own tokens: a target "i<a> g<b>" gets the intent INTENTS[a] and the topic group
TOPIC_GROUPS[b], so a test sets every prediction and every reference label by hand. Nothing downloads, and no test
writes into the repo's reports/."""

import hashlib
import itertools
import json

import numpy as np
import pytest
from tokenizers.models import WordPiece

from chatcls import cli, evaluate, features, model_file, store, train_model
from chatcls.items import Item, Turn
from chatcls.stats import cohen_kappa
from chatcls.taxonomy import GROUP_OF, INTENTS, PLATFORMS, REPO_ROOT, TOPIC_GROUPS
from helpers import toy_tokenizer

TOPIC_OF = {group: next(topic for topic, g in GROUP_OF.items() if g == group) for group in TOPIC_GROUPS}
TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", *(f"i{a}" for a in range(len(INTENTS))),
          *(f"g{b}" for b in range(len(TOPIC_GROUPS))))
# The words of every item's context turns. The lookup vocab lacks them, so they pool to zero and move no prediction;
# a report that held item text would show them.
SECRET = "zebra quokka narwhal"
PAIRS = [f"{p}-{q}" for p, q in itertools.combinations(PLATFORMS, 2)]
LABELS = [(head, label) for head, labels in model_file.CLASSIFIERS.items() for label in labels]
ZERO = {"estimate": 0.0, "low": 0.0, "high": 0.0}


def lookup_model(path, version=1, intent_order=(0, 1, 2)):
    """A model file that reads a target "i<a> g<b>": its intent is INTENTS[k] for the k with intent_order[k] == a,
    and its topic group TOPIC_GROUPS[b]. Each i and g token has a one-hot vector, and row k of a head weighs its token's
    feature of the pooled target by 1, so the head's label is its token's."""
    vocab = {token: i for i, token in enumerate(TOKENS)}
    vectors = np.zeros((len(TOKENS), len(TOKENS)), np.float32)
    for i in range(4, len(TOKENS)):
        vectors[i, i] = 1.0
    q, scale = features.quantize(vectors)
    heads = {}
    for head, labels, prefix, order in (("intent", INTENTS, "i", intent_order),
                                        ("topic_group", TOPIC_GROUPS, "g", range(len(TOPIC_GROUPS)))):
        W = np.zeros((len(labels), 2 * len(TOKENS) + 2))
        for k, a in enumerate(order):
            W[k, vocab[f"{prefix}{a}"]] = 1.0          # the pooled target is the first part of the features
        heads[head] = (list(labels), W, np.zeros(len(labels)))
    return model_file.write_model(path, version=version, base_name="org/lookup",
                                  tokenizer_json=toy_tokenizer(WordPiece(vocab, unk_token="[UNK]")).to_str(),
                                  q=q, scale=scale, scalar_mean=np.zeros(2), scalar_std=np.ones(2), heads=heads)


def turns(predicted):
    """Two context turns, then a target that the lookup model labels predicted, (intent, topic group)."""
    intent, group = predicted
    return (Turn("user", SECRET), Turn("assistant", SECRET),
            Turn("user", f"i{INTENTS.index(intent)} g{TOPIC_GROUPS.index(group)}"))


def label(item_id, reference, batch="L0001", repeat=False):
    intent, group = reference
    return store.LabelRecord(item_id, batch, 1, "non_work", intent, TOPIC_OF[group], group,
                             "api.deepseek.com deepseek-flash", "2026-12-01T00:00:00+00:00", repeat)


class Case:
    """real-test and synthetic-test built item by item, each item with its reference label (None for no first label)
    and the label the lookup model gives it, both as (intent, topic group)."""

    def __init__(self):
        self.pools = {"real-test": [], "synthetic-test": []}
        self.labels = []
        self.n_cells = 0

    def real(self, reference, predicted=None):
        k = len(self.pools["real-test"])
        item = Item(f"wc-test{k:04d}-0", "wildchat", "chatgpt", turns(predicted or reference),
                    meta={"hashed_ip": f"ip{k:04d}", "conversation_hash": f"test{k:04d}"})
        return self._add("real-test", item, reference)

    def cell(self, versions):
        """A cell written for each platform in versions: platform -> (reference, predicted). Returns its id."""
        self.n_cells += 1
        cell_id = f"te{self.n_cells:05d}"
        for platform, (reference, predicted) in versions.items():
            self._add("synthetic-test", Item(f"syn-{cell_id}-{platform}", "synthetic", platform, turns(predicted)),
                      reference)
        return cell_id

    def _add(self, pool, item, reference):
        self.pools[pool].append(item)
        if reference is not None:
            self.labels.append(label(item.item_id, reference))
        return item.item_id

    def items(self):
        return self.pools["real-test"] + self.pools["synthetic-test"]


class Faked:
    """store.read_pool, store.read_labels, workflow.set_aside and workflow.load_phases, answered from a Case, with every
    pool read recorded. The phases are train/config/phases.json's, with real-test's target as given."""

    def __init__(self, monkeypatch, case, aside=None, real_target=2500):
        self.case, self.read = case, []
        phases = [
            {"name": "gen-train", "kind": "gen", "cells": "cells-train", "pool": "synthetic-train",
             "template": "generate-batch-prompt.txt"},
            {"name": "label-train", "kind": "label", "pools": {"real-train": 1500, "synthetic-train": "all"}},
            {"name": "gen-test", "kind": "gen", "cells": "cells-test", "pool": "synthetic-test",
             "template": "generate-batch-prompt.test.txt"},
            {"name": "label-test", "kind": "label", "pools": {"real-test": real_target, "synthetic-test": "all"}}]
        monkeypatch.setattr(evaluate.store, "read_pool", self.read_pool)
        monkeypatch.setattr(evaluate.store, "read_labels", lambda: list(case.labels))
        monkeypatch.setattr(evaluate.workflow, "set_aside", lambda: aside or {})
        monkeypatch.setattr(evaluate.workflow, "load_phases", lambda: phases)

    def read_pool(self, name, missing_ok=False):
        self.read.append(name)
        return list(self.case.pools[name])


@pytest.fixture
def quick(monkeypatch):
    """A cheap unbiased-model simulation, for the tests that are not about it."""
    monkeypatch.setattr(evaluate, "SIM_RUNS", 10)
    monkeypatch.setattr(evaluate, "SIM_BOOT", 50)


def run(monkeypatch, tmp_path, case, aside=None, n_boot=200, seed=0, real_target=2500, **model):
    Faked(monkeypatch, case, aside, real_target)
    return evaluate.evaluate(lookup_model(tmp_path / "model.bin", **model), n_boot=n_boot, seed=seed)


def head_of(result, pool, head, platform=None):
    found = result["pools"][pool]
    return (found["overall"] if platform is None else found["platforms"][platform])["heads"][head]


def rule(result, name):
    (found,) = [r for r in result["rules"] if r["rule"] == name]
    return found


def perfect(case, n_real=30, n_cells=12):
    """n_real real items and n_cells cells on every platform, each predicted as labelled; the labels vary by item and
    by platform."""
    for k in range(n_real):
        case.real((INTENTS[k % 3], TOPIC_GROUPS[k % 7]))
    for c in range(n_cells):
        case.cell({p: ((INTENTS[(c + j) % 3], TOPIC_GROUPS[(c + 2 * j) % 7]),) * 2 for j, p in enumerate(PLATFORMS)})


# The metrics

# (reference, predicted), each (intent, topic group).
SIX = [(("asking", "writing"), ("asking", "writing")),
       (("asking", "writing"), ("doing", "technical_help")),
       (("doing", "technical_help"), ("doing", "technical_help")),
       (("doing", "multimedia"), ("doing", "multimedia")),
       (("expressing", "seeking_information"), ("asking", "writing")),
       (("asking", "self_expression"), ("asking", "self_expression"))]
# The second labels of the first four items, for test-retest kappa.
REPEATS = [("asking", "writing"), ("doing", "writing"), ("doing", "technical_help"), ("doing", "multimedia")]


def six_items():
    case = Case()
    ids = [case.real(reference, predicted) for reference, predicted in SIX]
    case.labels += [label(item_id, second, batch="L0005", repeat=True) for item_id, second in zip(ids, REPEATS)]
    # A later first label from another batch does not replace the first, nor a later repeat the first repeat, and a
    # repeat of an item outside the pools counts nowhere.
    case.labels += [label(ids[4], ("doing", "writing"), batch="L0009"),
                    label(ids[1], ("asking", "writing"), batch="L0012", repeat=True),
                    label("wc-gone-0", ("asking", "writing"), batch="L0009", repeat=True)]
    case.cell({p: (("asking", "writing"),) * 2 for p in PLATFORMS})
    case.cell({p: (("doing", "technical_help"),) * 2 for p in PLATFORMS})
    return case


def test_the_metrics_of_a_small_fixed_set(monkeypatch, tmp_path, quick):
    result = run(monkeypatch, tmp_path, six_items())
    real = result["pools"]["real-test"]
    assert real["overall"]["n"] == 6 and "platforms" not in real and "gaps" not in real
    intent = head_of(result, "real-test", "intent")
    # Reference asking, asking, doing, doing, expressing, asking; predicted asking, doing, doing, doing, asking, asking.
    assert intent["accuracy"] == pytest.approx(4 / 6)
    assert intent["kappa"] == pytest.approx(3 / 7)            # (4 * 6 - 15) / (36 - 15)
    assert intent["retest"] == {"pairs": 4, "kappa": pytest.approx(0.5)}
    expected = {"asking": (2 / 3, 2 / 3, 3 / 6, 3 / 6), "doing": (2 / 3, 1.0, 2 / 6, 3 / 6),
                "expressing": (None, 0.0, 1 / 6, 0.0)}       # never predicted: no precision
    for name, (precision, recall, reference, model) in expected.items():
        found = intent["labels"][name]
        assert (found["precision"], found["recall"]) == (pytest.approx(precision), pytest.approx(recall))
        assert (found["reference_share"], found["model_share"]) == (pytest.approx(reference), pytest.approx(model))
        assert found["share_error"]["estimate"] == pytest.approx(model - reference)
        assert found["share_error"]["low"] <= found["share_error"]["high"]
    assert result["confusion"]["real-test"]["overall"]["intent"] == [[2, 1, 0], [0, 2, 0], [1, 0, 0]]

    group = head_of(result, "real-test", "topic_group")
    assert group["accuracy"] == pytest.approx(4 / 6)
    assert group["kappa"] == pytest.approx(4 / 7)             # (4 * 6 - 8) / (36 - 8)
    assert group["retest"] == {"pairs": 4, "kappa": 1.0}
    none = (None, None, 0.0, 0.0)
    expected = {"writing": (1 / 2, 1 / 2, 2 / 6, 2 / 6), "practical_guidance": none,
                "technical_help": (1 / 2, 1.0, 1 / 6, 2 / 6), "multimedia": (1.0, 1.0, 1 / 6, 1 / 6),
                "seeking_information": (None, 0.0, 1 / 6, 0.0), "self_expression": (1.0, 1.0, 1 / 6, 1 / 6),
                "other_unknown": none}
    for name, values in expected.items():
        found = group["labels"][name]
        assert [found[key] for key in ("precision", "recall", "reference_share", "model_share")] == \
            [None if value is None else pytest.approx(value) for value in values]
    assert result["confusion"]["real-test"]["overall"]["topic_group"] == [
        [1, 0, 1, 0, 0, 0, 0], [0] * 7, [0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0], [0] * 7]
    # Joint shares: two of six items are asking and writing on each side; doing and technical help is one of six in the
    # reference and two under the model.
    joint = real["overall"]["joint"]
    assert (joint["asking"]["writing"]["reference_share"], joint["asking"]["writing"]["model_share"]) == \
        (pytest.approx(2 / 6), pytest.approx(2 / 6))
    assert joint["doing"]["technical_help"]["share_error"]["estimate"] == pytest.approx(1 / 6)
    assert joint["expressing"]["seeking_information"]["share_error"]["estimate"] == pytest.approx(-1 / 6)


def test_an_undefined_kappa_is_none(monkeypatch, tmp_path, quick):
    # Every real item is asking and writing on both sides, so the expected agreement is 1 and kappa is 0 / 0.
    case = Case()
    for _ in range(5):
        case.real(("asking", "writing"))
    perfect(case, n_real=0)
    result = run(monkeypatch, tmp_path, case)
    assert head_of(result, "real-test", "intent")["kappa"] is None
    assert head_of(result, "real-test", "intent")["retest"] == {"pairs": 0, "kappa": None}
    assert head_of(result, "real-test", "intent")["accuracy"] == 1.0
    # A kappa that cannot be computed does not reach the bar.
    kappas = [r for r in result["rules"] if r["rule"] == "kappa" and r["pool"] == "real-test"]
    assert [(r["kappa"], r["holds"]) for r in kappas] == [(None, False), (None, False)]
    assert result["passes"] is False


# Share errors, platform gaps and the bar

def test_a_perfect_model_has_zero_share_errors_and_passes(monkeypatch, tmp_path, quick):
    assert evaluate.BAR == {"real_share_error": 0.03, "platform_gap": 0.05, "kappa": {"intent": 0.60, "topic_group": 0.47},
                            "max_bytes": 10_000_000}
    assert evaluate.BAR["max_bytes"] == train_model.MAX_BYTES
    case = Case()
    perfect(case)
    result = run(monkeypatch, tmp_path, case)
    for pool in result["pools"].values():
        for scope in [pool["overall"], *pool.get("platforms", {}).values()]:
            for head, name in LABELS:
                assert scope["heads"][head]["labels"][name]["share_error"] == ZERO
            assert all(scope["joint"][intent][group]["share_error"] == ZERO
                       for intent in INTENTS for group in TOPIC_GROUPS)
    assert all(result["pools"]["synthetic-test"]["gaps"][head][name][pair] == ZERO for head, name in LABELS for pair in PAIRS)
    for pool in evaluate.TEST_POOLS:
        for head in model_file.CLASSIFIERS:
            assert head_of(result, pool, head)["kappa"] == 1.0 and head_of(result, pool, head)["accuracy"] == 1.0
    assert [(r["rule"], r["holds"]) for r in result["rules"]] == [
        ("real_share_error", True), ("platform_gap", True), ("kappa", True), ("kappa", True), ("kappa", True),
        ("kappa", True), ("max_bytes", True)]
    assert rule(result, "real_share_error")["intervals"] == 10 and rule(result, "platform_gap")["intervals"] == 60
    assert result["passes"] is True
    # An unbiased model at a disagreement rate of 0 is the reference labels, so every run passes.
    assert result["unbiased"]["pass_share"] == {"real_share_error": 1.0, "platform_gap": 1.0, "both": 1.0}


def test_a_bias_equal_on_every_platform_leaves_every_platform_gap_at_zero(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case, n_cells=0)
    for c in range(40):
        reference = (INTENTS[c % 3], TOPIC_GROUPS[c % 7])
        # On every platform alike, the model calls half the asking cells doing, and half the practical guidance
        # cells writing.
        predicted = ("doing" if reference[0] == "asking" and c % 2 == 0 else reference[0],
                     "writing" if reference[1] == "practical_guidance" and c % 2 == 1 else reference[1])
        case.cell({p: (reference, predicted) for p in PLATFORMS})
    result = run(monkeypatch, tmp_path, case)
    synthetic = result["pools"]["synthetic-test"]
    for head, name in LABELS:
        for pair in PAIRS:
            assert all(abs(value) < 1e-12 for value in synthetic["gaps"][head][name][pair].values())
    # The bias is there, the same on every platform: 7 of 40 cells move from asking to doing, and 3 of 40 from
    # practical guidance to writing, with intervals of non-zero width.
    for head, name, error in (("intent", "asking", -7 / 40), ("intent", "doing", 7 / 40),
                              ("topic_group", "practical_guidance", -3 / 40), ("topic_group", "writing", 3 / 40)):
        found = [head_of(result, "synthetic-test", head, p)["labels"][name]["share_error"] for p in PLATFORMS]
        assert found[0]["estimate"] == pytest.approx(error) and found[0]["low"] < found[0]["high"]
        assert all(other == pytest.approx(found[0], abs=1e-12) for other in found[1:])
    assert rule(result, "platform_gap")["holds"] is True


def test_the_bar_fails_a_gap_wider_than_five_points(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case, n_cells=0)
    for c in range(40):
        reference = (INTENTS[c % 3], TOPIC_GROUPS[c % 7])
        versions = {p: (reference, reference) for p in PLATFORMS}
        if reference[0] == "asking":                  # 14 of 40 cells: AI Mode alone calls them doing
            versions["ai_mode"] = (reference, ("doing", reference[1]))
        case.cell(versions)
    result = run(monkeypatch, tmp_path, case)
    gap = result["pools"]["synthetic-test"]["gaps"]["intent"]["asking"]["chatgpt-ai_mode"]
    assert gap["estimate"] == pytest.approx(14 / 40) and gap["low"] > 0.05
    found = rule(result, "platform_gap")
    assert found["holds"] is False
    assert {(o["head"], o["label"], o["pair"]) for o in found["outside"]} == {
        ("intent", name, f"{p}-ai_mode") for name in ("asking", "doing") for p in ("chatgpt", "gemini", "claude")}
    assert abs(found["worst"]["end"]) > 0.3 and found["worst"]["label"] in ("asking", "doing")
    # That rule alone fails, and with it the bar.
    assert [r["rule"] for r in result["rules"] if not r["holds"]] == ["platform_gap"]
    assert result["passes"] is False


def test_the_bar_fails_a_real_share_error_beyond_three_points(monkeypatch, tmp_path, quick):
    case = Case()
    for k in range(100):
        reference = (INTENTS[k % 3], TOPIC_GROUPS[k % 7])
        # 10 of the 34 asking items are called doing: asking's share error is -10 points, doing's +10.
        flipped = reference[0] == "asking" and k < 30
        case.real(reference, ("doing", reference[1]) if flipped else reference)
    perfect(case, n_real=0)
    result = run(monkeypatch, tmp_path, case)
    error = head_of(result, "real-test", "intent")["labels"]["doing"]["share_error"]
    assert error["estimate"] == pytest.approx(0.10) and error["low"] > 0.03
    found = rule(result, "real_share_error")
    assert found["holds"] is False
    assert {(o["head"], o["label"]) for o in found["outside"]} == {("intent", "asking"), ("intent", "doing")}
    assert [r["rule"] for r in result["rules"] if not r["holds"]] == ["real_share_error"]


def test_intervals_are_the_5th_and_95th_percentiles_and_a_rule_needs_both_ends_inside():
    low, high = evaluate._intervals(np.arange(101.0)[:, None] / 100)
    assert (low[0], high[0]) == (pytest.approx(0.05), pytest.approx(0.95))
    # A statistic undefined in some resamples (a platform drawn without items) takes its percentiles over the others;
    # one undefined in all has no interval.
    values = np.column_stack([np.r_[np.arange(101.0), [np.nan] * 50], np.full(151, np.nan)])
    low, high = evaluate._intervals(values)
    assert (low[0], high[0]) == (pytest.approx(5.0), pytest.approx(95.0)) and np.isnan(low[1]) and np.isnan(high[1])
    assert evaluate._within(-0.05, 0.05, 0.05) and evaluate._within(0.0, 0.05 * (1 + 1e-12), 0.05)
    assert not evaluate._within(-0.0501, 0.0, 0.05) and not evaluate._within(0.0, 0.0501, 0.05)
    assert not evaluate._within(np.nan, 0.0, 0.05) and not evaluate._within(None, None, 0.05)


def test_the_kappa_rule_holds_on_each_test_pool_by_itself(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case, n_real=300, n_cells=0)
    for c in range(12):
        reference = (INTENTS[c % 3], TOPIC_GROUPS[c % 7])
        # 8 of 12 cells get the next topic group, on every platform alike: low kappa, no platform gap.
        predicted = (reference[0], TOPIC_GROUPS[(c + 1) % 7] if c < 8 else reference[1])
        case.cell({p: (reference, predicted) for p in PLATFORMS})
    result = run(monkeypatch, tmp_path, case)
    assert [(r["head"], r["pool"], r["holds"]) for r in result["rules"] if r["rule"] == "kappa"] == [
        ("intent", "real-test", True), ("intent", "synthetic-test", True),
        ("topic_group", "real-test", True), ("topic_group", "synthetic-test", False)]
    assert head_of(result, "synthetic-test", "topic_group")["kappa"] < 0.47
    # Over both pools together kappa would clear the bar; the rule takes each pool by itself.
    first = store.first_labels(case.labels)
    reference = [first[item.item_id].topic_group for item in case.items()]
    predicted = [TOPIC_GROUPS[int(item.turns[-1].text.split()[1][1:])] for item in case.items()]
    assert cohen_kappa(reference, predicted) > 0.47
    # Per platform it is reported, not gated.
    assert all(head_of(result, "synthetic-test", "topic_group", p)["kappa"] < 0.47 for p in PLATFORMS)
    assert [r["rule"] for r in result["rules"] if not r["holds"]] == ["kappa"] and result["passes"] is False


# What is evaluated

def test_set_aside_and_unlabelled_items_are_left_out_and_counted(monkeypatch, tmp_path, quick):
    case = Case()
    real = [case.real((INTENTS[k % 3], TOPIC_GROUPS[k % 7])) for k in range(8)]
    real += [case.real(None, ("asking", "writing")) for _ in range(4)]          # no first label
    cells = [case.cell({p: ((INTENTS[c % 3], TOPIC_GROUPS[c % 7]),) * 2 for p in PLATFORMS}) for c in range(5)]
    cells.append(case.cell({p: (None if p == "claude" else ("doing", "writing"), ("doing", "writing"))
                            for p in PLATFORMS}))
    aside = {"real-test": {real[0]: "failed in L0003, L0007", real[8]: "skipped in L0002"},   # labelled, unlabelled
             "synthetic-test": {f"syn-{cells[2]}-gemini": "skipped in L0011"},
             # cells-test is the cells pool behind synthetic-test; te00099 was never written.
             "cells-test": {cells[1]: "failed in G0004, G0009", "te00099": "skipped in G0012"},
             # Set-asides of other pools leave the test pools alone.
             "cells-train": {cells[3]: "skipped in G0001"}, "real-train": {real[1]: "skipped in L0001"}}
    # Second labels of a set-aside item and of an evaluated one: only the second makes a test-retest pair.
    case.labels += [label(real[0], ("asking", "writing"), batch="L0020", repeat=True),
                    label(real[2], ("expressing", "technical_help"), batch="L0020", repeat=True)]
    faked = Faked(monkeypatch, case, aside, real_target=8)
    result = evaluate.evaluate(lookup_model(tmp_path / "model.bin"), n_boot=50)
    assert sorted(set(faked.read)) == ["real-test", "synthetic-test"]
    assert result["pools"]["real-test"]["counts"] == {
        "items": 12, "evaluated": 7, "set_aside": 2, "cells_pool": None, "cells_set_aside": 0, "set_aside_by_cell": 0,
        "unlabelled": 3, "first_labels": 8, "label_phase": "label-test", "label_target": 8}
    assert result["pools"]["synthetic-test"]["counts"] == {
        "items": 24, "evaluated": 18, "set_aside": 1, "cells_pool": "cells-test", "cells_set_aside": 2,
        "set_aside_by_cell": 4, "unlabelled": 1, "first_labels": 23, "label_phase": "label-test", "label_target": "all"}
    assert result["pools"]["real-test"]["overall"]["n"] == 7
    assert head_of(result, "real-test", "intent")["retest"]["pairs"] == 1
    synthetic = result["pools"]["synthetic-test"]
    assert synthetic["overall"]["n"] == 18
    assert {p: synthetic["platforms"][p]["n"] for p in PLATFORMS} == {"chatgpt": 5, "gemini": 4, "claude": 4,
                                                                      "ai_mode": 5}
    report = evaluate.write_report(result, tmp_path / "out").read_text(encoding="utf-8")
    assert "| real-test | 12 | 7 | 2 | 3 |" in report and "| synthetic-test | 24 | 18 | 5 | 1 |" in report
    assert "label-test stops at 8 first labels" in report and "never sent, by design" in report
    assert "2 cells set aside in cells-test" in report


def test_a_test_pool_with_nothing_to_evaluate_fails_the_bar(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case, n_cells=0)
    for _ in range(3):
        case.cell({p: (None, ("asking", "writing")) for p in PLATFORMS})       # no synthetic item has a first label
    result = run(monkeypatch, tmp_path, case)
    synthetic = result["pools"]["synthetic-test"]
    assert synthetic["overall"]["n"] == 0 and head_of(result, "synthetic-test", "intent")["accuracy"] is None
    assert synthetic["gaps"]["intent"]["asking"]["chatgpt-gemini"] == {"estimate": None, "low": None, "high": None}
    # Intervals and kappas that cannot be computed do not hold.
    assert [(r["rule"], r.get("head")) for r in result["rules"] if not r["holds"]] == [
        ("platform_gap", None), ("kappa", "intent"), ("kappa", "topic_group")]
    assert rule(result, "platform_gap")["worst"] is None and len(rule(result, "platform_gap")["outside"]) == 60
    assert result["unbiased"]["pass_share"]["platform_gap"] == 0.0 and result["passes"] is False
    assert "| synthetic-test | 12 | 0 | 0 | 12 |" in evaluate.write_report(result, tmp_path / "out").read_text()


def test_a_test_pool_short_of_its_label_target_says_so(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case)
    case.real(None, ("asking", "writing"))
    result = run(monkeypatch, tmp_path, case)                          # real-test's target is 2,500
    report = evaluate.write_report(result, tmp_path / "out").read_text(encoding="utf-8")
    assert "2,470 first labels short of label-test's target of 2,500" in report and "by design" not in report


# The file

def test_evaluate_reads_the_file_and_refuses_a_changed_one(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case)
    faked = Faked(monkeypatch, case)
    path = lookup_model(tmp_path / "v3-lookup.bin", version=3)
    result = evaluate.evaluate(path, n_boot=50)
    data = path.read_bytes()
    assert result["model"] == {"file": "v3-lookup.bin", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                               "classifier_version": 3, "base": "org/lookup"}
    assert rule(result, "max_bytes") == {"rule": "max_bytes", "bar": 10_000_000, "bytes": len(data), "holds": True}
    assert head_of(result, "real-test", "intent")["accuracy"] == 1.0
    # Another file turns the intent rows: the predictions are the file's.
    turned = evaluate.evaluate(lookup_model(tmp_path / "v4-lookup.bin", version=4, intent_order=(1, 2, 0)), n_boot=50)
    for pool in evaluate.TEST_POOLS:
        assert head_of(turned, pool, "intent")["accuracy"] == 0.0 and head_of(turned, pool, "topic_group")["accuracy"] == 1.0
    # One byte of the payload changed: refused before a pool is read.
    faked.read.clear()
    path.write_bytes(data[:-40] + bytes([data[-40] ^ 1]) + data[-39:])
    with pytest.raises(ValueError, match="sha256"):
        evaluate.evaluate(path)
    assert faked.read == []
    # A version that is not a whole number from 1 could not name its report folder.
    with pytest.raises(ValueError, match="classifier_version"):
        evaluate.evaluate(lookup_model(tmp_path / "v0.bin", version=0))
    with pytest.raises(ValueError, match="n_boot"):
        evaluate.evaluate(lookup_model(tmp_path / "v5.bin", version=5), n_boot=0)


def test_a_file_over_the_size_budget_fails_the_bar(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case)
    Faked(monkeypatch, case)
    path = lookup_model(tmp_path / "model.bin")
    monkeypatch.setitem(evaluate.BAR, "max_bytes", path.stat().st_size - 1)
    result = evaluate.evaluate(path, n_boot=50)
    assert rule(result, "max_bytes")["holds"] is False and result["passes"] is False
    monkeypatch.setitem(evaluate.BAR, "max_bytes", path.stat().st_size)
    assert evaluate.evaluate(path, n_boot=50)["passes"] is True


# The unbiased model

def test_the_unbiased_model_keeps_the_reference_shares_and_disagrees_at_the_measured_rate():
    shares = np.array([0.5, 0.3, 0.2])
    reference = np.random.default_rng(1).choice(3, size=200_000, p=shares)
    observed = np.bincount(reference, minlength=3) / len(reference)
    # Replacing with r = d / (1 - sum p^2) by a draw from p, own label included, disagrees at d. A d above 1 - sum p^2
    # (0.62 here) caps r at 1: every label is a fresh draw.
    for d, disagreement in ((0.15, 0.15), (0.9, 0.62)):
        simulated = evaluate._unbiased(reference, d, shares, np.random.default_rng(2))
        assert np.mean(simulated != reference) == pytest.approx(disagreement, abs=0.005)
        assert np.bincount(simulated, minlength=3) / len(reference) == pytest.approx(observed, abs=0.005)
    assert (evaluate._unbiased(reference, 0.0, shares, np.random.default_rng(3)) == reference).all()
    # One label only: no division by zero, and nothing to disagree with.
    one = np.zeros(10, dtype=int)
    assert (evaluate._unbiased(one, 0.0, np.array([1.0, 0.0, 0.0]), np.random.default_rng(4)) == one).all()


def test_the_unbiased_pass_probability_is_reproducible_and_between_0_and_1(monkeypatch, tmp_path):
    assert (evaluate.SIM_RUNS, evaluate.SIM_BOOT, evaluate.PASS_TARGET) == (200, 500, 0.8)
    case = Case()
    rng = np.random.default_rng(20261201)

    def noisy(reference, rate):
        """reference, with each label replaced by a random one at the rate given."""
        intent, group = reference
        return (INTENTS[rng.integers(3)] if rng.random() < rate else intent,
                TOPIC_GROUPS[rng.integers(7)] if rng.random() < rate else group)

    for k in range(600):
        reference = (INTENTS[k % 3], TOPIC_GROUPS[k % 7])
        case.real(reference, noisy(reference, 0.08))
    for c in range(150):
        reference = (INTENTS[c % 3], TOPIC_GROUPS[c % 7])
        case.cell({p: (reference, noisy(reference, 0.02)) for p in PLATFORMS})
    Faked(monkeypatch, case)
    calls, draw = [], evaluate._unbiased

    def recording(reference, d, shares, rng):
        calls.append((len(reference), d, shares))
        return draw(reference, d, shares, rng)

    monkeypatch.setattr(evaluate, "_unbiased", recording)
    path = lookup_model(tmp_path / "model.bin")
    result = evaluate.evaluate(path, n_boot=100)
    unbiased = result["unbiased"]
    assert (unbiased["runs"], unbiased["resamples"], unbiased["target"]) == (200, 500, 0.8)
    # Each run draws within each pool, platform and head, from that group's measured disagreement rate and reference
    # shares: real-test's ChatGPT items, then each platform of synthetic-test, each head in turn.
    groups = [("real-test", None, 600)] + [("synthetic-test", p, 150) for p in PLATFORMS]
    expected = [(n, 1 - found["accuracy"], [found["labels"][label]["reference_share"] for label in labels])
                for pool, platform, n in groups for head, labels in model_file.CLASSIFIERS.items()
                for found in [head_of(result, pool, head, platform)]]
    assert len(calls) == 200 * len(expected)
    for (n, d, shares), (n_expected, d_expected, shares_expected) in zip(calls[:len(expected)], expected):
        assert (n, d, list(shares)) == (n_expected, pytest.approx(d_expected), pytest.approx(shares_expected))
    shares = unbiased["pass_share"]
    # The case is sized so that an unbiased model passes each rule in some runs and fails it in others (seeds 0 to 2
    # gave 0.76 to 0.86 for the real rule, 0.47 for the gaps, 0.36 to 0.41 for both).
    assert all(0 < share < 1 for share in shares.values())
    assert shares["both"] <= min(shares["real_share_error"], shares["platform_gap"])
    assert unbiased["meets_target"] == (shares["both"] >= 0.8)
    # It simulates the measured disagreement rate of each head, pool and platform.
    assert unbiased["disagreement"]["real-test"] == {
        "chatgpt": {head: pytest.approx(1 - head_of(result, "real-test", head)["accuracy"])
                    for head in model_file.CLASSIFIERS}}
    assert unbiased["disagreement"]["synthetic-test"] == {
        p: {head: pytest.approx(1 - head_of(result, "synthetic-test", head, p)["accuracy"])
            for head in model_file.CLASSIFIERS} for p in PLATFORMS}
    # Seeded: the same seed gives the same result, another seed other draws.
    assert evaluate.evaluate(path, n_boot=100) == result
    other = evaluate.evaluate(path, n_boot=100, seed=1)
    assert other["unbiased"]["pass_share"] != shares
    assert other["pools"]["real-test"]["overall"] != result["pools"]["real-test"]["overall"]


# The report and the command

def test_the_report_holds_aggregates_only_and_its_json_no_nan(monkeypatch, tmp_path, quick):
    case = six_items()
    result = run(monkeypatch, tmp_path, case, aside={"real-test": {"wc-test0005-0": "skipped in L0002"}})
    path = evaluate.write_report(result, tmp_path / "out")
    assert path == tmp_path / "out" / "report.md"
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["confusion.json", "metrics.json", "report.md"]

    def strict(name):
        """The file's JSON, refusing NaN and Infinity, which json reads by default."""
        def refuse(constant):
            raise ValueError(f"{constant} in {name}")
        return json.loads((tmp_path / "out" / name).read_text(encoding="utf-8"), parse_constant=refuse)

    metrics = strict("metrics.json")
    assert metrics == json.loads(json.dumps({key: value for key, value in result.items() if key != "confusion"}))
    assert metrics["pools"]["real-test"]["overall"]["heads"]["intent"]["labels"]["expressing"]["precision"] is None
    assert strict("confusion.json") == {"classifier_version": 1, "rows": "reference", "columns": "model",
                                        "labels": {"intent": list(INTENTS), "topic_group": list(TOPIC_GROUPS)},
                                        "pools": result["confusion"]}
    # Aggregates only: no item id and no chat text in any file; plain text, no em or en dashes.
    for name in ("report.md", "metrics.json", "confusion.json"):
        text = (tmp_path / "out" / name).read_text(encoding="utf-8")
        assert not [item.item_id for item in case.items() if item.item_id in text]
        assert not [word for word in SECRET.split() if word in text] and "wc-gone" not in text
        assert "\u2014" not in text and "\u2013" not in text
    report = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert report.startswith("# Classifier v1 on the test pools\n\nv1 fails the bar")
    # A result holding NaN is refused, and nothing is written.
    result["pools"]["real-test"]["overall"]["heads"]["intent"]["accuracy"] = float("nan")
    with pytest.raises(ValueError):
        evaluate.write_report(result, tmp_path / "nan")
    assert not (tmp_path / "nan").exists()


def test_model_eval_prints_the_verdict_and_writes_the_report_under_its_version(monkeypatch, tmp_path, capsys, quick):
    case = Case()
    perfect(case)
    Faked(monkeypatch, case)
    monkeypatch.setattr(evaluate, "REPORTS", tmp_path / "reports")
    assert evaluate.REPORTS != REPO_ROOT / "reports"
    path = lookup_model(tmp_path / "v7-lookup.bin", version=7)
    assert cli.main(["model-eval", str(path), "--boot", "100"]) == 0
    out = capsys.readouterr().out
    folder = tmp_path / "reports" / "v7"
    assert sorted(p.name for p in folder.iterdir()) == ["confusion.json", "metrics.json", "report.md"]
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["n_boot"], metrics["seed"], metrics["model"]["classifier_version"]) == (100, 0, 7)
    assert out.startswith("v7 passes the bar.\n")
    for row in evaluate.bar_rows(metrics):
        assert row[0] in out
    assert "passes both interval rules in 100.0% of 10 simulated runs" in out
    assert out.endswith(f"Wrote {folder / 'report.md'}, metrics.json and confusion.json.\n")
    # The same file again writes the same report: evaluation is seeded.
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert cli.main(["model-eval", str(path), "--boot", "100"]) == 0
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    capsys.readouterr()
    # A changed file, a missing one and --boot 0 are each one line on stderr, with exit code 1.
    data = path.read_bytes()
    path.write_bytes(data[:-40] + bytes([data[-40] ^ 1]) + data[-39:])
    for argv, match in ((["model-eval", str(path)], "sha256"),
                        (["model-eval", str(tmp_path / "none.bin")], "none.bin"),
                        (["model-eval", str(lookup_model(tmp_path / "v8.bin", version=8)), "--boot", "0"], "n_boot")):
        assert cli.main(argv) == 1
        err = capsys.readouterr().err
        assert err.count("\n") == 1 and match in err
    assert sorted(p.name for p in (tmp_path / "reports").iterdir()) == ["v7"]
