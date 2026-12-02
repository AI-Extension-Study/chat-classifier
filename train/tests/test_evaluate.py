"""Evaluation and the bar. The pools, labels, set-asides and phases are faked as in test_train_model.py, and the model
is a lookup file over its own tokens: a target "i<a> g<b>" gets the intent INTENTS[a] and the topic group
TOPIC_GROUPS[b], so a test sets every prediction and every reference label by hand. Nothing downloads, and no test
writes into the repo's reports/."""

import hashlib
import itertools
import json
from pathlib import Path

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

    def real(self, reference, predicted=None, user=None):
        """A WildChat item of a user of its own, or of user (a hashed_ip) when given."""
        k = len(self.pools["real-test"])
        item = Item(f"wc-test{k:04d}-0", "wildchat", "chatgpt", turns(predicted or reference),
                    meta={"hashed_ip": user or f"ip{k:04d}", "conversation_hash": f"test{k:04d}"})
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
    # An unbiased model at a disagreement rate of 0 is the reference labels, so every run passes under both couplings,
    # and every gap interval, the model's and the simulated ones, is 0 wide.
    assert evaluate.COUPLINGS == ("independent", "shared")
    for coupling in evaluate.COUPLINGS:
        found = result["unbiased"]["couplings"][coupling]
        assert found == {"pass_share": {"real_share_error": 1.0, "platform_gap": 1.0, "both": 1.0}, "meets_target": True,
                         "mean_gap_width": 0.0}
    assert result["pools"]["synthetic-test"]["mean_gap_width"] == 0.0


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
    # units: what a resample draws among the evaluated items, real-test's users (one item each here) and
    # synthetic-test's cells.
    assert result["pools"]["real-test"]["counts"] == {
        "items": 12, "evaluated": 7, "units": 7, "set_aside": 2, "cells_pool": None, "cells_set_aside": 0,
        "set_aside_by_cell": 0, "unlabelled": 3, "first_labels": 8, "label_phase": "label-test", "label_target": 8}
    assert result["pools"]["synthetic-test"]["counts"] == {
        "items": 24, "evaluated": 18, "units": 5, "set_aside": 1, "cells_pool": "cells-test", "cells_set_aside": 2,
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
    for coupling in evaluate.COUPLINGS:
        found = result["unbiased"]["couplings"][coupling]
        assert found["pass_share"]["platform_gap"] == 0.0 and found["mean_gap_width"] is None
    assert synthetic["mean_gap_width"] is None and result["passes"] is False
    assert "| synthetic-test | 12 | 0 | 0 | 12 |" in evaluate.write_report(result, tmp_path / "out").read_text()


def test_two_items_of_one_user_always_enter_a_resample_together(monkeypatch, tmp_path, quick):
    case = Case()
    for u in range(40):
        # Each of 40 users has two items whose errors cancel: an asking item called doing, a doing item called asking.
        case.real(("asking", "writing"), ("doing", "writing"), user=f"user{u:02d}")
        case.real(("doing", "writing"), ("asking", "writing"), user=f"user{u:02d}")
    for k in range(20):
        case.real((INTENTS[k % 3], TOPIC_GROUPS[k % 7]))                     # 20 users with one item, predicted right
    perfect(case, n_real=0)
    result = run(monkeypatch, tmp_path, case)
    real = result["pools"]["real-test"]
    assert (real["counts"]["evaluated"], real["counts"]["units"]) == (100, 60)
    intent = head_of(result, "real-test", "intent")
    assert intent["accuracy"] == pytest.approx(0.2)                          # 80 of the 100 items are wrong
    # A resample takes a user with both items, so the errors cancel in every resample. Drawn item by item, the two
    # items of a user would come apart and the interval would not be a point.
    assert intent["labels"]["asking"]["share_error"] == ZERO and intent["labels"]["doing"]["share_error"] == ZERO


@pytest.mark.parametrize("meta", [None, {"conversation_hash": "x"}, {"hashed_ip": ""}],
                         ids=["no meta", "no hashed_ip", "empty hashed_ip"])
def test_a_wildchat_item_without_a_hashed_ip_is_refused(monkeypatch, tmp_path, quick, meta):
    case = Case()
    perfect(case)
    case.pools["real-test"].append(Item("wc-nouser-0", "wildchat", "chatgpt", turns(("asking", "writing")), meta=meta))
    case.labels.append(label("wc-nouser-0", ("asking", "writing")))
    with pytest.raises(ValueError, match="wc-nouser-0"):
        run(monkeypatch, tmp_path, case)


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


def test_the_sha256_and_size_reported_are_of_the_bytes_read_model_verified(monkeypatch, tmp_path, quick):
    case = Case()
    perfect(case)
    Faked(monkeypatch, case)
    path = lookup_model(tmp_path / "v3-lookup.bin", version=3)
    data = path.read_bytes()
    replacement = lookup_model(tmp_path / "v4-lookup.bin", version=4).read_bytes()
    reads, read_bytes = [], Path.read_bytes

    def reading(self):
        """Path.read_bytes, which puts another model file in place of this one right after reading it."""
        found = read_bytes(self)
        if self == path:
            reads.append(found)
            path.write_bytes(replacement)
        return found

    monkeypatch.setattr(Path, "read_bytes", reading)
    result = evaluate.evaluate(path, n_boot=50)
    assert len(reads) == 1
    assert result["model"] == {"file": "v3-lookup.bin", "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                               "classifier_version": 3, "base": "org/lookup"}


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

def synthetic_pool(reference, predicted):
    """A synthetic-test _Pool of n cells written for every platform, from reference and predicted labels by head, each
    an int array [n, 4] of (cell, platform in PLATFORMS order). The items run cell by cell, as the generator writes them."""
    n = len(reference["intent"])
    heads = model_file.CLASSIFIERS
    return evaluate._Pool("synthetic-test", {}, {head: reference[head].ravel() for head in heads},
                          {head: predicted[head].ravel() for head in heads},
                          {head: np.full(4 * n, -1) for head in heads}, np.tile(np.arange(4), n), np.repeat(np.arange(n), 4), n)


def test_the_unbiased_model_keeps_the_reference_shares_and_disagrees_at_the_measured_rate():
    shares = np.array([0.5, 0.3, 0.2])
    reference = np.random.default_rng(1).choice(3, size=200_000, p=shares)
    observed = np.bincount(reference, minlength=3) / len(reference)
    rng = np.random.default_rng(2)
    # Replacing where u < r = d / (1 - sum p^2) by the label at v of p, own label included, disagrees at d. A d above
    # 1 - sum p^2 (0.62 here) caps r at 1: every label is a fresh draw.
    for d, disagreement in ((0.15, 0.15), (0.9, 0.62)):
        simulated = evaluate._unbiased(reference, d, shares, rng.random(len(reference)), rng.random(len(reference)))
        assert np.mean(simulated != reference) == pytest.approx(disagreement, abs=0.005)
        assert np.bincount(simulated, minlength=3) / len(reference) == pytest.approx(observed, abs=0.005)
    u, v = rng.random(len(reference)), rng.random(len(reference))
    assert (evaluate._unbiased(reference, 0.0, shares, u, v) == reference).all()
    # One label only: no division by zero, and nothing to disagree with. A label with no share is never drawn, even at
    # the edge of the inverse CDF.
    one = np.zeros(10, dtype=int)
    assert (evaluate._unbiased(one, 0.0, np.array([1.0, 0.0, 0.0]), u[:10], v[:10]) == one).all()
    edge = evaluate._unbiased(np.zeros(4, dtype=int), 1.0, np.array([0.5, 0.5, 0.0]), np.zeros(4),
                              np.array([0.0, 0.5, 1 - 1e-17, 0.9999999999999999]))
    assert edge.tolist() == [0, 1, 1, 1]


def test_both_couplings_keep_each_platforms_shares_and_disagreement_rate():
    rng = np.random.default_rng(3)
    n = 50_000
    # Each platform has reference shares of its own, and the model disagrees on platform j at a rate of its own.
    intent_shares = [[0.5, 0.3, 0.2], [0.2, 0.5, 0.3], [0.34, 0.33, 0.33], [0.6, 0.3, 0.1]]
    reference = {"intent": np.column_stack([rng.choice(3, n, p=intent_shares[j]) for j in range(4)]),
                 "topic_group": rng.integers(0, 7, (n, 4))}
    flip = 0.1 * (np.arange(4) + 1)
    predicted = {head: np.where(rng.random((n, 4)) < flip, rng.integers(0, len(labels), (n, 4)), reference[head])
                 for head, labels in model_file.CLASSIFIERS.items()}
    pool = synthetic_pool(reference, predicted)
    plan = evaluate._plan(pool)
    for coupling in evaluate.COUPLINGS:
        simulated = evaluate._simulate(pool, plan, coupling, np.random.default_rng(4))
        for head, labels in model_file.CLASSIFIERS.items():
            assert [code for code, _, _, _ in plan[head]] == [0, 1, 2, 3]
            for code, mask, d, shares in plan[head]:
                ref = pool.reference[head][mask]
                assert d == pytest.approx(np.mean(pool.predicted[head][mask] != ref))
                assert shares == pytest.approx(np.bincount(ref, minlength=len(labels)) / len(ref))
                assert np.mean(simulated[head][mask] != ref) == pytest.approx(d, abs=0.01)
                assert np.bincount(simulated[head][mask], minlength=len(labels)) / len(ref) == pytest.approx(shares,
                                                                                                            abs=0.01)


def test_the_shared_coupling_leaves_every_gap_at_zero_where_a_cells_versions_agree():
    rng = np.random.default_rng(5)
    n = 300
    # Every version of a cell has the same reference label, and the measured predictions agree across them too, so
    # every platform has the same d and p, and so the same r.
    reference = {head: np.repeat(rng.integers(0, len(labels), (n, 1)), 4, axis=1)
                 for head, labels in model_file.CLASSIFIERS.items()}
    predicted = {head: np.repeat(np.where(rng.random((n, 1)) < 0.3, rng.integers(0, len(labels), (n, 1)),
                                          reference[head][:, :1]), 4, axis=1)
                 for head, labels in model_file.CLASSIFIERS.items()}
    pool = synthetic_pool(reference, predicted)
    plan = evaluate._plan(pool)
    counts = evaluate._resample(np.random.default_rng(6), pool.n_units, 200)
    shared = evaluate._simulate(pool, plan, "shared", np.random.default_rng(7))
    for head in model_file.CLASSIFIERS:
        by_cell = shared[head].reshape(n, 4)
        assert (by_cell == by_cell[:, :1]).all()                  # one label for every version of a cell
        assert (shared[head] != pool.reference[head]).any()       # and some were replaced
    low, high = evaluate._gap_intervals(pool, shared, counts)
    assert low.shape == high.shape == (6, 10) and (low == 0).all() and (high == 0).all()
    # Drawn independently, the versions part ways and the gaps open.
    low, high = evaluate._gap_intervals(pool, evaluate._simulate(pool, plan, "independent", np.random.default_rng(7)),
                                        counts)
    assert (high - low > 0).all()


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

    def recording(reference, d, shares, u, v):
        calls.append((len(reference), d, shares, u, v))
        return draw(reference, d, shares, u, v)

    monkeypatch.setattr(evaluate, "_unbiased", recording)
    path = lookup_model(tmp_path / "model.bin")
    result = evaluate.evaluate(path, n_boot=100)
    unbiased = result["unbiased"]
    assert (unbiased["runs"], unbiased["resamples"], unbiased["target"]) == (200, 500, 0.8)
    # Each run draws within each pool, head and platform, from that group's measured disagreement rate and reference
    # shares: real-test's ChatGPT items, then synthetic-test's platforms under each coupling.
    def group(pool, head, platform, n):
        found = head_of(result, pool, head, platform)
        return n, 1 - found["accuracy"], [found["labels"][label]["reference_share"] for label in model_file.CLASSIFIERS[head]]
    expected = [group("real-test", head, None, 600) for head in model_file.CLASSIFIERS]
    expected += [group("synthetic-test", head, p, 150) for _ in evaluate.COUPLINGS for head in model_file.CLASSIFIERS
                 for p in PLATFORMS]
    assert len(calls) == 200 * len(expected)
    for (n, d, shares, _, _), (n_expected, d_expected, shares_expected) in zip(calls[:len(expected)], expected):
        assert (n, d, list(shares)) == (n_expected, pytest.approx(d_expected), pytest.approx(shares_expected))
    # Independent: each version its own uniforms. Shared: one "replaced?" and one label uniform per cell and head, so
    # the four platforms' calls of a head get the same ones, cell by cell.
    independent, shared = calls[2:10], calls[10:18]
    for chunk, alike in ((independent, False), (shared, True)):
        for head_calls in (chunk[:4], chunk[4:]):
            for k in (3, 4):
                assert all(np.array_equal(call[k], head_calls[0][k]) for call in head_calls[1:]) is alike
    assert not np.array_equal(shared[0][3], shared[4][3])               # the two heads draw their own
    couplings = unbiased["couplings"]
    for coupling, found in couplings.items():
        shares = found["pass_share"]
        assert shares["both"] <= min(shares["real_share_error"], shares["platform_gap"])
        assert found["meets_target"] == (shares["both"] >= 0.8)
    # real-test is drawn once a run for both couplings; only the gaps differ. The case is sized so that the
    # independent coupling passes each rule in some runs and fails it in others (seeds 0 to 2: real rule 0.82 to 0.88,
    # gaps 0.47 to 0.51, both 0.37 to 0.41; shared gaps 0.97 to 1.0).
    assert couplings["independent"]["pass_share"]["real_share_error"] == couplings["shared"]["pass_share"]["real_share_error"]
    assert all(0 < share < 1 for share in couplings["independent"]["pass_share"].values())
    # The versions of a cell here share their reference labels, so shared errors cancel in the gaps: they pass more
    # often, and their intervals are narrower.
    assert couplings["shared"]["pass_share"]["platform_gap"] > couplings["independent"]["pass_share"]["platform_gap"]
    assert 0 < couplings["shared"]["mean_gap_width"] < couplings["independent"]["mean_gap_width"]
    # This model's own errors were drawn version by version, so its gap intervals are about as wide as the independent
    # coupling's (0.028 to 0.029 against 0.029, the shared ones 0.008): the widths show which bound a model is near.
    model_width = result["pools"]["synthetic-test"]["mean_gap_width"]
    assert abs(model_width - couplings["independent"]["mean_gap_width"]) < abs(model_width - couplings["shared"]["mean_gap_width"])
    # The model's width is the mean over its 60 reported gap intervals.
    reported = [gap["high"] - gap["low"] for labels in result["pools"]["synthetic-test"]["gaps"].values()
                for pairs in labels.values() for gap in pairs.values()]
    assert len(reported) == 60 and model_width == pytest.approx(sum(reported) / 60)
    # It simulates the measured disagreement rate of each head, pool and platform.
    assert unbiased["disagreement"]["real-test"] == {
        "chatgpt": {head: pytest.approx(1 - head_of(result, "real-test", head)["accuracy"])
                    for head in model_file.CLASSIFIERS}}
    assert unbiased["disagreement"]["synthetic-test"] == {
        p: {head: pytest.approx(1 - head_of(result, "synthetic-test", head, p)["accuracy"])
            for head in model_file.CLASSIFIERS} for p in PLATFORMS}
    # Seeded: the same seed gives the same result, another seed other draws.
    monkeypatch.setattr(evaluate, "_unbiased", draw)
    assert evaluate.evaluate(path, n_boot=100) == result
    other = evaluate.evaluate(path, n_boot=100, seed=1)
    assert other["unbiased"]["couplings"] != couplings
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
    # The simulation under both couplings, next to the model's own gap intervals.
    assert "| independently (lower bound) |" in report and "| together (upper bound) |" in report
    assert "The model's own 60 platform-gap intervals are" in report and "real-test resamples its 5 users" in report
    # A result holding NaN is refused, and nothing is written.
    result["pools"]["real-test"]["overall"]["heads"]["intent"]["accuracy"] = float("nan")
    with pytest.raises(ValueError):
        evaluate.write_report(result, tmp_path / "nan")
    assert not (tmp_path / "nan").exists()


def test_model_eval_prints_the_verdict_and_writes_the_report_under_its_version(monkeypatch, tmp_path, capsys, quick):
    case = Case()
    perfect(case)
    Faked(monkeypatch, case)
    assert store.reports_dir() != REPO_ROOT / "reports"                 # conftest.py's folder
    path = lookup_model(tmp_path / "v7-lookup.bin", version=7)
    assert cli.main(["model-eval", str(path), "--boot", "100"]) == 0
    out = capsys.readouterr().out
    folder = store.reports_dir() / "v7"
    assert sorted(p.name for p in folder.iterdir()) == ["confusion.json", "metrics.json", "report.md"]
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert (metrics["n_boot"], metrics["seed"], metrics["model"]["classifier_version"]) == (100, 0, 7)
    assert out.startswith("v7 passes the bar.\n")
    for row in evaluate.bar_rows(metrics):
        assert row[0] in out
    assert ("Unbiased model, 10 runs of 50 resamples (real-test share errors / platform gaps / both, then whether both "
            "reach 80%): independent draws 100.0% / 100.0% / 100.0%, met; draws shared within a cell 100.0% / 100.0% / "
            "100.0%, met.\n") in out
    assert ("Mean width of the 60 platform-gap intervals: the model 0.0 points; unbiased with independent draws 0.0, "
            "with draws shared within a cell 0.0.\n") in out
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
    assert sorted(p.name for p in store.reports_dir().iterdir()) == ["v7"]


def test_model_eval_refuses_another_files_report_and_rewrites_its_own(monkeypatch, tmp_path, capsys, quick):
    case = Case()
    perfect(case)
    faked = Faked(monkeypatch, case)
    path = lookup_model(tmp_path / "v7-lookup.bin", version=7)
    assert cli.main(["model-eval", str(path), "--boot", "100"]) == 0
    folder = store.reports_dir() / "v7"
    assert store.recorded_sha256(7) == hashlib.sha256(path.read_bytes()).hexdigest()
    # The same file rewrites its own report, here at another --boot.
    assert cli.main(["model-eval", str(path), "--boot", "50"]) == 0
    assert json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["n_boot"] == 50
    written = {p.name: p.read_bytes() for p in folder.iterdir()}
    capsys.readouterr()
    # Another file of version 7 is refused before any pool is read, and version 7's report stays as it was.
    other = lookup_model(tmp_path / "v7-other.bin", version=7, intent_order=(1, 2, 0))
    faked.read.clear()
    assert cli.main(["model-eval", str(other), "--boot", "100"]) == 1
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "version 7 is recorded in" in err and "new version number" in err
    assert faked.read == [] and {p.name: p.read_bytes() for p in folder.iterdir()} == written
