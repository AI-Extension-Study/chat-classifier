# test_v3_evaluate.py: v3's evaluation and its bar (v3/evaluate.py), and the v3-eval command. The three test pools are
# toy messages frozen in the temporary data folder conftest.py makes. Their votes and Opus's check-2 labels are real
# label jobs, answered on disk as the runners leave them (test_v3_cells.log_try, test_v3_votes.reply). The model files
# are lookup models: a static net over helpers' 12 tokens whose labels a message's words set (WORDS gives a word for
# each main label, and "a" says Commercial yes), so a test sets every prediction by hand; the other candidates are the
# same net with its main labels turned one place. The race is written as v3-train, v3-bench and v3-pick leave it: each
# file's record, bench.json, pick.json, and spend.json. Nothing is downloaded and no test reaches the network.
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch

from chatcls import cli, store
from chatcls.items import Item, Turn
from chatcls.taxonomy import PLATFORMS
from chatcls.v3 import bench, budget, evaluate, export, jobs, model_file, nets, pick, pools, simulate, votes
from chatcls.v3 import cli as v3_cli
from chatcls.v3.inputs import Encoder
from chatcls.v3.labels import MAIN_LABELS
from helpers import TOKENS, VOCAB, toy_tokenizer, v3_query, v3_synthetic
from test_v3_cells import log_try
from test_v3_samples import trap
from test_v3_votes import drop_tries, open_batch, reply, settle

SO, MC, NV, FL, EA = MAIN_LABELS
TOKENIZER_JSON = toy_tokenizer().to_str()
WORDS = dict(zip(MAIN_LABELS, ("the", "cat", "sat", "on", "mat")))
YES = "a"
# Words no toy token holds: every WildChat message's earlier turns say them, which no prediction reads and no report
# may show.
SECRET = "zebra quokka narwhal"
PAIRS = ["chatgpt-gemini", "chatgpt-claude", "chatgpt-ai_mode", "gemini-claude", "gemini-ai_mode", "claude-ai_mode"]
ZERO = {"estimate": 0.0, "low": 0.0, "high": 0.0}
NONE = {"estimate": None, "low": None, "high": None}
# Each labeller's job and budget line: the three voters' full votes and Opus's check of the test pools.
JOBS = {"deepseek": ("vote-deepseek", 2), "haiku": ("vote-haiku", 5), "sonnet": ("vote-sonnet", 6),
        "opus": ("check2-opus", 7)}
STRATA = ["wildchat", "nq", "msmarco", "orcas", *(f"synthetic-{platform}" for platform in PLATFORMS)]
# The dev labels the race's candidates were scored against, and that pick is told are the labels now: the test pools
# alone are frozen here, so there are no real dev labels to hash.
DEV_LABELS = hashlib.sha256(b"the dev labels").hexdigest()


# The lookup models

def lookup_graph(turn: int = 0) -> bytes:
    """A static net's 8-bit graph that labels a message by its target's words: WORDS[MAIN_LABELS[k]] gives the main
    label MAIN_LABELS[(k + turn) % 5], and "a" Commercial yes. Those six tokens have one-hot rows and every other token
    a zero row, so the earlier turns and words outside the toy vocabulary move nothing."""
    vectors = np.zeros((len(TOKENS), 6), np.float32)
    for k, label in enumerate(MAIN_LABELS):
        vectors[VOCAB[WORDS[label]], k] = 1.0
    vectors[VOCAB[YES], 5] = 1.0
    net = nets.StaticNet(vectors, Encoder(TOKENIZER_JSON).special.values())
    with torch.no_grad():
        for head in (net.main, net.commercial):
            head.weight.zero_()
            head.bias.zero_()
        for k in range(len(MAIN_LABELS)):
            net.main.weight[(k + turn) % len(MAIN_LABELS), k] = 10.0       # the target's half of the pooled vector
        net.commercial.weight[1, 5] = 10.0
        net.commercial.bias[0] = 1.0                                       # no, unless the target says "a"
    return export.to_onnx(net.quantized())


@pytest.fixture(scope="module")
def graphs() -> dict[str, bytes]:
    return {"lookup": lookup_graph(), "turned": lookup_graph(1)}


def said(label: tuple[str, bool]) -> str:
    """The words the lookup model labels (main, commercial)."""
    main, commercial = label
    return f"{WORDS[main]} {YES}" if commercial else WORDS[main]


# The test pools, their votes and Opus's labels

class Case:
    """The three test pools, message by message. Each message has its votes: a (main, commercial) pair that DeepSeek and
    Haiku both give, a dict of each voter's pair, or None for no vote; the pair the lookup model gives it (its words),
    the voted pair by default; and Opus's pair when it is in the check set."""

    def __init__(self):
        self.made = {name: [] for name in pools.TEST_POOLS}
        self.labels = {labeller: {} for labeller in JOBS}
        self.k = 0

    def _add(self, pool, item, voted, opus):
        self.made[pool].append(item)
        given = {"deepseek": voted, "haiku": voted} if isinstance(voted, tuple) else (voted or {})
        for voter, label in given.items():
            self.labels[voter][item.item_id] = label
        if opus is not None:
            self.labels["opus"][item.item_id] = opus
        return item.item_id

    def wildchat(self, voted, model=None, *, user=None, opus=None):
        """A WildChat message after two earlier turns, by a user of its own, or by user."""
        self.k += 1
        turns = (Turn("user", SECRET), Turn("assistant", SECRET), Turn("user", said(model or voted)))
        meta = {"hashed_ip": user or f"user{self.k}", "conversation_hash": f"h{self.k}", "country": "United States"}
        item = Item(f"wc-h{self.k}-0", "wildchat", "chatgpt", turns, meta=meta)
        return self._add(pools.WILDCHAT_TEST, item, voted, opus)

    def query(self, source, voted, model=None, *, opus=None):
        self.k += 1
        item = v3_query(source, self.k, text=f"{said(model or voted)} q{self.k}")
        return self._add(pools.SEARCH_TEST, item, voted, opus)

    def cell(self, versions, *, intended=(FL, False), opus=None):
        """A cell written once for each platform of versions, platform to (votes, the model's pair)."""
        self.k += 1
        cell = f"v3te{self.k:05d}"
        return [self._add(pools.SYNTHETIC_TEST, v3_synthetic(cell, platform, *intended, text=said(model or voted)),
                          voted, (opus or {}).get(platform))
                for platform, (voted, model) in versions.items()]

    def run(self):
        """Freeze the three test pools, then make and answer each labeller's job over the messages it labels."""
        for name, items in self.made.items():
            store.freeze_pool(name, items)
        items = pools.read(pools.TEST_POOLS)
        for labeller, (name, line) in JOBS.items():
            given = self.labels[labeller]
            mine = [item for item in items if item.item_id in given]
            if mine:
                answer(name, mine, labeller, line, given)
        return self


def answer(name, items, labeller, line, labels):
    """The labeller's job over items, made and answered: one whole try a paste, labels[item id] = (main, commercial)."""
    votes.make_job(name, items, voter=labeller, line=line)
    for paste in jobs.read_job(name)["pastes"]:
        log_try(jobs.jobs_root() / name, paste["id"], 1, reply(paste, labels), True, votes.MODELS[labeller][1])


def small() -> Case:
    """A few messages in each pool, each voted, in the check set with Opus agreeing, and called right but one."""
    case = Case()
    for label in ((FL, False), (EA, True), (MC, False), (NV, True), (SO, False), (FL, True)):
        case.wildchat(label, opus=label)
    case.query("nq", (FL, False), opus=(FL, False))
    case.query("msmarco", (EA, False), (NV, False), opus=(EA, False))
    case.query("orcas", (NV, True), opus=(NV, True))
    case.cell({platform: ((NV, True), None) for platform in PLATFORMS}, intended=(NV, True),
              opus=dict.fromkeys(PLATFORMS, (NV, True)))
    case.cell({platform: ((EA, False), None) for platform in PLATFORMS}, intended=(EA, False))
    return case


# The race: the candidates' files and records, bench.json, pick.json and spend.json

def bench_result(model: model_file.ModelFile, median: float = 5.0, matching: int = 50) -> dict:
    """A candidate's result as v3-bench records it, for the file's payload."""
    return {"model_sha256": model.header["onnx"]["sha256"], "ort_version": "1.31.1", "chrome_version": "158.0.8127.91",
            "throttle": 4, "threads": 1, "tokens": 160, "runs": 200, "warmup": 20, "graph_optimization": "basic",
            "load_ms": 400.0, "per_message_ms": {"median": median, "mean": median + 0.25, "p95": median + 1.0},
            "memory_bytes": 20_000_000, "wasm_memory_bytes": 16_777_216,
            "runtime_agreement": {"n": 50, "matching": matching, "share": matching / 50, "max_abs_diff": 2e-7}}


def race(graphs) -> dict[str, Path]:
    """Candidates A (the lookup model), B and C (the turned one) in data/models/, each with its record as v3-train
    writes it; their bench results (C too slow, B's browser labels off on one item); pick.json as v3-pick writes it;
    and spend.json as v3-spend --write writes it. A has the best dev kappa, so the pick is A."""
    kappas = {"A": 0.70, "B": 0.60, "C": 0.55}
    folder = store.data_dir() / "models"
    results = {}
    for letter in ("A", "B", "C"):
        path = model_file.write_model(folder / f"v3-candidate-{letter}.bin", version=3, candidate=letter,
                                      base=f"toy/{letter.lower()}", base_revision="r1", tokenizer_json=TOKENIZER_JSON,
                                      onnx_bytes=graphs["lookup" if letter == "A" else "turned"])
        model = model_file.read_model(path)
        record = {"candidate": letter, "sha256": model.sha256, "onnx_sha256": model.header["onnx"]["sha256"],
                  "bytes": model.size, "dev": {"n": 100, "kappa_main": kappas[letter]},
                  "dev_labels_sha256": DEV_LABELS, "graph_optimization": "basic"}
        path.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
        results[letter] = bench_result(model, median=125.0 if letter == "C" else 5.0,
                                       matching=49 if letter == "B" else 50)
    bench.write(results)
    pick.write(pick.pick(pick.load(), DEV_LABELS))
    store._write_json(store.reports_dir() / "v3" / "spend.json", v3_cli.spend_record())
    return {letter: folder / f"v3-candidate-{letter}.bin" for letter in results}


def scope(result, name, head="main"):
    return result["scopes"][name][head]


def rule(result, name):
    (found,) = [r for r in result["rules"] if r["rule"] == name]
    return found


def approx(value):
    return None if value is None else pytest.approx(value)


@pytest.fixture
def shared(monkeypatch):
    """simulate.share_pass, recorded: each call's arguments, and a canned answer."""
    calls = []

    def share_pass(shares, d, n_items, **kwargs):
        calls.append((list(shares), d, n_items, kwargs))
        return {"pass_share": 0.875, "mean_width": 0.042}

    monkeypatch.setattr(simulate, "share_pass", share_pass)
    return calls


# The metrics

def test_the_metrics_of_a_small_fixed_set(graphs, monkeypatch, shared):
    case = Case()
    # (votes, the model's pair, Opus's pair). w2's voters split on the main label and Sonnet decides EA; q1's split on
    # the flag only, and Sonnet's yes decides it while its main label does not count.
    case.wildchat((FL, False), opus=(FL, False))
    case.wildchat({"deepseek": (EA, False), "haiku": (FL, False), "sonnet": (EA, False)}, (FL, False), opus=(EA, True))
    case.wildchat((MC, False), (MC, True))
    case.query("nq", {"deepseek": (FL, True), "haiku": (FL, False), "sonnet": (NV, True)}, (FL, True), opus=(NV, True))
    case.cell({"chatgpt": ((NV, True), None), "gemini": ((SO, False), (EA, False))}, intended=(NV, True),
              opus={"chatgpt": (NV, True), "gemini": (SO, False)})
    case.run()
    paths = race(graphs)
    # Every label comes from the file's predict, in one onnxruntime session: the file's own.
    sessions, predicted, real_session, real_predict = [], [], ort.InferenceSession, model_file.ModelFile.predict

    def session(*args, **kwargs):
        sessions.append(args[1].graph_optimization_level)
        return real_session(*args, **kwargs)

    def predict(self, items, batch_size=64):
        predicted.append([item.item_id for item in items])
        return real_predict(self, items, batch_size)

    monkeypatch.setattr(model_file.ort, "InferenceSession", session)
    monkeypatch.setattr(model_file.ModelFile, "predict", predict)
    result = evaluate.evaluate(paths["A"], n_boot=200)
    assert sessions == [ort.GraphOptimizationLevel.ORT_ENABLE_BASIC]
    assert len(predicted) == 1 and len(predicted[0]) == 6

    # The main label over all six. Voted FL, EA, MC, FL, NV, SO; the model FL, FL, MC, FL, NV, EA.
    main = scope(result, "overall")
    assert (main["n"], main["accuracy"]) == (6, pytest.approx(4 / 6))
    assert main["kappa"] == pytest.approx(5 / 9)            # (4 * 6 - (2*3 + 1*1 + 1*1 + 1*1 + 1*0)) / (36 - 9)
    expected = {SO: (None, 0.0, 1 / 6, 0.0), MC: (1.0, 1.0, 1 / 6, 1 / 6), NV: (1.0, 1.0, 1 / 6, 1 / 6),
                FL: (2 / 3, 1.0, 2 / 6, 3 / 6), EA: (0.0, 0.0, 1 / 6, 1 / 6)}     # SO never said: no precision
    for label, values in expected.items():
        found = main["labels"][label]
        keys = ("precision", "recall", "voted_share", "model_share")
        assert [found[key] for key in keys] == list(map(approx, values))
        assert found["share_error"]["estimate"] == pytest.approx(values[3] - values[2], abs=1e-12)
        assert found["share_error"]["low"] <= found["share_error"]["estimate"] <= found["share_error"]["high"]
    assert result["confusion"]["overall"]["main"] == [[0, 0, 0, 0, 1], [0, 1, 0, 0, 0], [0, 0, 1, 0, 0],
                                                      [0, 0, 0, 2, 0], [0, 0, 0, 1, 0]]
    # Against Opus, over the five messages it labelled (w3 is not in the check set). Opus FL, EA, NV, NV, SO.
    assert main["opus"] == {"n": 5, "model": pytest.approx(4 / 19), "voted": pytest.approx(14 / 19)}
    # The flag. Voted no, no, no, yes, yes, no; the model no, no, yes, yes, yes, no.
    flag = scope(result, "overall", "commercial")
    assert (flag["n"], flag["accuracy"], flag["kappa"]) == (6, pytest.approx(5 / 6), pytest.approx(2 / 3))
    assert [flag["labels"]["yes"][key] for key in ("precision", "recall", "voted_share", "model_share")] == \
        [pytest.approx(2 / 3), 1.0, pytest.approx(2 / 6), pytest.approx(3 / 6)]
    assert [flag["labels"]["no"][key] for key in ("precision", "recall")] == [1.0, pytest.approx(3 / 4)]
    assert flag["labels"]["yes"]["share_error"]["estimate"] == pytest.approx(1 / 6)
    assert result["confusion"]["overall"]["commercial"] == [[3, 1], [0, 2]]
    assert flag["opus"] == {"n": 5, "model": pytest.approx(8 / 13), "voted": pytest.approx(8 / 13)}

    # Each platform by itself: WildChat, search by source, the synthetic test's platforms.
    assert list(result["scopes"]) == ["overall", *STRATA]
    wildchat = scope(result, "wildchat")
    assert (wildchat["n"], wildchat["accuracy"], wildchat["kappa"]) == (3, pytest.approx(2 / 3), pytest.approx(0.5))
    assert wildchat["opus"] == {"n": 2, "model": 0.0, "voted": 1.0}
    assert wildchat["labels"][FL]["share_error"]["estimate"] == pytest.approx(1 / 3)
    assert wildchat["labels"][SO]["share_error"] == ZERO
    # One query and one cell: every resample draws them, so their intervals are points. One message of a label: kappa is
    # 0 / 0, so None.
    nq = scope(result, "nq")
    assert (nq["n"], nq["accuracy"], nq["kappa"], nq["opus"]) == (1, 1.0, None, {"n": 1, "model": 0.0, "voted": 0.0})
    assert nq["labels"][FL]["share_error"] == ZERO
    assert scope(result, "nq", "commercial")["labels"]["yes"]["share_error"] == ZERO
    empty = scope(result, "msmarco")
    assert (empty["n"], empty["accuracy"], empty["kappa"], empty["opus"]) == (0, None, None, {"n": 0, "model": None,
                                                                                              "voted": None})
    assert empty["labels"][FL] == {"precision": None, "recall": None, "voted_share": None, "model_share": None,
                                   "share_error": NONE}
    gemini = scope(result, "synthetic-gemini")
    assert (gemini["n"], gemini["accuracy"], gemini["kappa"]) == (1, 0.0, 0.0)
    assert gemini["labels"][SO]["share_error"] == {"estimate": -1.0, "low": -1.0, "high": -1.0}
    # The platform gaps: the share error on the first platform minus on the second, by the same resampled cells.
    gaps = result["gaps"]["main"]
    assert list(gaps[SO]) == PAIRS
    assert gaps[SO]["chatgpt-gemini"] == {"estimate": 1.0, "low": 1.0, "high": 1.0}
    assert gaps[EA]["chatgpt-gemini"] == {"estimate": -1.0, "low": -1.0, "high": -1.0}
    assert gaps[FL]["chatgpt-gemini"] == ZERO and gaps[SO]["chatgpt-claude"] == NONE
    assert result["gaps"]["commercial"]["yes"]["chatgpt-gemini"] == ZERO

    # Rule 1 fails: 4/19 is below 14/19 less 0.05. Rule 2 fails: fact_lookup's share error on WildChat is +1/3.
    assert rule(result, "opus_kappa") == {"rule": "opus_kappa", "job": "check2-opus", "n": 5,
                                          "model_kappa": pytest.approx(4 / 19), "voted_kappa": pytest.approx(14 / 19),
                                          "margin": 0.05, "needs": pytest.approx(14 / 19 - 0.05), "holds": False}
    real = rule(result, "real_share_error")
    assert (real["pool"], real["bar"], real["intervals"], real["holds"]) == ("v3-wildchat-test", 0.03, 5, False)
    assert [outside["label"] for outside in real["outside"]] == [FL, EA]
    assert result["passes"] is False and result["bar"] == {"opus_kappa_margin": 0.05, "real_share_error": 0.03}

    # What was scored, pool by pool, and the check set.
    assert result["pools"] == {
        "v3-wildchat-test": {"items": 3, "units": 3, "no_votes": 0, "main": {"scored": 3, "undecided": 0},
                             "commercial": {"scored": 3, "undecided": 0}, "opus_labels": 2, "opus_with_voted_main": 2},
        "v3-search-test": {"items": 1, "units": 1, "no_votes": 0, "main": {"scored": 1, "undecided": 0},
                           "commercial": {"scored": 1, "undecided": 0}, "opus_labels": 1, "opus_with_voted_main": 1},
        "v3-synthetic-test": {"items": 2, "units": 1, "no_votes": 0, "main": {"scored": 2, "undecided": 0},
                              "commercial": {"scored": 2, "undecided": 0}, "opus_labels": 2, "opus_with_voted_main": 2}}
    assert result["check"] == {"job": "check2-opus", "asked": 5, "opus_labels": 5, "opus_with_voted_main": 5}
    # The generator's check: s1 got the label it was written for, s2 did not, on either head.
    generator = result["generator"]
    assert generator["main"]["overall"] == {"chats": 2, "intended": 1, "share": 0.5}
    assert generator["main"]["by_platform"] == {"chatgpt": {"chats": 1, "intended": 1, "share": 1.0},
                                                "gemini": {"chats": 1, "intended": 0, "share": 0.0},
                                                "claude": {"chats": 0, "intended": 0, "share": None},
                                                "ai_mode": {"chats": 0, "intended": 0, "share": None}}
    assert generator["commercial"]["overall"] == {"chats": 2, "intended": 1, "share": 0.5}
    # An unbiased model at the model's disagreement on WildChat (1 of 3) and the voted shares there. share_pass draws
    # each message on its own, so each is resampled on its own too, and nothing is said about users.
    assert shared == [([0.0, pytest.approx(1 / 3), 0.0, pytest.approx(1 / 3), pytest.approx(1 / 3)],
                       pytest.approx(1 / 3), 3, {"per_user": 1, "runs": 200, "boot": 500, "seed": 0, "margin": 0.03})]
    unbiased = result["unbiased"]
    assert (unbiased["messages"], unbiased["d"], unbiased["pass_share"]) == (3, pytest.approx(1 / 3), 0.875)
    assert (unbiased["runs"], unbiased["resamples"]) == (200, 500) and "per_user" not in unbiased
    assert unbiased["model_mean_width"] > 0
    line = evaluate.unbiased_line(result)
    assert line.startswith("A model with no bias, simulated on 3 messages at the model's disagreement on WildChat "
                           "(d = 0.333), passes rule 2 in 87.5% of 200 runs of 500 resamples")
    assert "user" not in line
    # The same file, pools, votes, n_boot and seed give the same result.
    assert evaluate.evaluate(paths["A"], n_boot=200) == result


# The bar

def test_rule_1_compares_the_model_and_the_voted_labels_with_opus_on_the_same_items(graphs, monkeypatch, shared):
    case = Case()
    # Opus's label, the voted label and the model's on the check set's eight messages with a voted main label.
    case.wildchat((FL, False), opus=(FL, False))
    case.wildchat((FL, False), (EA, False), opus=(FL, False))
    case.wildchat((EA, False), opus=(EA, False))
    case.query("nq", (EA, False), (FL, False), opus=(EA, False))
    case.cell({"chatgpt": ((MC, False), None), "gemini": ((EA, False), (MC, False))}, opus={"chatgpt": (MC, False),
                                                                                            "gemini": (MC, False)})
    case.query("msmarco", (NV, False), opus=(NV, False))
    case.wildchat((SO, False), opus=(SO, False))
    # Two more that Opus labelled, where the voters split and no decider voted: no voted main label, so neither kappa
    # counts them, though the model's labels there are wrong.
    case.wildchat({"deepseek": (FL, False), "haiku": (EA, False)}, (EA, False), opus=(FL, False))
    case.wildchat({"deepseek": (MC, False), "haiku": (EA, False)}, (MC, False), opus=(EA, False))
    # And four the model gets wrong outside the check set.
    for _ in range(4):
        case.wildchat((FL, False), (EA, False))
    case.run()
    paths = race(graphs)
    result = evaluate.evaluate(paths["A"], n_boot=100)
    # Over the eight: Opus FL FL EA EA MC MC NV SO; voted FL FL EA EA MC EA NV SO, 7 agree; the model FL EA EA FL MC MC
    # NV SO, 6 agree. Chance agreement is 14 of 64 for both, so kappa is (56 - 14) / 50 and (48 - 14) / 50.
    found = rule(result, "opus_kappa")
    assert found == {"rule": "opus_kappa", "job": "check2-opus", "n": 8, "model_kappa": pytest.approx(0.68),
                     "voted_kappa": pytest.approx(0.84), "margin": 0.05, "needs": pytest.approx(0.79), "holds": False}
    assert scope(result, "overall")["opus"] == {"n": 8, "model": pytest.approx(0.68), "voted": pytest.approx(0.84)}
    assert result["check"] == {"job": "check2-opus", "asked": 10, "opus_labels": 10, "opus_with_voted_main": 8}
    # Per scope too, over the same messages: WildChat's four are FL FL EA SO for Opus and the votes, FL EA EA SO for the
    # model.
    assert scope(result, "wildchat")["opus"] == {"n": 4, "model": pytest.approx(7 / 11), "voted": 1.0}
    # At least the voted labels' kappa less the margin: 0.84 - 0.16 is 0.68 within rounding, which holds; a margin a
    # thousandth smaller does not.
    monkeypatch.setitem(evaluate.BAR, "opus_kappa_margin", 0.16)
    assert rule(evaluate.evaluate(paths["A"], n_boot=100), "opus_kappa")["holds"] is True
    monkeypatch.setitem(evaluate.BAR, "opus_kappa_margin", 0.159)
    assert rule(evaluate.evaluate(paths["A"], n_boot=100), "opus_kappa")["holds"] is False
    # Opus's labels from a job made with another prompt than the votes' are refused.
    record = jobs.jobs_root() / "check2-opus" / "job.json"
    job = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps(job | {"template_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match="another label prompt"):
        evaluate.evaluate(paths["A"], n_boot=100)


@pytest.mark.parametrize("problem", ["no check job", "a message outside the test pools"])
def test_rule_1_needs_opus_on_the_test_check_set(graphs, monkeypatch, problem):
    case = small()
    if problem == "no check job":
        case.labels["opus"].clear()
        case.run()
        match = "check2-opus is not made"
    else:
        # A training message in Opus's check job: its labels are not the test check set's.
        store.freeze_pool(pools.WILDCHAT_TRAIN, [Item("wc-train1-0", "wildchat", "chatgpt", (Turn("user", "on"),),
                                                      meta={"hashed_ip": "trainer", "conversation_hash": "train1"})])
        real = pools.read

        def read(names, missing_ok=False):
            return real([*names, pools.WILDCHAT_TRAIN] if list(names) == list(pools.TEST_POOLS) else names, missing_ok)

        monkeypatch.setattr(pools, "read", read)
        case.labels["opus"]["wc-train1-0"] = (FL, False)
        case.run()
        monkeypatch.setattr(pools, "read", real)
        match = "1 message in no test pool"
    paths = race(graphs)
    with pytest.raises(ValueError, match=match):
        evaluate.evaluate(paths["A"], n_boot=50)


def test_rule_2_resamples_users_and_fails_a_label_4_points_off(graphs, monkeypatch, shared):
    case = Case()
    # 40 users with two messages whose errors cancel: a make_change message called navigational, and a navigational one
    # called make_change.
    for u in range(40):
        case.wildchat((MC, False), (NV, False), user=f"pair{u}")
        case.wildchat((NV, False), (MC, False), user=f"pair{u}")
    # 60 users with two messages each, called right, but for 8 users' fact_lookup message, called explanation_advice:
    # 8 of the 200 messages, 4 points.
    for u in range(60):
        case.wildchat((FL, False), (EA, False) if u < 8 else None, user=f"user{u}")
        case.wildchat((SO, False), user=f"user{u}")
    # A bias outside WildChat, which rule 2 does not read: three cells' social_other messages called explanation_advice.
    case.query("nq", (FL, False), opus=(FL, False))
    for _ in range(3):
        case.cell({platform: ((SO, False), (EA, True)) for platform in PLATFORMS})
    case.run()
    paths = race(graphs)
    result = evaluate.evaluate(paths["A"], n_boot=500)
    assert result["pools"]["v3-wildchat-test"]["units"] == 100
    wildchat = scope(result, "wildchat")
    assert wildchat["accuracy"] == pytest.approx(112 / 200)
    # A resample takes a user with both messages, so make_change's and navigational's errors cancel in every resample:
    # their intervals are points at zero. Drawn message by message, they would not be.
    assert wildchat["labels"][MC]["share_error"] == ZERO and wildchat["labels"][NV]["share_error"] == ZERO
    assert wildchat["labels"][SO]["share_error"] == ZERO
    error = wildchat["labels"][EA]["share_error"]
    assert error["estimate"] == pytest.approx(0.04) and 0 < error["low"] and error["high"] > 0.03
    assert wildchat["labels"][FL]["share_error"]["estimate"] == pytest.approx(-0.04)
    found = rule(result, "real_share_error")
    assert found["holds"] is False and found["intervals"] == 5
    assert [outside["label"] for outside in found["outside"]] == [FL, EA]
    assert found["worst"]["label"] in (FL, EA) and abs(found["worst"]["end"]) > 0.04
    # Over every test message the synthetic bias puts social_other outside the bar (12 of 213 messages, in every
    # resample); rule 2 reads WildChat's alone, where it is zero.
    assert scope(result, "overall")["labels"][SO]["share_error"] == pytest.approx(
        {"estimate": -12 / 213, "low": -12 / 213, "high": -12 / 213})
    assert result["passes"] is False
    # The unbiased model is held to rule 2's own margin, passed from the bar rather than left to share_pass's default.
    assert shared[-1][3].get("margin") == evaluate.BAR["real_share_error"] == 0.03
    monkeypatch.setitem(evaluate.BAR, "real_share_error", 0.05)
    evaluate.evaluate(paths["A"], n_boot=50)
    assert shared[-1][3].get("margin") == 0.05


def test_a_bias_equal_on_every_platform_leaves_every_gap_at_zero(graphs, shared):
    case = Case()
    case.wildchat((FL, False), opus=(FL, False))
    case.query("nq", (FL, False))
    for c in range(40):
        voted = (MAIN_LABELS[c % 5], c % 4 == 0)
        # On every platform alike, the model calls every social_other cell make_change, and half the fact_lookup cells
        # explanation_advice and Commercial yes.
        model = (MC, voted[1]) if voted[0] == SO else (EA, True) if voted[0] == FL and c % 2 == 0 else voted
        case.cell({platform: (voted, model) for platform in PLATFORMS}, intended=voted)
    case.run()
    result = evaluate.evaluate(race(graphs)["A"], n_boot=300)
    for head, labels in (("main", MAIN_LABELS), ("commercial", ("no", "yes"))):
        for label in labels:
            for pair in PAIRS:
                assert all(abs(end) < 1e-12 for end in result["gaps"][head][label][pair].values())
    # The bias is there, the same on every platform: 8 of 40 cells move from social_other to make_change, 4 from
    # fact_lookup to explanation_advice, and 2 of those from no to yes, with intervals of some width.
    for head, label, error in (("main", SO, -8 / 40), ("main", MC, 8 / 40), ("main", FL, -4 / 40), ("main", EA, 4 / 40),
                               ("commercial", "yes", 2 / 40)):
        found = [scope(result, f"synthetic-{platform}", head)["labels"][label]["share_error"] for platform in PLATFORMS]
        assert found[0]["estimate"] == pytest.approx(error) and found[0]["low"] < found[0]["high"]
        assert all(other == pytest.approx(found[0], abs=1e-12) for other in found[1:])


# What is scored

def test_items_without_a_voted_label_are_counted_not_scored(graphs, monkeypatch, shared):
    case = Case()
    first = case.wildchat((FL, False), opus=(FL, False))
    case.wildchat(None, (EA, True), opus=(EA, True))                                  # no vote at all
    main_split = case.wildchat({"deepseek": (EA, False), "haiku": (MC, False)}, (MC, True), opus=(MC, False))
    flag_split = case.wildchat({"deepseek": (FL, True), "haiku": (FL, False)}, (FL, False))
    case.wildchat({"haiku": (SO, False)}, (EA, True))                                 # one vote: both heads undecided
    query = case.query("nq", (FL, True))
    case.query("orcas", None, (NV, True))
    chatgpt, gemini, _, ai_mode = case.cell({"chatgpt": ((NV, True), None), "gemini": ((NV, True), None),
                                             "claude": (None, (EA, False)),
                                             "ai_mode": ({"deepseek": (NV, True), "haiku": (EA, True)}, (EA, True))},
                                            intended=(NV, True))
    case.run()
    paths = race(graphs)
    predicted, real_predict = [], model_file.ModelFile.predict

    def predict(self, items, batch_size=64):
        predicted.extend(item.item_id for item in items)
        return real_predict(self, items, batch_size)

    monkeypatch.setattr(model_file.ModelFile, "predict", predict)
    result = evaluate.evaluate(paths["A"], n_boot=100)
    assert result["pools"] == {
        "v3-wildchat-test": {"items": 5, "units": 3, "no_votes": 1, "main": {"scored": 2, "undecided": 2},
                             "commercial": {"scored": 2, "undecided": 2}, "opus_labels": 3, "opus_with_voted_main": 1},
        "v3-search-test": {"items": 2, "units": 1, "no_votes": 1, "main": {"scored": 1, "undecided": 0},
                           "commercial": {"scored": 1, "undecided": 0}, "opus_labels": 0, "opus_with_voted_main": 0},
        "v3-synthetic-test": {"items": 4, "units": 1, "no_votes": 1, "main": {"scored": 2, "undecided": 1},
                              "commercial": {"scored": 3, "undecided": 0}, "opus_labels": 0, "opus_with_voted_main": 0}}
    # Only messages with a voted label on some head are labelled by the model at all.
    assert sorted(predicted) == sorted([first, main_split, flag_split, query, chatgpt, gemini, ai_mode])
    # On WildChat the main label is scored on the first message and flag_split's, both fact_lookup and called so; the
    # flag on the first message and main_split's, both no, where the model says yes on main_split.
    wildchat, flag = scope(result, "wildchat"), scope(result, "wildchat", "commercial")
    assert (wildchat["n"], wildchat["accuracy"]) == (2, 1.0)
    assert wildchat["labels"][FL]["voted_share"] == 1.0 and wildchat["labels"][EA]["model_share"] == 0.0
    assert wildchat["labels"][EA]["share_error"] == ZERO
    assert (flag["n"], flag["accuracy"]) == (2, 0.5)
    assert flag["labels"]["yes"]["share_error"]["estimate"] == pytest.approx(0.5)
    # Rule 1 counts only the check-set messages with a voted main label: the first one.
    assert scope(result, "overall")["opus"]["n"] == 1 and rule(result, "opus_kappa")["n"] == 1
    assert (scope(result, "overall")["n"], scope(result, "overall", "commercial")["n"]) == (5, 6)
    assert scope(result, "synthetic-claude")["n"] == 0 and scope(result, "synthetic-ai_mode", "commercial")["n"] == 1
    report = evaluate.write_report(result, store.reports_dir() / "v3").read_text(encoding="utf-8")
    assert "| v3-wildchat-test | 5 | 3 | 2 | 2 | 2 | 2 | 1 | 3 | 1 |" in report


# The file

def test_evaluate_refuses_a_changed_file(graphs, monkeypatch):
    small().run()
    paths = race(graphs)
    data = paths["A"].read_bytes()
    reading = store.read_pool
    asked = trap(monkeypatch, pools.TEST_POOLS)
    # One byte of the payload flipped: refused before a pool, a vote or an Opus label is read, and nothing is written.
    paths["A"].write_bytes(data[:-40] + bytes([data[-40] ^ 1]) + data[-39:])
    with pytest.raises(ValueError, match="sha256"):
        evaluate.evaluate(paths["A"], n_boot=50)
    # Written again with other bytes that read_model takes (another base revision): not the file the pick compared.
    model_file.write_model(paths["A"], version=3, candidate="A", base="toy/a", base_revision="r2",
                           tokenizer_json=TOKENIZER_JSON, onnx_bytes=graphs["lookup"])
    with pytest.raises(ValueError, match="not the bytes v3-pick compared"):
        evaluate.evaluate(paths["A"], n_boot=50)
    # The other candidates the same way.
    other = paths["B"].read_bytes()
    paths["B"].write_bytes(other[:-40] + bytes([other[-40] ^ 1]) + other[-39:])
    with pytest.raises(ValueError, match="sha256"):
        evaluate.others([paths["B"]], n_boot=50)
    assert asked == [] and not (store.reports_dir() / "v3" / "metrics.json").exists()
    # Put back, A is scored.
    paths["A"].write_bytes(data)
    monkeypatch.setattr(store, "read_pool", reading)
    assert evaluate.evaluate(paths["A"], n_boot=50)["model"]["sha256"] == model_file.read_model(paths["A"]).sha256


def test_evaluate_scores_only_the_picked_file(graphs, tmp_path):
    small().run()
    paths = race(graphs)
    record = store.reports_dir() / "v3" / "pick.json"
    picked = json.loads(record.read_text(encoding="utf-8"))
    assert picked["pick"] == "A"
    # Another candidate is never scored against the bar in the pick's place: --others scores it, for information.
    with pytest.raises(ValueError, match="candidate B is not the pick"):
        evaluate.evaluate(paths["B"], n_boot=50)
    with pytest.raises(ValueError, match="candidate A is the pick"):
        evaluate.others([paths["B"], paths["A"]], n_boot=50)
    # A copy of the picked file elsewhere: metrics.json records the file's place, data/models/.
    copy = tmp_path / "elsewhere" / "v3-candidate-A.bin"
    copy.parent.mkdir()
    copy.write_bytes(paths["A"].read_bytes())
    with pytest.raises(ValueError, match="data/models/v3-candidate-A.bin"):
        evaluate.evaluate(copy, n_boot=50)
    # With no pick, or a pick of none (no candidate met the speed budgets), nothing is scored.
    store._write_json(record, picked | {"pick": None, "best": None})
    with pytest.raises(ValueError, match="no candidate"):
        evaluate.evaluate(paths["A"], n_boot=50)
    record.unlink()
    for score in (lambda: evaluate.evaluate(paths["A"], n_boot=50), lambda: evaluate.others([paths["B"]], n_boot=50)):
        with pytest.raises(ValueError, match="v3-pick"):
            score()
    # Once metrics.json records version 3, another file of version 3 is refused, even if a later pick names it.
    store._write_json(record, picked)
    evaluate.write_report(evaluate.evaluate(paths["A"], n_boot=50), store.reports_dir() / "v3")
    store._write_json(record, picked | {"pick": "B"})
    with pytest.raises(ValueError, match="version 3 is recorded"):
        evaluate.evaluate(paths["B"], n_boot=50)
    for n_boot, seed in ((0, 0), (1.5, 0), (10, -1)):
        with pytest.raises(ValueError, match="n_boot|seed"):
            evaluate.evaluate(paths["A"], n_boot=n_boot, seed=seed)


# The report

def test_the_report_records_the_model_sha256_for_version_3(graphs, shared):
    case = small().run()
    paths = race(graphs)
    model = model_file.read_model(paths["A"])
    result = evaluate.evaluate(paths["A"], n_boot=100)
    folder = store.reports_dir() / "v3"
    path = evaluate.write_report(result, folder)
    assert path == folder / "report.md"
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model"] == {"path": "data/models/v3-candidate-A.bin", "sha256": model.sha256, "bytes": model.size,
                                "classifier_version": 3, "candidate": "A", "base": "toy/a", "base_revision": "r1"}
    assert store.recorded_sha256(3) == model.sha256
    # metrics.json is the result without its confusion matrices, which confusion.json holds.
    assert metrics == json.loads(json.dumps({key: value for key, value in result.items() if key != "confusion"}))
    confusion = json.loads((folder / "confusion.json").read_text(encoding="utf-8"))
    assert (confusion["classifier_version"], confusion["rows"], confusion["columns"]) == (3, "voted", "model")
    assert confusion["labels"] == {"main": list(MAIN_LABELS), "commercial": ["no", "yes"]}
    assert confusion["scopes"] == result["confusion"]
    # The bench, pick and spend records as they are, and no machine path, message text or message id anywhere.
    records = metrics["records"]
    assert records["pick"]["pick"] == "A" and records["bench"]["candidates"]["B"]["runtime_agreement"]["matching"] == 49
    assert records["spend"]["total"]["cap"] == 50
    names = ("report.md", "metrics.json", "confusion.json")
    texts = [(folder / name).read_text(encoding="utf-8") for name in names]
    ids = [item.item_id for items in case.made.values() for item in items]
    for text in texts:
        assert SECRET not in text and str(store.data_dir()) not in text and str(Path.home()) not in text
        assert not any(item_id in text for item_id in ids)
    report = texts[0]
    assert report.startswith("# Classifier v3 on the test pools\n\nv3 ")
    assert f"Candidate A: `data/models/v3-candidate-A.bin`, base toy/a at r1, {model.size:,} bytes, sha256 " \
           f"{model.sha256}." in report
    assert "| Rule | Needs | Found | Holds |" in report
    assert "| rule 2, v3-wildchat-test share errors (5 main labels) | each 90% interval within ±3 points |" in report
    # The bench numbers with each candidate's runtime agreement beside them, the pick and why, and the spend.
    assert "| A | 5.00 | 5.25 | 6.00 | 400 | 20,000,000 | yes | 50 of 50 | 2e-07 |" in report
    assert "| B | 5.00 | 5.25 | 6.00 | 400 | 20,000,000 | yes | 49 of 50 | 2e-07 |" in report
    assert ("Dropped: B (browser labels differ from the evaluated ones); C (median 125.00 ms per message, over the "
            "120 ms budget)." in report)
    assert "| all lines |  |  | $50.00 |" in report
    # The same file scored and written again: the same three files, byte for byte.
    again = evaluate.evaluate(paths["A"], n_boot=100)
    evaluate.write_report(again, folder)
    assert [(folder / name).read_text(encoding="utf-8") for name in names] == texts


def test_the_spend_table_shows_what_is_held(graphs, shared):
    small().run()
    # check1r2-opus on line 7 has a batch still out, as at babea7b: its worst case is held, and counted in spent.
    votes.make_job("check1r2-opus", pools.read([pools.WILDCHAT_TEST])[:2], voter="opus", line=7)
    open_batch("check1r2-opus")
    record = v3_cli.spend_record()
    assert (record["lines"]["7"].get("held"), record["total"].get("held")) == (0.25, 0.25)
    assert record["lines"]["7"]["spent"] == round(budget.line_spent(7), 6) and record["lines"]["2"].get("held") == 0
    paths = race(graphs)
    folder = store.reports_dir() / "v3"
    report = evaluate.write_report(evaluate.evaluate(paths["A"], n_boot=50), folder).read_text(encoding="utf-8")
    line, total = record["lines"]["7"], record["total"]
    assert "| Line | Account | Job | Cap | Spent | Held | Left |" in report
    assert (f"| 7 | anthropic | {line['job']} | $5.00 | ${line['spent']:.4f} | $0.2500 | ${line['left']:.4f} |"
            in report)
    assert f"| all lines |  |  | $50.00 | ${total['spent']:.4f} | $0.2500 | ${total['left']:.4f} |" in report
    assert "Held is a reserve for requests not settled yet, counted in spent" in report
    # A spend.json written before its lines named what they hold says so in that column, not a number.
    written = json.loads((folder / "spend.json").read_text(encoding="utf-8"))
    for row in (*written["lines"].values(), written["total"]):
        del row["held"]
    store._write_json(folder / "spend.json", written)
    report = evaluate.write_report(evaluate.evaluate(paths["A"], n_boot=50), folder).read_text(encoding="utf-8")
    assert (f"| 7 | anthropic | {line['job']} | $5.00 | ${line['spent']:.4f} | not recorded | ${line['left']:.4f} |"
            in report)


def test_metrics_name_the_test_and_opus_label_digests(graphs, shared):
    case = Case()
    decided = case.wildchat({"deepseek": (EA, False), "haiku": (FL, False), "sonnet": (EA, True)}, (EA, False),
                            opus=(EA, True))
    agreed = case.wildchat((FL, False), opus=(FL, False))
    flag_split = case.wildchat({"deepseek": (FL, True), "haiku": (FL, False)}, (FL, False))
    both_split = case.wildchat({"deepseek": (MC, True), "haiku": (EA, False)}, (MC, False), opus=(MC, False))
    unvoted = case.wildchat(None, (EA, True), opus=(EA, True))
    query = case.query("nq", (NV, True), opus=(NV, False))
    (chat,) = case.cell({"chatgpt": ((SO, False), None)}, intended=(SO, False))
    case.run()
    paths = race(graphs)
    result = evaluate.evaluate(paths["A"], n_boot=50)
    folder = store.reports_dir() / "v3"
    report = evaluate.write_report(result, folder).read_text(encoding="utf-8")
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))

    def digest(rows):
        text = json.dumps(sorted(rows), separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    # The scored test messages' voted labels, [id, main, commercial, main shares, commercial share], sorted by id: a
    # head the voters split on with no decider stays null. both_split has no voted label on either head, so it is not
    # scored and has no row; unvoted has no vote.
    test_rows = [[decided, EA, False, [0.0, 0.0, 0.0, 1 / 3, 2 / 3], 1 / 3],
                 [agreed, FL, False, [0.0, 0.0, 0.0, 1.0, 0.0], 0.0],
                 [flag_split, FL, None, [0.0, 0.0, 0.0, 1.0, 0.0], 0.5],
                 [query, NV, True, [0.0, 0.0, 1.0, 0.0, 0.0], 1.0],
                 [chat, SO, False, [1.0, 0.0, 0.0, 0.0, 0.0], 0.0]]
    assert metrics.get("test_labels_sha256") == digest(test_rows)
    # Every label of Opus's check 2, [id, main, commercial], scored messages or not.
    opus_rows = [[decided, EA, True], [agreed, FL, False], [both_split, MC, False], [unvoted, EA, True],
                 [query, NV, False]]
    assert metrics.get("opus_labels_sha256") == digest(opus_rows)
    assert (result["test_labels_sha256"], result["opus_labels_sha256"]) == (digest(test_rows), digest(opus_rows))
    # report.md does not change: neither digest is in it.
    assert digest(test_rows) not in report and digest(opus_rows) not in report and "labels_sha256" not in report


def test_other_candidates_are_marked_for_information_only(graphs, shared):
    case = small().run()
    paths = race(graphs)
    result = evaluate.evaluate(paths["A"], n_boot=100)
    found = evaluate.others([paths["B"], paths["C"]], n_boot=100)
    a = model_file.read_model(paths["A"])
    assert found["information_only"] is True and found["after_pick"] == {"candidate": "A", "sha256": a.sha256}
    assert "for information only" in found["note"] and "never" in found["note"]
    assert list(found["candidates"]) == ["B", "C"]
    for letter, scored in found["candidates"].items():
        model = model_file.read_model(paths[letter])
        assert scored.get("information_only") is True
        assert scored["model"] == {"path": f"data/models/v3-candidate-{letter}.bin", "sha256": model.sha256,
                                   "bytes": model.size, "classifier_version": 3, "candidate": letter,
                                   "base": f"toy/{letter.lower()}", "base_revision": "r1"}
        # Scored the same way, from their own files: the turned lookup gets every main label wrong.
        assert set(scored) >= {"rules", "scopes", "gaps", "unbiased", "confusion"}
        assert scope(scored, "overall")["accuracy"] == 0.0 and scope(result, "overall")["accuracy"] > 0.9
        assert scope(scored, "overall", "commercial") == scope(result, "overall", "commercial")
        # Their scores and intervals, with no verdict: no passes, and no rule says whether it holds.
        assert "passes" not in scored and [sorted(rule) for rule in scored["rules"]] == [
            sorted(set(rule) - {"holds"}) for rule in result["rules"]]
        assert scored["rules"][1]["outside"] and scope(scored, "wildchat")["labels"][FL]["share_error"]["low"] < 0
    # The verdict and the record are the pick's alone.
    before = evaluate.verdict(result)
    result["others"] = found
    assert evaluate.verdict(result) == before
    folder = store.reports_dir() / "v3"
    report = evaluate.write_report(result, folder).read_text(encoding="utf-8")
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model"]["candidate"] == "A" and store.recorded_sha256(3) == a.sha256
    assert metrics["others"]["information_only"] is True and "confusion" not in metrics["others"]["candidates"]["B"]
    # In metrics.json, the other candidates' records hold no verdict key anywhere; the pick's record keeps its own.
    assert all(metrics["others"]["candidates"][letter]["information_only"] is True for letter in "BC")
    assert '"passes"' not in json.dumps(metrics["others"]) and '"holds"' not in json.dumps(metrics["others"])
    assert "passes" in metrics and all("holds" in rule for rule in metrics["rules"])
    confusion = json.loads((folder / "confusion.json").read_text(encoding="utf-8"))
    assert confusion["others"]["B"] == found["candidates"]["B"]["confusion"]
    assert "## Other candidates, after the pick, for information only" in report
    assert report.index("## Other candidates") > report.index("## The bar")
    ids = [item.item_id for items in case.made.values() for item in items]
    assert SECRET not in report and not any(item_id in report for item_id in ids)


# The command

def test_v3_eval_prints_the_verdict_each_rule_and_the_paths_written(graphs, capsys, shared):
    small().run()
    paths = race(graphs)
    assert cli.main(["v3-eval", str(paths["A"]), "--boot", "100", "--others"]) == 0
    out = capsys.readouterr().out.splitlines()
    result = json.loads((store.reports_dir() / "v3" / "metrics.json").read_text(encoding="utf-8"))
    assert result["n_boot"] == 100 and list(result["others"]["candidates"]) == ["B", "C"]
    assert out[0] == evaluate.verdict(result)
    first, second = result["rules"]
    assert out[1] == (f"  rule 1, main-label kappa with Opus on the test check set ({first['n']} messages): "
                      f"{first['model_kappa']:.3f}; needs at least the voted labels' {first['voted_kappa']:.3f} less "
                      f"0.05 ({first['needs']:.3f}). {'Holds' if first['holds'] else 'Fails'}.")
    assert out[2].startswith("  rule 2, v3-wildchat-test share errors (5 main labels): ")
    assert out[2].endswith(f"; needs each 90% interval within ±3 points. {'Holds' if second['holds'] else 'Fails'}.")
    assert out[3] == evaluate.unbiased_line(result) and out[3].startswith("A model with no bias, simulated on 6 ")
    assert out[4].startswith("Scored on the main label: v3-wildchat-test 6 of 6 messages")
    assert out[5].startswith("Other candidates, after the pick, for information only: B ")
    assert out[-1] == f"Wrote {store.reports_dir() / 'v3' / 'report.md'}, metrics.json and confusion.json."
    # The other candidates' scores are the ones others gives them together, on the same messages and resamples.
    together = evaluate.others([paths["B"], paths["C"]], n_boot=100)
    together["candidates"] = {letter: {key: value for key, value in scored.items() if key != "confusion"}
                              for letter, scored in together["candidates"].items()}
    assert result["others"] == json.loads(json.dumps(together))
    # Another candidate's file: one line, exit 1, nothing written.
    (store.reports_dir() / "v3" / "metrics.json").unlink()
    assert cli.main(["v3-eval", str(paths["C"])]) == 1
    assert "candidate C is not the pick" in capsys.readouterr().err
    assert not (store.reports_dir() / "v3" / "metrics.json").exists()


def test_v3_eval_refuses_while_check2_is_unfinished(graphs, capsys, shared):
    small().run()
    paths = race(graphs)
    metrics = store.reports_dir() / "v3" / "metrics.json"
    command = ["v3-eval", str(paths["A"]), "--boot", "50"]
    # Opus's last check-2 paste is not sent yet: rule 1's yardstick may still change.
    last = jobs.read_job("check2-opus")["pastes"][-1]["id"]
    drop_tries("check2-opus", {last})
    assert cli.main(command) == 1
    assert capsys.readouterr().err == (f"v3-eval needs finished labels: job check2-opus has 1 paste not finished "
                                       f"({last}): finish it with ./bin/paste v3-check --set 2 --budget USD\n")
    assert not metrics.exists()
    # v3-train, v3-bench and v3-pick do not read Opus's labels, so check 2 does not hold them up.
    votes.check_finished("v3-pick")
    # Sent, but its batch is still out: refused until a run collects it.
    log_try(jobs.jobs_root() / "check2-opus", last, 1, "no rows", False, votes.MODELS["opus"][1])
    log_try(jobs.jobs_root() / "check2-opus", last, 2, "no rows", False, votes.MODELS["opus"][1])
    open_batch("check2-opus")
    assert cli.main(command) == 1
    assert capsys.readouterr().err == (
        "v3-eval needs finished labels: job check2-opus has a batch out (its results not all logged) or a create that "
        "may have made one: collect it with ./bin/paste v3-check --set 2 --budget 0, which sends nothing new\n")
    assert not metrics.exists()
    # Collected: Opus refused that paste twice, which finishes it, so v3-eval goes on.
    settle("check2-opus")
    assert cli.main(command) == 0 and metrics.exists()
    # And with no check job at all, v3-eval says what makes it.
    shutil.rmtree(jobs.jobs_root() / "check2-opus")
    metrics.unlink()
    assert cli.main(command) == 1
    assert capsys.readouterr().err == ("v3-eval needs finished labels: job check2-opus is not made: run ./bin/paste "
                                       "v3-check --set 2 --budget USD\n")
    assert not metrics.exists()


def test_v3_eval_writes_the_picks_report_before_it_scores_the_others(graphs, capsys, shared):
    small().run()
    paths = race(graphs)
    folder = store.reports_dir() / "v3"
    # C's file changed after the pick, so scoring it is refused.
    data = paths["C"].read_bytes()
    paths["C"].write_bytes(data[:-40] + bytes([data[-40] ^ 1]) + data[-39:])
    assert cli.main(["v3-eval", str(paths["A"]), "--boot", "100", "--others"]) == 1
    captured = capsys.readouterr()
    # One line, naming the candidate and the reason.
    assert captured.err.startswith("--others: candidate C was not scored (") and captured.err.count("\n") == 1
    assert "the file changed after it was written" in captured.err
    # The pick's report is written all the same, without the other candidates, and the printout says so.
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["model"]["candidate"] == "A" and "others" not in metrics
    assert "## Other candidates" not in (folder / "report.md").read_text(encoding="utf-8")
    out = captured.out.splitlines()
    assert out[0] == evaluate.verdict(metrics) and not any(line.startswith("Other candidates") for line in out)
    assert out[-1] == f"Wrote {folder / 'report.md'}, metrics.json and confusion.json."
    # Byte for byte the report v3-eval writes without --others.
    names = ("report.md", "metrics.json", "confusion.json")
    written = [(folder / name).read_bytes() for name in names]
    assert cli.main(["v3-eval", str(paths["A"]), "--boot", "100"]) == 0
    assert [(folder / name).read_bytes() for name in names] == written
