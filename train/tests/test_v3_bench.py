# test_v3_bench.py: v3's speed bench (train/bench/ and v3/bench.py), the pick (v3/pick.py), and the v3-bench and
# v3-pick commands. The model files are toys: helpers' static base and toy_bert, exported as test_v3_model_file.py does.
# Only test_the_bench_runs_a_tiny_model_in_chrome starts Chrome, and only with CHATCLS_BENCH=1; the other run_bench
# tests answer for bench.mjs through a fake subprocess.run. conftest.py points CHATCLS_DATA and CHATCLS_REPORTS at
# temporary folders.
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from tokenizers.models import WordPiece

from chatcls import cli, store
from chatcls.items import Item, Turn
from chatcls.taxonomy import REPO_ROOT
from chatcls.v3 import bench, export, jobs, model_file, nets, pick, pools, train, votes
from chatcls.v3.inputs import MAX_TOKENS, Encoder
from chatcls.v3.model_file import INPUTS, OUTPUTS
from helpers import TOKENS, VECTORS, toy_bert, toy_tokenizer
from test_v3_cells import log_try
from test_v3_votes import drop_tries, finished_votes, reply, six_pools

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
TOKENIZER_JSON = toy_tokenizer().to_str()
# The toy vocabulary in reverse order, so that [PAD] is 11: padding with zeros would show.
REVERSED_JSON = toy_tokenizer(WordPiece({token: len(TOKENS) - 1 - i for i, token in enumerate(TOKENS)},
                                         unk_token="[UNK]")).to_str()
SEED = 20261204
WORDS = ("the", "cat", "sat", "on", "a", "mat", "dog")
LONG = " ".join(["the cat sat on a mat"] * 30)      # 180 tokens: over the 108 a target keeps
# The digest of the dev labels the toy candidates were scored against, and that pick is told are the labels now.
DEV_LABELS = hashlib.sha256(b"the dev labels").hexdigest()


def seeded(make, seed: int = SEED):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return make()


def static_graph(tokenizer_json: str) -> bytes:
    """The static net's 8-bit graph over the toy vectors, its rows moved a little as training moves them."""
    def make():
        net = nets.StaticNet(VECTORS, Encoder(tokenizer_json).special.values())
        with torch.no_grad():
            net.embedding.weight.add_(0.05 * torch.randn_like(net.embedding.weight))
            net.main.weight.mul_(20)            # wide logits, so that no toy label is a near tie
        return net.quantized()
    return export.to_onnx(seeded(make))


@pytest.fixture(scope="module")
def graph_a() -> bytes:
    return static_graph(TOKENIZER_JSON)


@pytest.fixture(scope="module")
def graph_b() -> bytes:
    """The toy BERT's graph, quantized as B's and C's are, so that it quantizes as it runs."""
    return export.quantize(export.to_onnx(seeded(lambda: nets.TransformerNet(toy_bert())).eval()))


def model_at(path: Path, onnx_bytes: bytes, candidate: str = "A", tokenizer_json: str = TOKENIZER_JSON) -> Path:
    return model_file.write_model(path, version=3, candidate=candidate, base="toy/base", base_revision="r1",
                                  tokenizer_json=tokenizer_json, onnx_bytes=onnx_bytes)


def chat(k: int, *texts: str) -> Item:
    """WildChat message k, by user<k>: texts, oldest first, alternating user and assistant, ending on a user turn."""
    roles = ["user" if (len(texts) - 1 - j) % 2 == 0 else "assistant" for j in range(len(texts))]
    return Item(f"wc-h{k}-0", "wildchat", "chatgpt", tuple(map(Turn, roles, texts)),
                meta={"hashed_ip": f"user{k}", "conversation_hash": f"h{k}", "country": "United States"})


def dev_chats(n: int) -> list[Item]:
    """n toy chats of many lengths: openers and follow-ups, some long enough to be cut to 160 tokens."""
    out = []
    for k in range(n):
        words = " ".join(WORDS[(k + j) % len(WORDS)] for j in range(1 + k % 9))
        if k % 10 == 3:
            out.append(chat(k, LONG, LONG, LONG))
        elif k % 3 == 0:
            out.append(chat(k, "a dog sat", "on the mat", words))
        else:
            out.append(chat(k, words))
    return out


def use_dev(monkeypatch, dev: list[Item]) -> None:
    """train.split answered with dev as the dev items, so that no pool or vote is read."""
    monkeypatch.setattr(train, "split", lambda: ([], dev, {}))


def finished_labels() -> list[Item]:
    """v3's six pools, small, with both voters' jobs finished and agreeing (test_v3_votes.finished_votes): the labels
    v3-bench and v3-pick need finished before they read anything (votes.check_finished)."""
    return finished_votes(six_pools())


# Results as bench.mjs writes them, and candidates as pick.load builds them

def result(median: float = 5.0, load: float = 400.0, memory: int = 20_000_000, *, mean: float | None = None,
           p95: float | None = None, onnx_sha256: str = "ab" * 32, matching: int = 50, **changes) -> dict:
    """A result of run_bench: bench.mjs's keys, its runtime_agreement on 50 items."""
    out = {"model_sha256": onnx_sha256, "ort_version": "1.31.1", "chrome_version": "158.0.8127.91", "throttle": 4,
           "threads": 1, "tokens": 160, "runs": 200, "warmup": 20, "graph_optimization": "basic", "load_ms": load,
           "per_message_ms": {"median": median, "mean": median if mean is None else mean,
                              "p95": median if p95 is None else p95},
           "memory_bytes": memory, "wasm_memory_bytes": 16_777_216,
           "runtime_agreement": {"n": 50, "matching": matching, "share": matching / 50, "max_abs_diff": 2e-7}}
    return out | changes


def onnx_sha(letter: str) -> str:
    return hashlib.sha256(f"onnx {letter}".encode()).hexdigest()


def measured(letter: str, *args, **kwargs) -> dict:
    """result(...) for candidate letter's payload."""
    return result(*args, onnx_sha256=onnx_sha(letter), **kwargs)


def candidate(letter: str, dev_kappa: float, size: int) -> dict:
    sha = hashlib.sha256(f"file {letter}".encode()).hexdigest()
    return {"dev_kappa": dev_kappa, "bytes": size, "sha256": sha, "onnx_sha256": onnx_sha(letter),
            "sidecar_sha256": sha, "graph_optimization": "basic", "dev_labels_sha256": DEV_LABELS,
            "bench": measured(letter)}


def three(**changes) -> dict[str, dict]:
    """A, B and C at about their real sizes; changes maps a letter to its candidate's changes."""
    sizes = {"A": 7_600_000, "B": 11_700_000, "C": 23_300_000}
    kappas = {"A": 0.60, "B": 0.70, "C": 0.75}
    return {letter: candidate(letter, kappas[letter], sizes[letter]) | changes.get(letter, {}) for letter in sizes}


# The node tests

@needs_node
def test_the_bench_node_tests_pass():
    done = subprocess.run([NODE, "--test", "--test-reporter=tap", str(REPO_ROOT / "train" / "bench")],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stdout + done.stderr
    counts = dict(re.findall(r"^# (pass|fail) (\d+)$", done.stdout, flags=re.MULTILINE))
    assert int(counts["pass"]) >= 18 and counts["fail"] == "0", done.stdout


# The inputs

def test_the_bench_inputs_are_exactly_160_tokens(tmp_path):
    path = model_at(tmp_path / "a.bin", static_graph(REVERSED_JSON), tokenizer_json=REVERSED_JSON)
    model = model_file.read_model(path)
    assert model.encoder.special["pad"] == 11
    items = [chat(0, "the cat"), chat(1, LONG, LONG, LONG), chat(2, "a dog", "the mat", "sat on"), chat(3, LONG)]
    inputs = bench.inputs_for(model, items, n=4)
    assert list(inputs) == ["tokens", *INPUTS] and inputs["tokens"] == MAX_TOKENS == 160
    for name in INPUTS:
        assert len(inputs[name]) == 4 and all(len(row) == 160 for row in inputs[name])
        assert all(type(value) is int for row in inputs[name] for value in row)
    for row, item in enumerate(items):
        encoded = model.encoder.encode(item)
        n = len(encoded.input_ids)
        assert inputs["input_ids"][row] == [*encoded.input_ids, *[11] * (160 - n)]
        assert inputs["attention_mask"][row] == [1] * n + [0] * (160 - n)
        assert inputs["token_type_ids"][row] == [*encoded.token_type_ids, *[0] * (160 - n)]
    # The long chat is cut to exactly 160 tokens by the model's input rule, and so needs no padding; a long opener is
    # cut too, to the 108 tokens a target keeps, and then padded.
    assert model.encoder.encode(items[1]).cut and inputs["attention_mask"][1] == [1] * 160
    assert model.encoder.encode(items[3]).cut and sum(inputs["attention_mask"][3]) == 112
    # Short messages alone are still padded to 160, not to the longest of them.
    short = bench.inputs_for(model, [items[0], items[2]], n=2)
    assert [len(row) for name in INPUTS for row in short[name]] == [160] * 6
    assert short["input_ids"][0][6:] == [11] * 154 and short["attention_mask"][1][10:] == [0] * 150
    # The default is the 200 messages the bench times, the first 200 items given; fewer items are refused.
    many = dev_chats(205)
    assert bench.RUNS == 200
    assert bench.inputs_for(model, many) == bench.inputs_for(model, many[:200], n=200)
    assert len(bench.inputs_for(model, many)["input_ids"]) == 200
    with pytest.raises(ValueError, match="199 dev items"):
        bench.inputs_for(model, many[:199])
    json.dumps(inputs)


# The budgets

def test_meets_gates_the_median_load_and_memory():
    # 120 ms per message since 2026-12-03 (the user, after the pick; design: Speed budgets for the extension).
    assert bench.BUDGET == {"per_message_ms": 120.0, "load_ms": 1000.0, "memory_bytes": 60_000_000}
    assert (bench.RUNS, bench.WARMUP, bench.THROTTLE) == (200, 20, 4)
    every = {"per_message_ms": True, "load_ms": True, "memory_bytes": True}
    assert bench.meets(result()) == every
    assert bench.meets(result(120.0, 1000.0, 60_000_000)) == every          # each budget is a most, met at the limit
    # The median is what is gated: a slow tail or mean with a median under 120 ms meets the budget.
    assert bench.meets(result(119.9, mean=125.0, p95=160.0)) == every
    assert bench.meets(result(120.01, mean=10.0, p95=10.0)) == every | {"per_message_ms": False}
    assert bench.meets(result(load=1000.5)) == every | {"load_ms": False}
    assert bench.meets(result(memory=60_000_001)) == every | {"memory_bytes": False}
    assert bench.meets(result(125.0, 1500.0, 70_000_000)) == dict.fromkeys(every, False)


# The pick

def test_the_pick_drops_slow_candidates_then_takes_the_smallest_within_0_02():
    assert pick.MARGIN == 0.02
    # C has the best dev kappa but is slow: dropped, and B, the best of the rest, is picked (A is 0.10 below it).
    slow_c = three(C={"bench": measured("C", 125.0)})
    chosen = pick.pick(slow_c, DEV_LABELS)
    assert chosen["pick"] == "B"
    assert chosen["best"] == {"candidate": "B", "dev_kappa": 0.70}
    assert chosen["dropped"] == {"C": "median 125.00 ms per message, over the 120 ms budget"}
    assert list(chosen["table"]) == ["A", "B", "C"]
    assert chosen["table"]["C"]["dropped"] and not chosen["table"]["B"]["dropped"]
    assert [chosen["table"][letter]["picked"] for letter in "ABC"] == [False, True, False]
    assert [chosen["table"][letter]["within_margin"] for letter in "ABC"] == [False, True, False]
    assert chosen["table"]["B"]["dev_kappa"] == 0.70 and chosen["table"]["B"]["bytes"] == 11_700_000
    assert chosen["table"]["B"]["meets"] == {"per_message_ms": True, "load_ms": True, "memory_bytes": True}
    assert chosen["table"]["C"]["per_message_ms"]["median"] == 125.0
    # A within 0.02 of B: A, the smallest file, is picked; B stays the best.
    slow_c["A"]["dev_kappa"] = 0.685
    chosen = pick.pick(slow_c, DEV_LABELS)
    assert (chosen["pick"], chosen["best"]["candidate"]) == ("A", "B")
    assert [chosen["table"][letter]["within_margin"] for letter in "ABC"] == [True, True, False]
    # The margin holds its limit: 0.58 is within 0.02 of 0.60, though 0.60 - 0.58 is 0.020000000000000018 in floats.
    near = three(B={"dev_kappa": 0.60}, C={"dev_kappa": 0.55})
    for kappa, picked in ((0.58, "A"), (0.5799, "B")):
        near["A"]["dev_kappa"] = kappa
        assert pick.pick(near, DEV_LABELS)["pick"] == picked, kappa
    # With all three within the margin, the smallest file wins whatever its letter.
    shuffled = three(A={"bytes": 30_000_000, "dev_kappa": 0.74}, B={"dev_kappa": 0.75}, C={"bytes": 5_000_000})
    assert pick.pick(shuffled, DEV_LABELS)["pick"] == "C"
    # Every budget drops: the load and the memory too.
    each = three(A={"bench": measured("A", load=1200.0)}, B={"bench": measured("B", memory=61_000_000)})
    chosen = pick.pick(each, DEV_LABELS)
    assert chosen["pick"] == "C"
    assert chosen["dropped"] == {"A": "load 1,200 ms, over the 1,000 ms budget",
                                 "B": "memory 61,000,000 bytes, over the 60,000,000-byte budget"}
    # All slow: no pick and no best, every candidate dropped.
    slow = three(**{letter: {"bench": measured(letter, 121.0, 1001.0)} for letter in "ABC"})
    chosen = pick.pick(slow, DEV_LABELS)
    assert (chosen["pick"], chosen["best"]) == (None, None)
    assert chosen["dropped"]["A"] == ("median 121.00 ms per message, over the 120 ms budget; "
                                      "load 1,001 ms, over the 1,000 ms budget")
    assert set(chosen["dropped"]) == {"A", "B", "C"}
    assert not any(row["picked"] or row["within_margin"] for row in chosen["table"].values())


def test_pick_records_a_dropped_candidate_better_by_more_than_0_02(capsys, graph_a):
    # C is the best but slow, so dropped; B, the best of the rest, is the pick, and C beats it on dev by 0.05. The
    # design picks under the speed budgets, and the controller's ruling stops Run 3 before v3-eval for the user then.
    slow_c = pick.pick(three(C={"bench": measured("C", 125.0)}), DEV_LABELS)
    assert slow_c["pick"] == "B"
    assert slow_c.get("dropped_better") == [{"candidate": "C", "dev_kappa_main": 0.75, "by": pytest.approx(0.05),
                                             "reasons": ["median 125.00 ms per message, over the 120 ms budget"]}]
    # More than 0.02, read as decimals as the margin is: 0.72 against 0.70 is not more, 0.7201 is.
    for kappa, listed in ((0.72, []), (0.7201, ["C"])):
        found = pick.pick(three(C={"dev_kappa": kappa, "bench": measured("C", 125.0)}), DEV_LABELS)["dropped_better"]
        assert [entry["candidate"] for entry in found] == listed, kappa
    # Every reason it was dropped, not only the speed.
    (both,) = pick.pick(three(C={"bench": measured("C", 130.0, matching=49)}), DEV_LABELS)["dropped_better"]
    assert both["reasons"] == ["median 130.00 ms per message, over the 120 ms budget",
                               "browser labels differ from the evaluated ones"]
    # A dropped candidate below the pick, none dropped, or no pick at all: an empty list, always there.
    assert pick.pick(three(A={"bench": measured("A", 125.0)}), DEV_LABELS)["dropped_better"] == []
    assert pick.pick(three(), DEV_LABELS)["dropped_better"] == []
    all_slow = three(**{letter: {"bench": measured(letter, 121.0)} for letter in "ABC"})
    assert pick.pick(all_slow, DEV_LABELS)["dropped_better"] == []
    # v3-pick prints one line per such candidate, before the path it wrote, and pick.json records them.
    finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.60, "B": 0.70, "C": 0.75})
    bench.write({letter: result(125.0 if letter == "C" else 4.2, onnx_sha256=model.header["onnx"]["sha256"])
                 for letter, model in models.items()})
    assert cli.main(["v3-pick"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-3:-1] == ["Pick: B, the smallest file within 0.02 of the best (dev kappa 0.700).",
                          "C beats the pick, B, by 0.05000 on dev (0.75000 against 0.70000) but was dropped: median "
                          "125.00 ms per message, over the 120 ms budget. Stop before v3-eval and ask the user."]
    written = json.loads((store.reports_dir() / "v3" / "pick.json").read_text(encoding="utf-8"))
    assert written["dropped_better"] == slow_c["dropped_better"]


def test_run_3s_measurements_pick_b_under_the_120_ms_budget():
    # The user's case (2026-12-03): Run 3's numbers (reports/v3/pick.json at 29de2d2), its file sizes too. Under the
    # 20 ms budget only A qualified. At 120 ms B qualifies and is picked; C is still dropped, on its speed and its
    # memory, and since it beats B by more than the margin, the pick still names it.
    run_3 = three(A={"dev_kappa": 0.71533, "bytes": 8_470_455, "bench": measured("A", 0.47, 422.0, 37_743_571)},
                  B={"dev_kappa": 0.76949, "bytes": 11_734_125, "bench": measured("B", 92.45, 606.0, 45_184_519)},
                  C={"dev_kappa": 0.79718, "bytes": 23_269_339, "bench": measured("C", 288.03, 867.0, 82_546_935)})
    chosen = pick.pick(run_3, DEV_LABELS)
    assert chosen["pick"] == "B"
    assert chosen["best"] == {"candidate": "B", "dev_kappa": 0.76949}
    assert chosen["dropped"] == {"C": "median 288.03 ms per message, over the 120 ms budget; memory 82,546,935 bytes, "
                                      "over the 60,000,000-byte budget"}
    assert [chosen["table"][letter]["dropped"] for letter in "ABC"] == [False, False, True]
    assert chosen["table"]["C"]["meets"] == {"per_message_ms": False, "load_ms": True, "memory_bytes": False}
    # A is 0.05416 below B, outside the margin, so B is picked although A's file is smaller.
    assert [chosen["table"][letter]["within_margin"] for letter in "ABC"] == [False, True, False]
    assert chosen["dropped_better"] == [{"candidate": "C", "dev_kappa_main": 0.79718, "by": pytest.approx(0.02769),
                                         "reasons": ["median 288.03 ms per message, over the 120 ms budget",
                                                     "memory 82,546,935 bytes, over the 60,000,000-byte budget"]}]


def test_the_pick_drops_a_candidate_whose_browser_labels_differ_from_pythons():
    # C is the best and fast, but one of its 50 browser labels is not Python's: dropped, and B is picked.
    differ = three(C={"bench": measured("C", matching=49)})
    chosen = pick.pick(differ, DEV_LABELS)
    assert chosen["dropped"] == {"C": "browser labels differ from the evaluated ones"}
    assert chosen["pick"] == "B"
    assert chosen["table"]["C"]["runtime_agreement"]["matching"] == 49
    # Slow and differing: both reasons.
    both = three(C={"bench": measured("C", 130.0, matching=0)})
    assert pick.pick(both, DEV_LABELS)["dropped"]["C"] == ("median 130.00 ms per message, over the 120 ms budget; "
                                               "browser labels differ from the evaluated ones")


def test_the_pick_refuses_a_bench_result_for_other_bytes():
    assert pick.pick(three(), DEV_LABELS)["pick"] == "C"
    # The bench measured other ONNX bytes than the file's payload.
    other_bench = three()
    other_bench["B"]["bench"]["model_sha256"] = "cd" * 32
    with pytest.raises(ValueError, match="candidate B: bench.json measured ONNX bytes with sha256 cdcd"):
        pick.pick(other_bench, DEV_LABELS)
    # The file is not the one its record (the dev kappa's) describes.
    other_file = three()
    other_file["A"]["sha256"] = "ef" * 32
    with pytest.raises(ValueError, match="candidate A: the file's sha256 efef.* is not its record's"):
        pick.pick(other_file, DEV_LABELS)
    # No bench result at all, or one without the runtime agreement.
    unmeasured = three(C={"bench": None})
    with pytest.raises(ValueError, match="candidate C has no result in bench.json"):
        pick.pick(unmeasured, DEV_LABELS)
    no_agreement = three()
    del no_agreement["A"]["bench"]["runtime_agreement"]
    with pytest.raises(ValueError, match="candidate A: its bench result has no runtime_agreement"):
        pick.pick(no_agreement, DEV_LABELS)


@pytest.mark.parametrize("change, named", [
    ({"throttle": 1}, "throttle"), ({"threads": 4}, "threads"), ({"tokens": 128}, "tokens"), ({"runs": 100}, "runs"),
    ({"graph_optimization": "all"}, "graph_optimization"),
    ({"runtime_agreement": {"n": 40, "matching": 40, "share": 1.0, "max_abs_diff": 0.0}}, "runtime_agreement.n"),
])
def test_the_pick_refuses_a_bench_result_measured_otherwise(change, named):
    measured = three()
    measured["B"]["bench"] |= change
    with pytest.raises(ValueError, match=f"candidate B: its bench result was not measured as the design asks: {named}"):
        pick.pick(measured, DEV_LABELS)


def test_the_pick_refuses_a_record_whose_dev_scores_ran_at_another_graph_optimization(capsys, graph_a):
    # The record names the level whose session gave its dev scores; the browser runs onnxruntime-web at basic.
    assert bench.GRAPH_OPTIMIZATION == "basic" and pick.pick(three(), DEV_LABELS)["pick"] == "C"
    with pytest.raises(ValueError, match="candidate B: its record does not name the graph optimization its dev scores "
                                         "ran at"):
        pick.pick(three(B={"graph_optimization": None}), DEV_LABELS)
    for level in ("all", "extended", "disabled"):
        with pytest.raises(ValueError, match=f"candidate B: its record's dev scores ran at graph optimization "
                                             f"'{level}', not 'basic'"):
            pick.pick(three(B={"graph_optimization": level}), DEV_LABELS)
    # v3-pick on a record written before records named it: refused, nothing picked.
    finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.6, "B": 0.7, "C": 0.75})
    bench.write({letter: result(onnx_sha256=model.header["onnx"]["sha256"]) for letter, model in models.items()})
    record = store.data_dir() / "models" / "v3-candidate-A.json"
    record.write_text(json.dumps({key: value for key, value in json.loads(record.read_text()).items()
                                  if key != "graph_optimization"}), encoding="utf-8")
    assert cli.main(["v3-pick"]) == 1
    assert "candidate A: its record does not name the graph optimization" in capsys.readouterr().err
    assert not (store.reports_dir() / "v3" / "pick.json").exists()


def test_the_picks_refusals_say_to_delete_the_file_and_its_record_then_train_again():
    # Only a new training fixes these, and v3-train refuses while the candidate's file exists: the refusal says which
    # two files to delete first.
    folder = store.data_dir() / "models"
    remedy = (f"delete the never-used file and its record, {folder / 'v3-candidate-B.bin'} and "
              f"{folder / 'v3-candidate-B.json'}, then train B again: v3-train refuses while a candidate's file exists")
    for changes, start in (({"sha256": "ef" * 32}, "candidate B: the file's sha256 efef"),
                           ({"graph_optimization": None}, "candidate B: its record does not name the graph "
                                                          "optimization"),
                           ({"graph_optimization": "all"}, "candidate B: its record's dev scores ran at graph "
                                                           "optimization 'all'")):
        with pytest.raises(ValueError) as refused:
            pick.pick(three(B=changes), DEV_LABELS)
        message = str(refused.value)
        assert message.startswith(start) and message.endswith(f": {remedy}"), message


def test_pick_refuses_records_whose_dev_labels_differ():
    # Each record names the dev labels its kappa was scored against. A, B and C must name the same ones, and they must
    # be the dev labels as they are now, or the pick would rank kappas that describe different labels.
    assert pick.pick(three(), DEV_LABELS)["pick"] == "C"
    other = hashlib.sha256(b"other dev labels").hexdigest()
    folder = store.data_dir() / "models"
    with pytest.raises(ValueError) as refused:
        pick.pick(three(B={"dev_labels_sha256": other}), DEV_LABELS)
    assert str(refused.value) == (
        f"the dev labels as they are now (sha256 {DEV_LABELS}) are not the ones B was scored against (B's record names "
        f"{other}), so the dev kappas would describe different labels: delete the never-used file and its record, "
        f"{folder / 'v3-candidate-B.bin'} and {folder / 'v3-candidate-B.json'}, then train B again: v3-train refuses "
        "while a candidate's file exists")
    # A record written before records named their dev labels is refused the same way.
    with pytest.raises(ValueError, match="are not the ones C was scored against \\(C's record names none\\)"):
        pick.pick(three(C={"dev_labels_sha256": None}), DEV_LABELS)
    # The three agree with each other, but the labels changed since: each is named, to be trained again.
    with pytest.raises(ValueError) as refused:
        pick.pick(three(), other)
    message = str(refused.value)
    assert (f"are not the ones A, B and C were scored against (A's record names {DEV_LABELS}; B's record names "
            f"{DEV_LABELS}; C's record names {DEV_LABELS})") in message and "then train A, B and C again" in message
    # The labels now are a sha256: none would match a record that names none.
    with pytest.raises(ValueError, match="not a sha256"):
        pick.pick(three(**{letter: {"dev_labels_sha256": None} for letter in "ABC"}), None)


def test_pick_refuses_when_the_dev_labels_changed_since_training(capsys, graph_a):
    items = finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.6, "B": 0.7, "C": 0.75})
    bench.write({letter: result(onnx_sha256=model.header["onnx"]["sha256"]) for letter, model in models.items()})
    trained = votes.dev_labels_sha256()
    picked = store.reports_dir() / "v3" / "pick.json"
    assert cli.main(["v3-pick"]) == 0
    # pick.json names the dev labels the pick was made on.
    assert json.loads(picked.read_text(encoding="utf-8")).get("dev_labels_sha256") == trained
    by_id = {item.item_id: item for item in items}

    def answer_again(where, label):
        """Both voters answer every paste whose messages are where says again, a whole second try with label: they
        still agree, so no message needs the decider, but those messages' votes change."""
        for voter in ("deepseek", "haiku"):
            name = votes.VOTE_JOBS[voter]
            for paste in jobs.read_job(name)["pastes"]:
                if all(where(by_id[item_id]) for item_id in paste["item_ids"]):
                    text = reply(paste, dict.fromkeys(paste["item_ids"], label))
                    log_try(jobs.jobs_root() / name, paste["id"], 2, text, True, votes.MODELS[voter][1])

    def in_dev(item):
        return item.meta["pool"] in pools.TRAIN_POOLS and pools.is_dev(item)

    # Test and training messages' votes change: the dev labels stand, and so does the pick.
    answer_again(lambda item: not in_dev(item), ("navigational", True))
    assert votes.dev_labels_sha256() == trained
    picked.unlink()
    assert cli.main(["v3-pick"]) == 0
    # A dev message's votes change after A, B and C were trained: refused, naming them and both digests.
    answer_again(in_dev, ("social_other", False))
    now = votes.dev_labels_sha256()
    assert now != trained
    picked.unlink()
    capsys.readouterr()
    assert cli.main(["v3-pick"]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"the dev labels as they are now (sha256 {now}) are not the ones A, B and C were scored "
                          f"against (A's record names {trained}; B's record names {trained}; C's record names "
                          f"{trained}), so the dev kappas would describe different labels: delete the never-used ")
    assert not picked.exists()


def test_the_pick_refuses_a_candidate_without_a_dev_kappa():
    for kappa in (None, "0.7", True, float("nan")):
        with pytest.raises(ValueError, match="candidate B: dev kappa"):
            pick.pick(three(B={"dev_kappa": kappa}), DEV_LABELS)
    assert pick.pick(three(C={"dev_kappa": np.float64(0.71)}), DEV_LABELS)["pick"] == "B"     # a numpy number counts
    with pytest.raises(ValueError, match="no candidate"):
        pick.pick({}, DEV_LABELS)


# run_bench, with bench.mjs answered by a fake

class FakeBench:
    """subprocess.run as bench.mjs: reads the model and inputs files it is given and writes a result to --out. The
    agreement items run through onnxruntime here, one per run and unpadded, as the page runs them; edit(result) may
    change the result before it is written."""

    def __init__(self, monkeypatch, edit=None, returncode: int = 0, stderr: str = ""):
        self.edit, self.returncode, self.stderr = edit, returncode, stderr
        self.calls, self.inputs, self.models, self.paths = [], [], [], []
        monkeypatch.setattr(bench.subprocess, "run", self)

    def __call__(self, args, **kwargs):
        self.calls.append((list(args), kwargs))
        flags = dict(zip(args[2::2], args[3::2]))
        self.paths.append(Path(flags["--model"]))
        model_bytes = Path(flags["--model"]).read_bytes()
        inputs = json.loads(Path(flags["--inputs"]).read_text(encoding="utf-8"))
        self.models.append(model_bytes)
        self.inputs.append(inputs)
        common = {"model_sha256": hashlib.sha256(model_bytes).hexdigest(), "ort_version": "1.31.1",
                  "chrome_version": "158.0.8127.91", "throttle": int(flags["--throttle"])}
        if "--self-check" in args:
            out = common | {"memory_bytes": 33_562_402,
                            "self_check": {"allocated_bytes": 33_554_432, "required_bytes": 30_000_000, "passed": True}}
        else:
            # At basic graph optimization, as the page runs onnxruntime-web.
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            session = ort.InferenceSession(model_bytes, options, providers=["CPUExecutionProvider"])
            outputs = []
            for row in inputs["agreement"]:
                feeds = {name: np.array([row[name]], dtype=np.int64) for name in INPUTS}
                main, commercial = session.run(list(OUTPUTS), feeds)
                outputs.append({"main": model_file._softmax(main[0]).tolist(),
                                "commercial": model_file._softmax(commercial[0]).tolist()})
            out = common | {"threads": 1, "tokens": len(inputs["input_ids"][0]), "runs": int(flags["--runs"]),
                            "graph_optimization": "basic",
                            "warmup": int(flags["--warmup"]), "load_ms": 480.0,
                            "per_message_ms": {"median": 2.1, "mean": 2.2, "p95": 3.0}, "memory_bytes": 18_879_591,
                            "wasm_memory_bytes": 16_777_216, "outputs": outputs}
        if self.edit:
            out = self.edit(out)
        Path(flags["--out"]).write_text(json.dumps(out), encoding="utf-8")
        return subprocess.CompletedProcess(args, self.returncode, stdout="", stderr=self.stderr)


def test_run_bench_runs_the_files_payload_and_refuses_a_result_for_other_bytes(tmp_path, monkeypatch, graph_a):
    path = model_at(tmp_path / "v3-candidate-A.bin", graph_a)
    model = model_file.read_model(path)
    use_dev(monkeypatch, dev_chats(260))
    fake = FakeBench(monkeypatch)
    got = bench.run_bench(path, node="/opt/node")
    (args, kwargs), = fake.calls
    assert args[:2] == ["/opt/node", str(REPO_ROOT / "train" / "bench" / "bench.mjs")]
    flags = dict(zip(args[2::2], args[3::2]))
    assert (flags["--runs"], flags["--warmup"], flags["--throttle"]) == ("200", "20", "4")
    assert "--self-check" not in args and kwargs.get("timeout")
    # The payload alone goes to the browser, written to a scratch .onnx file that is gone afterwards.
    assert fake.models == [model.onnx_bytes] and fake.paths[0].suffix == ".onnx" and not fake.paths[0].exists()
    assert got["model_sha256"] == model.header["onnx"]["sha256"]
    assert "outputs" not in got and got["runtime_agreement"]["n"] == 50
    # The timed inputs: 200 dev items of exactly 160 tokens.
    assert fake.inputs[0]["tokens"] == 160 and len(fake.inputs[0]["input_ids"]) == 200
    # A result for other bytes, or measured otherwise than asked, is refused.
    for edit, message in ((lambda out: out | {"model_sha256": "cd" * 32}, "measured ONNX bytes with sha256 cdcd"),
                          (lambda out: out | {"threads": 4}, "threads 4"),
                          (lambda out: out | {"throttle": 1}, "throttle 1"),
                          (lambda out: out | {"tokens": 128}, "tokens 128"),
                          (lambda out: out | {"runs": 199}, "runs 199"),
                          (lambda out: out | {"graph_optimization": "all"}, "graph_optimization all")):
        FakeBench(monkeypatch, edit)
        with pytest.raises(ValueError, match=message):
            bench.run_bench(path)
    # bench.mjs failing, or running too long, is one ValueError with what it said.
    FakeBench(monkeypatch, returncode=1, stderr="some warning\nbench.mjs: the page is not cross-origin isolated\n")
    with pytest.raises(ValueError, match="bench.mjs failed .exit 1.: bench.mjs: the page is not cross-origin isolated"):
        bench.run_bench(path)

    def too_long(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])

    monkeypatch.setattr(bench.subprocess, "run", too_long)
    with pytest.raises(ValueError, match="bench.mjs ran for more than"):
        bench.run_bench(path)
    # Too few dev items to time 200 messages and check 50 others.
    use_dev(monkeypatch, dev_chats(249))
    FakeBench(monkeypatch)
    with pytest.raises(ValueError, match="249 dev items; the bench needs 250: 200 to time and 50 for the runtime"):
        bench.run_bench(path)


def test_run_bench_self_check_runs_the_buffer_check_and_needs_it_passed(tmp_path, monkeypatch, graph_a):
    path = model_at(tmp_path / "a.bin", graph_a)
    use_dev(monkeypatch, dev_chats(260))
    fake = FakeBench(monkeypatch)
    got = bench.run_bench(path, self_check=True)
    (args, _), = fake.calls
    assert args[-1] == "--self-check"
    assert got["self_check"]["passed"] and "runtime_agreement" not in got
    FakeBench(monkeypatch, edit=lambda out: out | {"model_sha256": "cd" * 32})
    with pytest.raises(ValueError, match="measured ONNX bytes"):
        bench.run_bench(path, self_check=True)
    FakeBench(monkeypatch, edit=lambda out: out | {"memory_bytes": 1_000,
                                                   "self_check": out["self_check"] | {"passed": False}})
    with pytest.raises(ValueError, match="the self-check failed"):
        bench.run_bench(path, self_check=True)


@pytest.mark.parametrize("letter", ["A", "B"])
def test_run_bench_compares_the_browsers_labels_with_pythons_on_50_fixed_dev_items(tmp_path, monkeypatch, graph_a,
                                                                                  graph_b, letter):
    path = model_at(tmp_path / "m.bin", graph_a if letter == "A" else graph_b, letter)
    model = model_file.read_model(path)
    assert model.quantizes_at_run_time == (letter == "B")
    dev = dev_chats(260)
    use_dev(monkeypatch, dev)
    fake = FakeBench(monkeypatch)
    timed, checked = [], []
    inputs_for, one_by_one = bench.inputs_for, bench._one_by_one
    monkeypatch.setattr(bench, "inputs_for", lambda model, items, n=bench.RUNS: (timed.append(items),
                                                                                inputs_for(model, items, n))[1])
    monkeypatch.setattr(bench, "_one_by_one", lambda model, items: (checked.append(items), one_by_one(model, items))[1])
    got = bench.run_bench(path)
    assert bench.AGREEMENT == 50
    # 200 dev items timed and 50 others checked, so that a page running the timed messages in their place would show.
    assert (len(timed[0]), len(checked[0])) == (200, 50)
    assert not {item.item_id for item in timed[0]} & {item.item_id for item in checked[0]}
    # The page got 50 dev items, each alone and unpadded: encode's ids with a mask of ones.
    rows = fake.inputs[0]["agreement"]
    encodings = {tuple(model.encoder.encode(item).input_ids): item for item in dev}
    assert len(rows) == 50 and all(set(row) == set(INPUTS) for row in rows)
    for row in rows:
        encoded = model.encoder.encode(encodings[tuple(row["input_ids"])])
        assert row["token_type_ids"] == list(encoded.token_type_ids)
        assert row["attention_mask"] == [1] * len(row["input_ids"])
        assert len(row["input_ids"]) <= 160
    assert any(len(row["input_ids"]) == 160 for row in rows) and any(len(row["input_ids"]) < 20 for row in rows)
    # Fixed: the same 50 on every run.
    bench.run_bench(path)
    assert fake.inputs[1]["agreement"] == rows
    # Probabilities equal to predict's, one message per run: every label matches and nothing differs.
    assert got["runtime_agreement"] == {"n": 50, "matching": 50, "share": 1.0, "max_abs_diff": 0.0}

    # One item's flag turned over and another's main label moved: two of the 50 differ.
    def two_differ(out):
        outputs = [dict(entry) for entry in out["outputs"]]
        outputs[3]["commercial"] = outputs[3]["commercial"][::-1]
        outputs[7]["main"] = outputs[7]["main"][1:] + outputs[7]["main"][:1]
        return out | {"outputs": outputs}

    FakeBench(monkeypatch, two_differ)
    agreement = bench.run_bench(path)["runtime_agreement"]
    assert (agreement["n"], agreement["matching"], agreement["share"]) == (50, 48, 0.96)
    assert agreement["max_abs_diff"] > 0
    # A probability off by a little, label unchanged: counted in the largest difference only.
    nudged = lambda out: out | {"outputs": [out["outputs"][0] | {"main": [p + 1e-6 for p in out["outputs"][0]["main"]]},
                                            *out["outputs"][1:]]}
    FakeBench(monkeypatch, nudged)
    agreement = bench.run_bench(path)["runtime_agreement"]
    assert agreement["matching"] == 50 and agreement["max_abs_diff"] == pytest.approx(1e-6, rel=1e-6)
    # Outputs for another number of items, or of other widths, are refused.
    FakeBench(monkeypatch, lambda out: out | {"outputs": out["outputs"][:49]})
    with pytest.raises(ValueError, match="49 outputs for the 50 agreement items"):
        bench.run_bench(path)
    FakeBench(monkeypatch, lambda out: out | {"outputs": [out["outputs"][0] | {"commercial": [1.0]},
                                                          *out["outputs"][1:]]})
    with pytest.raises(ValueError, match="probabilities"):
        bench.run_bench(path)


@pytest.mark.parametrize("head, value", [("main", None), ("commercial", float("nan"))])
def test_run_bench_refuses_a_browser_probability_that_is_not_finite(tmp_path, monkeypatch, graph_a, head, value):
    path = model_at(tmp_path / "v3-candidate-A.bin", graph_a)
    use_dev(monkeypatch, dev_chats(260))
    predicted, predict = [], model_file.ModelFile.predict

    def counting(self, items, batch_size=64):
        predicted.append(len(items))
        return predict(self, items, batch_size)

    monkeypatch.setattr(model_file.ModelFile, "predict", counting)

    # The fifth agreement item's first probability: a NaN that JSON.stringify wrote as null, or one json read as NaN.
    def not_finite(out):
        outputs = [dict(entry) for entry in out["outputs"]]
        outputs[4][head] = [value, *outputs[4][head][1:]]
        return out | {"outputs": outputs}

    FakeBench(monkeypatch, not_finite)
    with pytest.raises(ValueError, match=f"candidate A: bench.mjs gave {head} probabilities that are not all finite "
                                         "numbers for agreement item 5 of 50"):
        bench.run_bench(path)
    assert predicted == []          # refused before any agreement is computed


# bench.json

def test_write_records_each_candidates_result_and_the_budgets_it_meets():
    results = {"B": result(125.0), "A": result()}
    path = bench.write(results)
    assert path == store.reports_dir() / "v3" / "bench.json"
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["budget"] == bench.BUDGET
    assert (written["throttle"], written["runs"], written["warmup"], written["agreement_items"]) == (4, 200, 20, 50)
    assert list(written["candidates"]) == ["A", "B"]
    assert written["candidates"]["B"] == results["B"] | {"meets": bench.meets(results["B"])}
    assert written["candidates"]["B"]["meets"]["per_message_ms"] is False


# The commands

def write_candidate_files(graph: bytes, kappas: dict[str, float]) -> dict[str, model_file.ModelFile]:
    """Toy candidate files in data/models/ with records as train.run writes them (the keys pick reads), each scored
    against the dev labels as they are (votes.dev_labels_sha256), so the pools must be frozen first."""
    models = {}
    for letter, kappa in kappas.items():
        path = store.data_dir() / "models" / f"v3-candidate-{letter}.bin"
        # Each letter's file is a little different: its base revision.
        model_file.write_model(path, version=3, candidate=letter, base="toy/base", base_revision=f"r{letter}",
                               tokenizer_json=TOKENIZER_JSON, onnx_bytes=graph)
        model = models[letter] = model_file.read_model(path)
        record = {"candidate": letter, "sha256": model.sha256, "onnx_sha256": model.header["onnx"]["sha256"],
                  "bytes": model.size, "dev": {"n": 100, "kappa_main": kappa},
                  "dev_labels_sha256": votes.dev_labels_sha256(), "graph_optimization": "basic"}
        path.with_suffix(".json").write_text(json.dumps(record), encoding="utf-8")
    return models


def test_v3_bench_measures_each_candidate_and_writes_bench_json(monkeypatch, capsys, graph_a):
    finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.6, "B": 0.7, "C": 0.75})
    asked = []

    def fake_run_bench(path, *, self_check=False, node="node"):
        asked.append((Path(path), self_check))
        letter = Path(path).stem[-1]
        median = {"A": 0.31, "B": 4.2, "C": 125.0}[letter]
        return result(median, mean=median + 0.02, p95=median + 0.1, onnx_sha256=models[letter].header["onnx"]["sha256"])

    monkeypatch.setattr(bench, "run_bench", fake_run_bench)
    assert cli.main(["v3-bench"]) == 0
    folder = store.data_dir() / "models"
    assert asked == [(folder / f"v3-candidate-{letter}.bin", False) for letter in "ABC"]
    out = capsys.readouterr().out.splitlines()
    assert out[0] == ("In Chrome 158.0.8127.91 with the CPU throttled 4 times, one thread, 160 tokens a message, "
                      "200 timed runs after 20 warm-up runs:")
    assert out[1] == ("  A: median 0.31 ms per message (mean 0.33, p95 0.41), load 400 ms, memory 20,000,000 bytes; "
                      "meets every budget. Browser labels match Python's on 50 of 50 dev items, largest probability "
                      "difference 2e-07.")
    assert out[3].startswith("  C: median 125.00 ms per message") and "over the per-message budget (120 ms)" in out[3]
    written = json.loads((store.reports_dir() / "v3" / "bench.json").read_text(encoding="utf-8"))
    assert list(written["candidates"]) == ["A", "B", "C"]
    assert out[-1] == f"Wrote {store.reports_dir() / 'v3' / 'bench.json'}."
    # --candidates measures only those named; a letter with no file, or another letter, is one line and exit 1.
    asked.clear()
    assert cli.main(["v3-bench", "--candidates", "C,A"]) == 0
    assert [path.stem for path, _ in asked] == ["v3-candidate-C", "v3-candidate-A"]
    capsys.readouterr()
    (folder / "v3-candidate-B.bin").unlink()
    for value, message in (("A,B", "v3-candidate-B.bin does not exist"), ("A,D", "--candidates takes"),
                           ("A,A", "--candidates takes"), ("", "--candidates takes")):
        assert cli.main(["v3-bench", "--candidates", value]) == 1
        assert message in capsys.readouterr().err
    # A missing file is trained, not left out: the pick needs all three.
    assert cli.main(["v3-bench"]) == 1
    err = capsys.readouterr().err
    assert "v3-candidate-B.bin does not exist: train it (v3-train), since v3-pick needs all three candidates" in err
    assert "leave it out" not in err


def test_v3_bench_self_check_prints_the_rise_and_writes_nothing(monkeypatch, capsys, graph_a):
    finished_labels()
    write_candidate_files(graph_a, {"A": 0.6, "B": 0.7})
    asked = []

    def fake_run_bench(path, *, self_check=False, node="node"):
        asked.append((Path(path).name, self_check))
        return {"model_sha256": "ab" * 32, "ort_version": "1.31.1", "chrome_version": "158.0.8127.91", "throttle": 4,
                "memory_bytes": 33_562_402,
                "self_check": {"allocated_bytes": 33_554_432, "required_bytes": 30_000_000, "passed": True}}

    monkeypatch.setattr(bench, "run_bench", fake_run_bench)
    assert cli.main(["v3-bench", "--self-check", "--candidates", "B"]) == 0
    assert asked == [("v3-candidate-B.bin", True)]
    assert capsys.readouterr().out == (
        "Self-check passed: in Chrome 158.0.8127.91 with the CPU throttled 4 times, a filled 33,554,432-byte "
        "ArrayBuffer raised the measured memory by 33,562,402 bytes (at least 30,000,000 needed).\n")
    assert not (store.reports_dir() / "v3" / "bench.json").exists()


def test_v3_pick_reads_the_files_their_records_and_bench_json_and_writes_pick_json(capsys, graph_a):
    finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.685, "B": 0.70, "C": 0.75})
    shas = {letter: model.header["onnx"]["sha256"] for letter, model in models.items()}
    bench.write({"A": result(0.31, onnx_sha256=shas["A"]), "B": result(4.2, onnx_sha256=shas["B"]),
                 "C": result(125.0, onnx_sha256=shas["C"])})
    assert cli.main(["v3-pick"]) == 0
    out = capsys.readouterr().out.splitlines()
    size = models["A"].size
    assert out[0] == ("Candidates (dev: main-label kappa with the voted labels; Chrome: median ms per message, load ms "
                      "and memory bytes):")
    assert out[1] == (f"  A: dev kappa 0.685, {size:,} bytes; 0.31 ms, 400 ms, 20,000,000 bytes; browser labels match "
                      "Python's on 50 of 50")
    assert out[4:] == ["Dropped: C (median 125.00 ms per message, over the 120 ms budget).",
                       "Best dev kappa among the rest: 0.700 (B).",
                       "Pick: A, the smallest file within 0.02 of the best (dev kappa 0.685).",
                       "C beats the pick, A, by 0.06500 on dev (0.75000 against 0.68500) but was dropped: median "
                       "125.00 ms per message, over the 120 ms budget. Stop before v3-eval and ask the user.",
                       f"Wrote {store.reports_dir() / 'v3' / 'pick.json'}."]
    written = json.loads((store.reports_dir() / "v3" / "pick.json").read_text(encoding="utf-8"))
    assert (written["pick"], written["best"], written["margin"]) == ("A", {"candidate": "B", "dev_kappa": 0.70}, 0.02)
    assert written["budget"] == bench.BUDGET and list(written["dropped"]) == ["C"]
    assert written["table"]["A"]["sha256"] == models["A"].sha256
    # A file changed after its record, or after the bench: refused, nothing picked.
    record = store.data_dir() / "models" / "v3-candidate-B.json"
    record.write_text(json.dumps(json.loads(record.read_text()) | {"sha256": "ef" * 32}), encoding="utf-8")
    assert cli.main(["v3-pick"]) == 1
    assert "candidate B: the file's sha256" in capsys.readouterr().err


def test_v3_pick_with_no_candidate_left_says_v3_stays_out(capsys, graph_a):
    finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.6, "B": 0.7, "C": 0.75})
    bench.write({letter: result(130.0, onnx_sha256=model.header["onnx"]["sha256"]) for letter, model in models.items()})
    assert cli.main(["v3-pick"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == ["Pick: none. No candidate meets the speed budgets with the labels it was evaluated on, so v3 "
                        "stays out of the extension (design: Speed budgets for the extension).",
                        f"Wrote {store.reports_dir() / 'v3' / 'pick.json'}."]
    assert json.loads((store.reports_dir() / "v3" / "pick.json").read_text(encoding="utf-8"))["pick"] is None


def test_v3_pick_needs_all_three_candidates_each_with_its_file_record_and_bench_result(capsys, graph_a):
    # The pick's letters are the ones v3-train trains.
    assert model_file.CANDIDATES == tuple(train.CANDIDATES) == ("A", "B", "C")
    finished_labels()
    assert cli.main(["v3-pick"]) == 1
    assert "bench.json does not exist: run v3-bench first" in capsys.readouterr().err
    # B's training died before it wrote anything. A and C, each complete, are not picked from: B would drop out of the
    # table, and that could change the pick.
    models = write_candidate_files(graph_a, {"A": 0.6, "C": 0.75})
    bench.write({letter: result(onnx_sha256=model.header["onnx"]["sha256"]) for letter, model in models.items()})
    assert cli.main(["v3-pick"]) == 1
    err = capsys.readouterr().err
    assert ("B lacks its file (v3-candidate-B.bin), its record (v3-candidate-B.json) and its result in bench.json"
            in err)
    assert err.count("\n") == 1 and "A lacks" not in err and "C lacks" not in err
    assert not (store.reports_dir() / "v3" / "pick.json").exists()
    # Every candidate that lacks something is named, with what it lacks: B's file without its record, and C not benched.
    models |= write_candidate_files(graph_a, {"B": 0.7})
    (store.data_dir() / "models" / "v3-candidate-B.json").unlink()
    bench.write({letter: result(onnx_sha256=models[letter].header["onnx"]["sha256"]) for letter in "AB"})
    assert cli.main(["v3-pick"]) == 1
    assert "B lacks its record (v3-candidate-B.json); C lacks its result in bench.json" in capsys.readouterr().err
    # All three with their files, records and bench results: the pick is made among them.
    write_candidate_files(graph_a, {"B": 0.7})
    bench.write({letter: result(onnx_sha256=model.header["onnx"]["sha256"]) for letter, model in models.items()})
    assert cli.main(["v3-pick"]) == 0
    written = json.loads((store.reports_dir() / "v3" / "pick.json").read_text(encoding="utf-8"))
    assert list(written["table"]) == ["A", "B", "C"] and written["pick"] == "C"


def test_bench_and_pick_refuse_once_v3_is_recorded(monkeypatch, capsys, graph_a):
    finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.6, "B": 0.7, "C": 0.75})
    bench.write({letter: result(onnx_sha256=model.header["onnx"]["sha256"]) for letter, model in models.items()})
    measured, picked = (store.reports_dir() / "v3" / name for name in ("bench.json", "pick.json"))
    assert cli.main(["v3-pick"]) == 0
    written = (measured.read_bytes(), picked.read_bytes())
    # Evaluation recorded version 3: its candidates are fixed, and so are the bench and pick records that metrics.json
    # embeds. A new bench.json or pick.json could name another candidate than metrics.json does.
    metrics = store.reports_dir() / "v3" / "metrics.json"
    metrics.write_text(json.dumps({"model": {"sha256": models["A"].sha256}}), encoding="utf-8")
    monkeypatch.setattr(bench, "run_bench", lambda *args, **kwargs: pytest.fail("benched after v3 was recorded"))
    capsys.readouterr()
    for command in (["v3-bench"], ["v3-bench", "--self-check"], ["v3-pick"]):
        assert cli.main(command) == 1
        assert capsys.readouterr().err == (
            f"{command[0]}: version 3 is recorded in {metrics} with model sha256 {models['A'].sha256}, so its bench "
            "and pick records are fixed; a new candidate is version 4's\n")
    assert (measured.read_bytes(), picked.read_bytes()) == written


def test_v3_bench_and_v3_pick_refuse_while_a_dev_paste_is_unfinished(monkeypatch, capsys, graph_a):
    items = finished_labels()
    models = write_candidate_files(graph_a, {"A": 0.6, "B": 0.7, "C": 0.75})
    bench.write({letter: result(onnx_sha256=model.header["onnx"]["sha256"]) for letter, model in models.items()})
    measured = store.reports_dir() / "v3" / "bench.json"
    before = measured.read_bytes()
    monkeypatch.setattr(bench, "run_bench", lambda *args, **kwargs: pytest.fail("benched on unfinished labels"))
    # vote-haiku's first dev paste is not sent yet: its messages have no haiku vote, so their labels may still change.
    by_id = {item.item_id: item for item in items}
    dev = next(paste for paste in jobs.read_job("vote-haiku")["pastes"]
               if all(by_id[item_id].meta["pool"] in pools.TRAIN_POOLS and pools.is_dev(by_id[item_id])
                      for item_id in paste["item_ids"]))
    drop_tries("vote-haiku", {dev["id"]})
    for command in ("v3-bench", "v3-pick"):
        assert cli.main([command]) == 1
        err = capsys.readouterr().err
        assert err.startswith(f"{command} needs finished labels: job vote-haiku has 1 paste not finished that holds "
                              f"test or dev messages ({dev['id']}): finish it with ./bin/paste v3-vote --voter haiku "
                              "--budget USD; ")
        # Its messages lack a vote, so they need the decider too, whose job is not made.
        assert "job vote-sonnet is not made, and " in err
    assert cli.main(["v3-bench", "--self-check"]) == 1
    assert "v3-bench needs finished labels" in capsys.readouterr().err
    assert measured.read_bytes() == before and not (store.reports_dir() / "v3" / "pick.json").exists()


# In Chrome

@needs_node
@pytest.mark.skipif(os.environ.get("CHATCLS_BENCH") != "1", reason="set CHATCLS_BENCH=1 to run the bench in Chrome")
@pytest.mark.parametrize("letter", ["A", "B"])
def test_the_bench_runs_a_tiny_model_in_chrome(tmp_path, monkeypatch, graph_a, graph_b, letter):
    path = model_at(tmp_path / f"v3-candidate-{letter}.bin", graph_a if letter == "A" else graph_b, letter)
    model = model_file.read_model(path)
    use_dev(monkeypatch, dev_chats(260))
    checked = bench.run_bench(path, self_check=True, node=NODE)
    assert checked["self_check"]["passed"] and checked["memory_bytes"] >= 30_000_000
    got = bench.run_bench(path, node=NODE)
    assert (got["throttle"], got["threads"], got["tokens"], got["runs"], got["warmup"]) == (4, 1, 160, 200, 20)
    assert got["graph_optimization"] == "basic"
    assert got["model_sha256"] == model.header["onnx"]["sha256"] and got["ort_version"] == "1.31.1"
    assert re.fullmatch(r"\d+\.\d+\.\d+\.\d+", got["chrome_version"])
    assert 0 < got["per_message_ms"]["median"] <= got["per_message_ms"]["p95"] and got["load_ms"] > 0
    # The measured rise covers the wasm heap, which the page checks too.
    assert got["memory_bytes"] >= got["wasm_memory_bytes"] > 0
    agreement = got["runtime_agreement"]
    assert (agreement["n"], agreement["matching"]) == (50, 50)
    # Python's session and the page both run onnxruntime at basic graph optimization (design: Basic graph
    # optimization), so the toys agree to about 1e-7. At full optimization Python fused B's 8-bit ops, and B's toy
    # was 2.5e-4 to 9e-4 apart (2026-12-02).
    assert agreement["max_abs_diff"] < 1e-5
    print(letter, json.dumps({key: got[key] for key in ("load_ms", "per_message_ms", "memory_bytes",
                                                        "wasm_memory_bytes", "runtime_agreement")}))
    if letter == "B":
        # The throttle is applied, not only reported: unthrottled, B's toy runs several times faster (A's runs are
        # too short to time apart from the timer's resolution).
        monkeypatch.setattr(bench, "THROTTLE", 1)
        unthrottled = bench.run_bench(path, node=NODE)
        assert unthrottled["throttle"] == 1
        assert got["per_message_ms"]["median"] > 2 * unthrottled["per_message_ms"]["median"]
        print("B unthrottled", json.dumps(unthrottled["per_message_ms"]))
