"""v3's speed bench (design: Speed budgets for the extension): a candidate's model file run in Chrome by
train/bench/bench.mjs, the budgets it must meet, and reports/v3/bench.json.

run_bench writes the file's ONNX payload and its inputs to a scratch folder and runs bench.mjs on them. bench.mjs opens
train/bench/page.html in the installed Chrome (headless, through Playwright), with the CPU throttled THROTTLE times
before the page loads, and the page runs onnxruntime-web on its main thread, one thread, the wasm execution provider,
at basic graph optimization (GRAPH_OPTIMIZATION, the level of model_file's sessions):

- load_ms: from InferenceSession.create on the payload's bytes to the end of the first inference, the wasm runtime's
  start included, as a fresh worker in the extension would load it;
- per_message_ms: WARMUP runs, then RUNS timed runs of session.run on one message of exactly MAX_TOKENS tokens
  (inputs_for), padded with [PAD] under mask 0 to time the worst case; the median, mean and 95th percentile;
- memory_bytes: the rise of performance.measureUserAgentSpecificMemory from before the session is created to after the
  runs, each measured after a garbage collection. The page refuses a rise smaller than its wasm heap, since Chrome's
  measurement counts a shared WebAssembly.Memory (onnxruntime-web's, on a cross-origin isolated page) but not an
  unshared one (checked in Chrome 158).

The page then runs AGREEMENT other fixed dev items one message per run, unpadded, as the extension will (design: One
message per call), and returns their probabilities. run_bench compares them with ModelFile.predict on the same items,
one per run: runtime_agreement is the number and share of the items whose main label and flag match, and the largest
absolute difference between their probabilities (the five main ones and the flag's yes). pick.pick drops a candidate
whose browser labels differ on any of them. They can differ, since the browser runs onnxruntime-web 1.31.1 and
Python onnxruntime 1.32.0. Both run at basic graph optimization: at full optimization Python fused B's and C's 8-bit
ops, which onnxruntime-web runs one by one, and their labels differed on up to 12 of 50 items (design: Basic graph
optimization).

--self-check runs no model: the page allocates a filled SELF_CHECK_BYTES buffer between the two memory measurements
instead, and fails unless the rise is at least 30,000,000 bytes.

bench.json: budget, throttle, runs, warmup and agreement_items, then candidates: per letter, run_bench's result (the
keys of train/bench/stats.mjs's RESULT_KEYS, warmup, graph_optimization, wasm_memory_bytes and runtime_agreement)
and meets.
"""

import json
import random
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

import numpy as np

from chatcls import store
from chatcls.items import Item
from chatcls.taxonomy import REPO_ROOT
from chatcls.v3.inputs import MAX_TOKENS
from chatcls.v3.labels import COMMERCIAL, MAIN_LABELS
from chatcls.v3.model_file import INPUTS, ModelFile, read_model

BUDGET = {"per_message_ms": 120.0, "load_ms": 1000.0, "memory_bytes": 60_000_000}
RUNS = 200
WARMUP = 20
THROTTLE = 4
THREADS = 1
# onnxruntime-web's name for model_file.GRAPH_OPTIMIZATION, the level the page creates its session at.
GRAPH_OPTIMIZATION = "basic"
AGREEMENT = 50          # dev items run in the browser and in Python, one message per run (pick drops on any change)
TIMEOUT_S = 900         # real-size C took about 75 s at 4 times throttling (2026-12-02); a hung browser must not hang
BENCH_MJS = REPO_ROOT / "train" / "bench" / "bench.mjs"
_YES = COMMERCIAL.index("yes")


def inputs_for(model: ModelFile, items: Sequence[Item], n: int = RUNS) -> dict:
    """The timed inputs: the first n items, each through model's encoder and then padded with [PAD] under mask 0 to
    exactly MAX_TOKENS tokens, as lists of ints by input name, with tokens (MAX_TOKENS). Encoder.encode cuts a long
    message to at most MAX_TOKENS by the model's input rule, so no row needs more. Raises ValueError for fewer than n
    items."""
    if type(n) is not int or n < 1:
        raise ValueError(f"n {n!r}: the bench times a whole number of messages from 1")
    if len(items) < n:
        raise ValueError(f"{len(items):,} dev items; the bench times {n:,} messages, one item each")
    feeds = model.encoder.batch(items[:n], pad_to=MAX_TOKENS)
    return {"tokens": MAX_TOKENS, **{name: feeds[name].tolist() for name in INPUTS}}


def _one_by_one(model: ModelFile, items: Sequence[Item]) -> list[dict]:
    """Each item's inputs alone and unpadded, as the extension runs a message: encode's ids, types and mask."""
    return [{name: feeds[name][0].tolist() for name in INPUTS}
            for feeds in (model.encoder.batch([item]) for item in items)]


def run_bench(model_path: Path, *, self_check: bool = False, node: str = "node") -> dict:
    """The bench's result for the model file at model_path (the module's docstring), with runtime_agreement; with
    self_check, the self-check's result instead. Raises ValueError when bench.mjs fails or runs past TIMEOUT_S, for a
    result whose model_sha256 is not the header's onnx.sha256 (it measured other bytes) or that was measured otherwise
    than asked (throttle, threads, tokens, runs, graph optimization), for a failed self-check, and for fewer than
    RUNS + AGREEMENT dev items."""
    from chatcls.v3 import train     # here: it loads torch and transformers, which pick and the other commands skip

    model = read_model(model_path)
    _, dev, _ = train.split()
    # The same dev items on every run, drawn with the seed of v3's other choices: RUNS to time, then AGREEMENT others,
    # so that a page that ran the timed (padded) messages in their place would show other labels.
    needed = RUNS + AGREEMENT
    if len(dev) < needed:
        raise ValueError(f"{len(dev):,} dev items; the bench needs {needed:,}: {RUNS:,} to time and {AGREEMENT:,} for "
                         "the runtime agreement")
    drawn = random.Random(train.SEED).sample(dev, needed)
    agreement_items = drawn[RUNS:]
    inputs = {**inputs_for(model, drawn[:RUNS]), "agreement": _one_by_one(model, agreement_items)}
    with tempfile.TemporaryDirectory(prefix="chatcls-bench-") as scratch:
        folder = Path(scratch)
        (folder / "model.onnx").write_bytes(model.onnx_bytes)
        (folder / "inputs.json").write_text(json.dumps(inputs), encoding="utf-8")
        args = [node, str(BENCH_MJS), "--model", str(folder / "model.onnx"), "--inputs", str(folder / "inputs.json"),
                "--runs", str(RUNS), "--warmup", str(WARMUP), "--throttle", str(THROTTLE),
                "--out", str(folder / "result.json"), *(["--self-check"] if self_check else [])]
        try:
            done = subprocess.run(args, capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired as error:
            raise ValueError(f"bench.mjs ran for more than {TIMEOUT_S} s on {model_path}, and was stopped") from error
        if done.returncode != 0:
            said = [line for line in (done.stderr or "").splitlines() if line.strip()]
            raise ValueError(f"bench.mjs failed (exit {done.returncode}): {said[-1] if said else 'it said nothing'}")
        result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    payload = model.header["onnx"]["sha256"]
    if result.get("model_sha256") != payload:
        raise ValueError(f"{model_path}: bench.mjs measured ONNX bytes with sha256 {result.get('model_sha256')}, not "
                         f"the file's payload ({payload})")
    if self_check:
        if not result.get("self_check", {}).get("passed"):
            raise ValueError(f"the self-check failed: the measured memory rose by {result.get('memory_bytes')} bytes")
        return result
    asked = {"throttle": THROTTLE, "threads": THREADS, "tokens": MAX_TOKENS, "runs": RUNS,
             "graph_optimization": GRAPH_OPTIMIZATION}
    other = [f"{key} {result.get(key)}" for key, value in asked.items() if result.get(key) != value]
    if other:
        raise ValueError(f"{model_path}: bench.mjs measured with {', '.join(other)}, not as asked "
                         f"({', '.join(f'{key} {value}' for key, value in asked.items())})")
    result["runtime_agreement"] = _agreement(model, agreement_items, result.pop("outputs", None))
    return result


def _agreement(model: ModelFile, items: Sequence[Item], outputs) -> dict:
    """How the browser's probabilities for items (outputs: per item, main and commercial) compare with predict's, one
    message per run: n, matching (main label and flag both the same), share, and max_abs_diff over the five main
    probabilities and the flag's yes. Every output is checked before any is compared: a probability that is not a
    finite number is refused, naming the candidate and the item, since argmax would take a NaN for the largest and
    max_abs_diff would pass over it (the page's JSON.stringify writes a NaN as null, which arrives here as NaN)."""
    if not isinstance(outputs, list) or len(outputs) != len(items):
        found = len(outputs) if isinstance(outputs, list) else 0
        raise ValueError(f"bench.mjs gave {found} outputs for the {len(items)} agreement items")
    browser = []
    for k, output in enumerate(outputs):
        main = np.asarray(output.get("main"), dtype=np.float64)
        commercial = np.asarray(output.get("commercial"), dtype=np.float64)
        if main.shape != (len(MAIN_LABELS),) or commercial.shape != (len(COMMERCIAL),):
            raise ValueError(f"bench.mjs gave probabilities of shapes {main.shape} and {commercial.shape}, not "
                             f"({len(MAIN_LABELS)},) and ({len(COMMERCIAL)},)")
        for head, found in (("main", main), ("commercial", commercial)):
            if not np.isfinite(found).all():
                raise ValueError(f"candidate {model.header['candidate']}: bench.mjs gave {head} probabilities that are "
                                 f"not all finite numbers for agreement item {k + 1} of {len(items)}, so the browser's "
                                 "labels cannot be compared with Python's")
        browser.append((main, commercial))
    matching, largest = 0, 0.0
    for said, (main, commercial) in zip(model.predict(items, batch_size=1), browser, strict=True):
        same = (MAIN_LABELS[int(np.argmax(main))] == said.main
                and (int(np.argmax(commercial)) == _YES) == said.commercial)
        matching += same
        largest = max(largest, float(np.abs(main - said.main_probs).max()),
                      abs(float(commercial[_YES]) - said.commercial_prob))
    return {"n": len(items), "matching": matching, "share": matching / len(items), "max_abs_diff": largest}


def meets(result: dict) -> dict[str, bool]:
    """Each budget, by BUDGET's keys: the median time per message, the load time and the memory, each at most its
    budget."""
    return {"per_message_ms": result["per_message_ms"]["median"] <= BUDGET["per_message_ms"],
            "load_ms": result["load_ms"] <= BUDGET["load_ms"],
            "memory_bytes": result["memory_bytes"] <= BUDGET["memory_bytes"]}


def write(results: dict[str, dict]) -> Path:
    """reports/v3/bench.json for results (run_bench's, by candidate letter), each with the budgets it meets; its
    path."""
    path = store.reports_dir() / "v3" / "bench.json"
    record = {"budget": BUDGET, "throttle": THROTTLE, "runs": RUNS, "warmup": WARMUP, "agreement_items": AGREEMENT,
              "candidates": {letter: {**results[letter], "meets": meets(results[letter])}
                             for letter in sorted(results)}}
    store._write_json(path, record)
    return path
