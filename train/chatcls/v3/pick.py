"""The pick, on dev only (design: Models and the bake-off): of the candidates that meet the speed budgets, the smallest
file within MARGIN of the best dev kappa.

load reads each candidate's model file (data/models/v3-candidate-<X>.bin), its record beside it (.json, train.run) and
its result in reports/v3/bench.json (bench.write), and refuses unless all three candidates have all three: one whose
training died would drop out of the table, and that can change the pick. pick drops a candidate that fails a budget
(bench.meets), or whose labels in the browser differ from Python's on any of bench.AGREEMENT dev items, since then the
evaluated numbers would not describe what the extension runs. The best is the highest dev kappa among the rest, the
first letter on a tie; the pick is the smallest file within MARGIN of it, the first letter on equal sizes; with no
candidate left, there is no pick and v3 stays out of the extension.

pick refuses (ValueError) a candidate whose bench result is for other bytes than its file's payload, whose file is not
the one its record describes (the record holds the dev kappa), whose record does not say its dev scores ran at the
browser's graph optimization (bench.GRAPH_OPTIMIZATION, basic), whose bench result has no runtime_agreement or was
measured otherwise than the design asks, or that has no dev kappa. It also refuses unless every record names the dev
labels its kappa was scored against (dev_labels_sha256, train.run's) and they are the dev labels as they are now
(votes.dev_labels_sha256, which v3-pick reads): otherwise the kappas it ranks would describe different labels.
"""

import json
import math
import re
from pathlib import Path

from chatcls import store
from chatcls.taxonomy import REPO_ROOT
from chatcls.v3 import bench
from chatcls.v3.inputs import MAX_TOKENS
from chatcls.v3.model_file import CANDIDATES, read_model

MARGIN = 0.02
# Kappas are compared as decimals: 0.60 - 0.58 is 0.020000000000000018 in floats, and is within the margin.
_SLACK = 1e-9
_KEYS = ("dev_kappa", "bytes", "sha256", "onnx_sha256", "sidecar_sha256", "graph_optimization", "dev_labels_sha256",
         "bench")
_SHA256 = re.compile("[0-9a-f]{64}")
# How the bench must have measured: the design's conditions (bench.run_bench asks for these and checks them).
_MEASURED = {"throttle": bench.THROTTLE, "threads": bench.THREADS, "tokens": MAX_TOKENS, "runs": bench.RUNS,
             "graph_optimization": bench.GRAPH_OPTIMIZATION}


def load() -> dict[str, dict]:
    """The candidates as pick takes them, by letter: dev_kappa (the record's dev.kappa_main), bytes, sha256 and
    onnx_sha256 (the file's, as read_model reads and checks it now), sidecar_sha256, graph_optimization and
    dev_labels_sha256 (the sha256 its record names, the graph optimization its dev scores ran at and the digest of the
    dev labels they were scored against, the last two None when the record names none) and bench (its result in
    bench.json). Every letter of CANDIDATES, the letters train.CANDIDATES trains.

    Raises ValueError with no bench.json, and naming each candidate that lacks its file, its record or its bench
    result, and what it lacks: the design picks among all three, and a candidate whose training died must not drop
    out of the table, since that can change the pick."""
    measured_path = store.reports_dir() / "v3" / "bench.json"
    if not measured_path.exists():
        raise ValueError(f"{_shown(measured_path)} does not exist: run v3-bench first")
    measured = json.loads(measured_path.read_text(encoding="utf-8"))["candidates"]
    folder = store.data_dir() / "models"
    paths = {letter: folder / f"v3-candidate-{letter}.bin" for letter in CANDIDATES}
    lacking = {}
    for letter, path in paths.items():
        record_path = path.with_suffix(".json")
        missing = [what for what, there in ((f"its file ({path.name})", path.exists()),
                                            (f"its record ({record_path.name})", record_path.exists()),
                                            ("its result in bench.json", letter in measured)) if not there]
        if missing:
            lacking[letter] = missing
    if lacking:
        raise ValueError(f"the pick is made among all of {_listed(CANDIDATES)} (design: Models and the bake-off), and "
                         + "; ".join(f"{letter} lacks {_listed(missing)}" for letter, missing in lacking.items())
                         + ". Train a candidate that has no file with v3-train (a file without its record is from a "
                         "training that did not finish: delete it first), then measure all three with v3-bench")
    candidates = {}
    for letter, path in paths.items():
        record = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        model = read_model(path)
        if model.header["candidate"] != letter:
            raise ValueError(f"{_shown(path)} holds candidate {model.header['candidate']}, not {letter}")
        candidates[letter] = {"dev_kappa": record["dev"]["kappa_main"], "bytes": model.size, "sha256": model.sha256,
                              "onnx_sha256": model.header["onnx"]["sha256"], "sidecar_sha256": record["sha256"],
                              "graph_optimization": record.get("graph_optimization"),
                              "dev_labels_sha256": record.get("dev_labels_sha256"), "bench": measured[letter]}
    return candidates


def _listed(names) -> str:
    """names as a sentence's list: "A", "A and B", "A, B and C"."""
    names = list(names)
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _check(letter: str, candidate: dict) -> None:
    """Refuse a candidate whose numbers may not describe its file (the module's docstring)."""
    absent = [key for key in _KEYS if key not in candidate]
    if absent:
        raise ValueError(f"candidate {letter}: missing {', '.join(absent)}")
    kappa = candidate["dev_kappa"]
    if isinstance(kappa, bool) or not isinstance(kappa, (int, float)) or not math.isfinite(kappa):
        raise ValueError(f"candidate {letter}: dev kappa {kappa!r} is not a number, so it cannot be ranked")
    if candidate["sha256"] != candidate["sidecar_sha256"]:
        raise ValueError(f"candidate {letter}: the file's sha256 {candidate['sha256']} is not its record's "
                         f"({candidate['sidecar_sha256']}), so its dev kappa may describe other bytes: "
                         f"{_train_again([letter])}")
    level = candidate["graph_optimization"]
    if level is None:
        raise ValueError(f"candidate {letter}: its record does not name the graph optimization its dev scores ran at, "
                         f"so they may not be the labels the browser gives at {bench.GRAPH_OPTIMIZATION}: "
                         f"{_train_again([letter])}")
    if level != bench.GRAPH_OPTIMIZATION:
        raise ValueError(f"candidate {letter}: its record's dev scores ran at graph optimization {level!r}, not "
                         f"{bench.GRAPH_OPTIMIZATION!r} as the browser runs onnxruntime-web, so they may not be its "
                         f"labels: {_train_again([letter])}")
    measured = candidate["bench"]
    if measured is None:
        raise ValueError(f"candidate {letter} has no result in bench.json: run v3-bench for it")
    if measured.get("model_sha256") != candidate["onnx_sha256"]:
        raise ValueError(f"candidate {letter}: bench.json measured ONNX bytes with sha256 "
                         f"{measured.get('model_sha256')}, not the file's payload ({candidate['onnx_sha256']}): run "
                         "v3-bench again")
    if not isinstance(measured.get("runtime_agreement"), dict):
        raise ValueError(f"candidate {letter}: its bench result has no runtime_agreement: run v3-bench again")
    other = [key for key, value in _MEASURED.items() if measured.get(key) != value]
    if measured["runtime_agreement"].get("n") != bench.AGREEMENT:
        other.append("runtime_agreement.n")
    if other:
        raise ValueError(f"candidate {letter}: its bench result was not measured as the design asks: "
                         f"{', '.join(other)}")


def _train_again(letters) -> str:
    """The end of a refusal that only a new training fixes. v3-train refuses while a candidate's file exists, so the
    file and its record, which nothing has used yet, are deleted first."""
    letters = list(letters)
    folder = store.data_dir() / "models"
    paths = [str(_shown(folder / f"v3-candidate-{letter}{suffix}"))
             for letter in letters for suffix in (".bin", ".json")]
    files = "file and its record" if len(letters) == 1 else "files and their records"
    return (f"delete the never-used {files}, {_listed(paths)}, then train {_listed(letters)} again: v3-train refuses "
            "while a candidate's file exists")


def _check_dev_labels(candidates: dict[str, dict], now: str) -> None:
    """Refuse unless every candidate's record names the dev labels its kappa was scored against and they are now's:
    then A's, B's and C's agree too, and the kappas the pick ranks describe one set of labels."""
    if not isinstance(now, str) or not _SHA256.fullmatch(now):
        raise ValueError(f"the dev labels as they are now, {now!r}, are not a sha256 (votes.dev_labels_sha256 gives "
                         "them)")
    other = {letter: candidates[letter]["dev_labels_sha256"] for letter in sorted(candidates)
             if candidates[letter]["dev_labels_sha256"] != now}
    if other:
        named = "; ".join(f"{letter}'s record names {digest or 'none'}" for letter, digest in other.items())
        raise ValueError(f"the dev labels as they are now (sha256 {now}) are not the ones {_listed(other)} "
                         f"{'was' if len(other) == 1 else 'were'} scored against ({named}), so the dev kappas would "
                         f"describe different labels: {_train_again(other)}")


def _failures(measured: dict) -> list[str]:
    """Why a measured candidate is dropped: each budget it fails, then a label the browser gives otherwise."""
    met, reasons = bench.meets(measured), []
    if not met["per_message_ms"]:
        reasons.append(f"median {measured['per_message_ms']['median']:.2f} ms per message, over the "
                       f"{bench.BUDGET['per_message_ms']:g} ms budget")
    if not met["load_ms"]:
        reasons.append(f"load {measured['load_ms']:,.0f} ms, over the {bench.BUDGET['load_ms']:,.0f} ms budget")
    if not met["memory_bytes"]:
        reasons.append(f"memory {measured['memory_bytes']:,} bytes, over the {bench.BUDGET['memory_bytes']:,}-byte "
                       "budget")
    agreement = measured["runtime_agreement"]
    if agreement["matching"] < agreement["n"]:
        reasons.append("browser labels differ from the evaluated ones")
    return reasons


def pick(candidates: dict[str, dict], dev_labels_sha256: str) -> dict:
    """The pick among candidates (as load builds them), whose records must all name dev_labels_sha256, the dev labels
    as they are now (votes.dev_labels_sha256): pick, the letter or None; best, the candidate and dev kappa of the best
    among those not dropped, or None; dropped, letter to reason; dropped_better; dev_labels_sha256; table, per letter,
    its numbers and where it stands.

    dropped_better lists each dropped candidate whose dev kappa is more than MARGIN above the pick's, as
    {"candidate", "dev_kappa_main", "by", "reasons"}, and is empty when there is none or no pick. The controller's
    ruling on speed stops Run 3 before v3-eval for the user then: the budgets would decide the bake-off, and changing
    them after the test pools are scored would let the test pools pick the model."""
    if not candidates:
        raise ValueError("no candidate to pick from")
    letters = sorted(candidates)
    for letter in letters:
        _check(letter, candidates[letter])
    _check_dev_labels(candidates, dev_labels_sha256)
    reasons = {letter: _failures(candidates[letter]["bench"]) for letter in letters}
    dropped = {letter: "; ".join(found) for letter, found in reasons.items() if found}
    left = [letter for letter in letters if letter not in dropped]
    best = max(left, key=lambda letter: candidates[letter]["dev_kappa"], default=None)
    within = ([letter for letter in left
               if candidates[best]["dev_kappa"] - candidates[letter]["dev_kappa"] <= MARGIN + _SLACK]
              if best is not None else [])
    chosen = min(within, key=lambda letter: (candidates[letter]["bytes"], letter), default=None)
    better = []
    if chosen is not None:
        for letter in dropped:
            by = candidates[letter]["dev_kappa"] - candidates[chosen]["dev_kappa"]
            if by > MARGIN + _SLACK:          # more than the margin, read as decimals as within is
                better.append({"candidate": letter, "dev_kappa_main": candidates[letter]["dev_kappa"], "by": by,
                               "reasons": reasons[letter]})
    table = {}
    for letter in letters:
        candidate, measured = candidates[letter], candidates[letter]["bench"]
        table[letter] = {"dev_kappa": candidate["dev_kappa"], "bytes": candidate["bytes"],
                         "sha256": candidate["sha256"], "per_message_ms": measured["per_message_ms"],
                         "load_ms": measured["load_ms"], "memory_bytes": measured["memory_bytes"],
                         "meets": bench.meets(measured), "runtime_agreement": measured["runtime_agreement"],
                         "dropped": letter in dropped, "within_margin": letter in within, "picked": letter == chosen}
    top = None if best is None else {"candidate": best, "dev_kappa": candidates[best]["dev_kappa"]}
    return {"pick": chosen, "best": top, "dropped": dropped, "dropped_better": better,
            "dev_labels_sha256": dev_labels_sha256, "table": table}


def write(result: dict) -> Path:
    """reports/v3/pick.json: pick's result, with the margin and the budgets it was made under; the path."""
    path = store.reports_dir() / "v3" / "pick.json"
    store._write_json(path, {"margin": MARGIN, "budget": bench.BUDGET, **result})
    return path


def _shown(path: Path) -> Path:
    """path from the repo root when it is in the repo, so that no machine path is printed."""
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
