"""v3's evaluation on the frozen test pools, and the bar the picked model has to pass (design: The bar).

evaluate reads the model file once with model_file.read_model, which refuses a file whose bytes changed, and labels the
test messages with its predict, which runs B's and C's 8-bit graphs one message per run, unpadded, in the file's one
onnxruntime session at basic graph optimization, as the extension will. No other session is made, so every number is
the file's. Only the picked file is scored against the bar: evaluate refuses a file that reports/v<N>/pick.json does
not pick, or not with the bytes it compared, and a file anywhere but data/models/v<N>-candidate-<X>.bin, the place
metrics.json records. others scores the other candidates the same way, after the pick and for information only, with
no verdict (no passes, no rule's holds): another candidate is never tried on the test pools in the pick's place, since
that would let the test pools pick the model.

The reference is each test message's voted label (votes.voted: DeepSeek and Haiku, Sonnet where they split), the main
label and the Commercial flag each its own. A message without a voted label on a head is left out of that head's
numbers and counted per pool. Opus's labels on the test check set (votes.judge on check2-opus, made with the votes'
label prompt) are the yardstick of rule 1.

Scopes: overall, and each stratum (pools.stratum_of): wildchat, the search sources, and the synthetic test's four
platforms. Per scope and head: accuracy, kappa with the voted labels, both the model's and the voted labels' kappa with
Opus over the same check-set messages, and per label precision, recall, the voted and the model's share, and the share
error, the model's share minus the voted one, with its 90% interval.

Intervals are the 5th to the 95th percentile over n_boot bootstrap resamples (v1's _resample and _intervals). Each test
pool's units (pools.unit_of: WildChat users, search queries, synthetic cells) are resampled within the pool, each with
all its scored messages, from a stream of its own, so a pool's draws do not move when another pool changes; a scope's
share in a resample is over its messages there. A platform gap ("chatgpt-gemini") is the synthetic share error on the
first platform minus on the second, both from the same resampled cells, so a bias that is the same on every platform
leaves every gap at zero.

The bar (BAR), on the picked file:
    opus_kappa_margin  rule 1: over the check-set messages that have an Opus label and a voted main label, the
                       model's main-label kappa with Opus is at least the voted labels' kappa with Opus, less 0.05;
    real_share_error   rule 2: on v3-wildchat-test, each main label's share error has its 90% interval within +-3
                       points.
An interval lies within +-x when both its ends do (v1's _within); a kappa or an interval that cannot be computed does
not hold. Reported, not gated: everything else, the platform gaps and the flag among it; how often a synthetic test
chat's voted label is the one it was written for; the chance a model with no bias passes rule 2 at the model's
disagreement on WildChat (simulate.share_pass); and the bench, pick and spend records. An undefined number is None, so
the JSON files hold null, never NaN. No message text and no message id goes in the report.
"""

import copy
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from chatcls import store, taxonomy
from chatcls.evaluate import (HIGH, LOW, _TOL, _fraction, _interval, _interval_text, _intervals, _json, _kappa,
                              _kappa_text, _mean_width, _pair, _percent, _points, _ratio, _resample, _signed, _table,
                              _width, _within)
from chatcls.items import Item
from chatcls.taxonomy import PLATFORMS, REPO_ROOT
from chatcls.v3 import jobs, pools, search, simulate, votes
from chatcls.v3.labels import COMMERCIAL, LABEL_TEMPLATE, MAIN_LABELS, Vote
from chatcls.v3.model_file import ModelFile, read_model

BAR = {"opus_kappa_margin": 0.05, "real_share_error": 0.03}
CHECK_JOB = votes.check_job(2)          # Opus's labels on the test check set
REAL = pools.WILDCHAT_TEST              # rule 2's pool
HEADS = {"main": MAIN_LABELS, "commercial": COMMERCIAL}
STRATA = ("wildchat", *search.SOURCES, *(f"synthetic-{platform}" for platform in PLATFORMS))
SCOPES = ("overall", *STRATA)
GAPS = tuple(f"{a}-{b}" for a, b in itertools.combinations(PLATFORMS, 2))
# The unbiased model of rule 2: share_pass's runs and resamples. share_pass draws each message's label on its own, so
# it is run with each message its own unit (per_user 1): independent draws grouped as users would model no user.
SIM = {"runs": 200, "boot": 500}
# The share-error columns: each head's labels, in HEADS' order.
_COLUMNS = [(head, label) for head, labels in HEADS.items() for label in labels]
_WILDCHAT = STRATA.index("wildchat")
_PLATFORM_SCOPES = [SCOPES.index(f"synthetic-{platform}") for platform in PLATFORMS]


def evaluate(model_path: Path, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """The picked model file at model_path scored on the test pools against BAR, as the module's docstring says.

    Returns {"model", "n_boot", "seed", "bar", "rules", "passes", "pools", "check", "test_labels_sha256",
    "opus_labels_sha256", "scopes", "gaps", "generator", "unbiased", "records", "confusion"}. model holds the file's
    path from the repo root (data/models/<file>), its sha256 and bytes as read_model checked them, its
    classifier_version and candidate, which store.recorded_sha256 reads, and its base. pools: per test pool, its
    messages, the units its scored messages make, those with no vote, per head those scored and those whose voters split
    with no decider (undecided), and its messages Opus labelled. test_labels_sha256 and opus_labels_sha256: the digests
    of the scored messages' voted labels and of Opus's check-2 labels (votes.labels_sha256), which metrics.json keeps
    and report.md does not show.
    confusion: per scope and head, the voted labels (rows) against the model's (columns), which write_report puts in a
    file of its own. records: reports/v<N>/bench.json, pick.json and spend.json as they are (None for one not
    written). Deterministic given the file, the pools, the votes, n_boot and seed.

    Raises ValueError before any pool is read: for n_boot below 1 or a negative seed; for a file read_model refuses;
    for a file not at data/models/v<N>-candidate-<X>.bin; for a version that reports/v<N>/metrics.json records with
    another sha256, since a model changes only with its version; and for a file that pick.json does not pick, or not
    with these bytes, or no pick.json. Then for an Opus check job that is not made, was made with another label prompt
    than the votes, or holds a message in no test pool."""
    _check_numbers(n_boot, seed)
    path = Path(model_path)
    model = read_model(path)
    version, candidate = model.header["classifier_version"], model.header["candidate"]
    _check_place(path, version, candidate)
    recorded = store.recorded_sha256(version)
    if recorded is not None and recorded != model.sha256:
        raise ValueError(f"version {version} is recorded in {_shown(store.reports_dir() / f'v{version}')}/metrics.json "
                         f"with model sha256 {recorded}, and {path.name}'s is {model.sha256}. A model changes only "
                         "with its version, so this file's report is not written.")
    record = _pick_record(version)
    if record["pick"] != candidate:
        raise ValueError(f"candidate {candidate} is not the pick ({record['pick']}): the bar scores the picked "
                         "candidate only, and --others scores the other candidates after the pick, for information "
                         "only (design: The bar)")
    _check_picked_bytes(record, candidate, model, path)
    test = _load()
    scored = _score(model, test, n_boot, seed)
    return {"model": _identity(model), "n_boot": n_boot, "seed": seed, "bar": copy.deepcopy(BAR),
            "rules": scored["rules"], "passes": scored["passes"], "pools": test.counts, "check": test.check,
            "test_labels_sha256": test.test_labels_sha256, "opus_labels_sha256": test.opus_labels_sha256,
            "scopes": scored["scopes"], "gaps": scored["gaps"], "generator": _generator(test),
            "unbiased": scored["unbiased"], "records": _records(version), "confusion": scored["confusion"]}


def others(paths: Sequence[Path], *, n_boot: int = 2000, seed: int = 0) -> dict:
    """The other candidates' files at paths, scored as evaluate scores the pick, on the same messages and resamples,
    after the pick and for information only: {"information_only": True, "after_pick" (the pick's candidate and
    sha256), "note", "n_boot", "seed", "candidates"}, candidates holding each one's model, information_only, rules,
    scopes, gaps, unbiased and confusion, in the order of paths. They hold no verdict: no passes, and no rule's holds,
    since the bar is the pick's alone.

    Raises ValueError before any pool is read: for no path; for n_boot or seed as evaluate does; for a file read_model
    refuses or not at its place in data/models/; for no pick.json or a pick of no candidate; for the pick's own file
    (evaluate scores it against the bar), a candidate pick.json does not list, or not with these bytes; for files of
    two versions, and a candidate given twice. Then as evaluate does on the check job."""
    _check_numbers(n_boot, seed)
    if not paths:
        raise ValueError("no other candidate's file to score")
    models, records = {}, {}
    for given in paths:
        path = Path(given)
        model = read_model(path)
        version, candidate = model.header["classifier_version"], model.header["candidate"]
        _check_place(path, version, candidate)
        record = records.setdefault(version, _pick_record(version))
        if candidate == record["pick"]:
            raise ValueError(f"candidate {candidate} is the pick: evaluate scores it against the bar, and others the "
                             "other candidates")
        if candidate in models:
            raise ValueError(f"candidate {candidate} is given twice")
        _check_picked_bytes(record, candidate, model, path)
        models[candidate] = model
    if len(records) > 1:
        raise ValueError(f"the files are of versions {', '.join(map(str, sorted(records)))}; others scores one "
                         "version's candidates")
    (record,) = records.values()
    picked = {"candidate": record["pick"], "sha256": record["table"][record["pick"]]["sha256"]}
    test = _load()
    candidates = {}
    for candidate, model in models.items():
        scored = _score(model, test, n_boot, seed)
        del scored["passes"]
        scored["rules"] = [{key: value for key, value in found.items() if key != "holds"} for found in scored["rules"]]
        candidates[candidate] = {"model": _identity(model), "information_only": True, **scored}
    note = (f"Scored after the pick ({picked['candidate']}), on the same messages and resamples, for information "
            "only. The bar is the picked model's alone, and these scores never change the pick: trying another "
            "candidate on the test pools in its place would let the test pools pick the model (design: The bar).")
    return {"information_only": True, "after_pick": picked, "note": note, "n_boot": n_boot, "seed": seed,
            "candidates": candidates}


# The checks before anything is read

def _check_numbers(n_boot: int, seed: int) -> None:
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError(f"n_boot {n_boot!r}: the bootstrap needs a whole number of resamples, at least 1")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed {seed!r}: a seed is a whole number from 0")


def _check_place(path: Path, version: int, candidate: str) -> None:
    """Refuse a file anywhere but data/models/v<version>-candidate-<candidate>.bin, where v3-pick read it and whose
    place metrics.json records."""
    place = store.data_dir() / "models" / f"v{version}-candidate-{candidate}.bin"
    if path.resolve() != place.resolve():
        raise ValueError(f"{_shown(path)} holds candidate {candidate} of version {version}, whose file is "
                         f"data/models/{place.name}: score that file, the one v3-pick compared, so that metrics.json "
                         "records where the scored file is")


def _pick_record(version: int) -> dict:
    """reports/v<version>/pick.json. Raises ValueError when there is none, or it picks no candidate."""
    path = store.reports_dir() / f"v{version}" / "pick.json"
    if not path.exists():
        raise ValueError(f"{_shown(path)} does not exist: run v3-pick first. The test pools score the candidate "
                         "picked on dev, after the pick")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("pick") is None:
        raise ValueError(f"{_shown(path)} picks no candidate: none met the speed budgets, so v{version} stays out of "
                         "the extension and no candidate is scored on the test pools (design: Speed budgets for the "
                         "extension)")
    return record


def _check_picked_bytes(record: dict, candidate: str, model: ModelFile, path: Path) -> None:
    """Refuse a file that is not the bytes pick.json compared for its candidate."""
    entry = record.get("table", {}).get(candidate)
    if entry is None:
        raise ValueError(f"candidate {candidate} is not in pick.json's table, so v3-pick never compared it: run "
                         "v3-pick again with every candidate")
    if entry.get("sha256") != model.sha256:
        raise ValueError(f"{_shown(path)} has sha256 {model.sha256}, not the bytes v3-pick compared for candidate "
                         f"{candidate} ({entry.get('sha256')}): the file changed after the pick")


def _identity(model: ModelFile) -> dict:
    """The model as metrics.json records it. The path is the file's place from the repo root, data/models/<file>
    (from the data folder's parent when CHATCLS_DATA moves the data folder), never a machine path."""
    header = model.header
    name = f"v{header['classifier_version']}-candidate-{header['candidate']}.bin"
    return {"path": f"data/models/{name}", "sha256": model.sha256, "bytes": model.size,
            "classifier_version": header["classifier_version"], "candidate": header["candidate"],
            "base": header["base"], "base_revision": header["base_revision"]}


def _shown(path: Path) -> Path:
    """path from the repo root when it is in the repo, so that no machine path is printed."""
    path = Path(path)
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


# The messages, their votes and Opus's labels

@dataclass(eq=False)
class _Test:
    """The test messages scored on at least one head, pool by pool, as arrays. For each head, each message's voted
    label and Opus's as an index into the head's labels, -1 for none. Each message's stratum (an index into STRATA),
    pool (into pools.TEST_POOLS) and unit (an index among its pool's units). counts and check are what evaluate
    reports of them; test_labels_sha256 and opus_labels_sha256 the digests of the labels the numbers rest on
    (votes.labels_sha256): the scored messages' voted labels (votes.voted_rows) and every Opus label of the check job
    (votes.judge_rows)."""
    items: list[Item]
    stratum: np.ndarray
    pool: np.ndarray
    unit: np.ndarray
    n_units: tuple[int, ...]
    voted: dict[str, np.ndarray]
    opus: dict[str, np.ndarray]
    counts: dict
    check: dict
    test_labels_sha256: str
    opus_labels_sha256: str


def _code(head: str, value) -> int:
    """A voted or Opus value as an index into the head's labels, -1 for None."""
    if value is None:
        return -1
    return MAIN_LABELS.index(value) if head == "main" else COMMERCIAL.index("yes" if value else "no")


def _load() -> _Test:
    """The test pools' messages with their voted labels and Opus's, and the counts of what is left out."""
    items = pools.read(pools.TEST_POOLS)
    voted = votes.voted(items)
    opus, asked = _opus(items)
    kept: list[Item] = []
    rows: dict[str, list[int]] = {"stratum": [], "pool": [], "unit": []}
    codes: dict[str, dict[str, list[int]]] = {kind: {head: [] for head in HEADS} for kind in ("voted", "opus")}
    counts, n_units = {}, []
    for k, name in enumerate(pools.TEST_POOLS):
        units: dict[str, int] = {}
        found = {"items": 0, "units": 0, "no_votes": 0, "main": {"scored": 0, "undecided": 0},
                 "commercial": {"scored": 0, "undecided": 0}, "opus_labels": 0, "opus_with_voted_main": 0}
        for item in items:
            if item.meta["pool"] != name:
                continue
            found["items"] += 1
            agreed, checked = voted.get(item.item_id), opus.get(item.item_id)
            values = {head: None if agreed is None else getattr(agreed, head) for head in HEADS}
            found["no_votes"] += agreed is None
            if agreed is not None:
                for head, value in values.items():
                    found[head]["undecided" if value is None else "scored"] += 1
            found["opus_labels"] += checked is not None
            found["opus_with_voted_main"] += checked is not None and values["main"] is not None
            if values["main"] is None and values["commercial"] is None:
                continue
            stratum = pools.stratum_of(item)
            if stratum not in STRATA:
                raise ValueError(f"item {item.item_id} of {name} is in stratum {stratum}, none of {', '.join(STRATA)}")
            kept.append(item)
            rows["stratum"].append(STRATA.index(stratum))
            rows["pool"].append(k)
            rows["unit"].append(units.setdefault(pools.unit_of(item), len(units)))
            for head, value in values.items():
                codes["voted"][head].append(_code(head, value))
                codes["opus"][head].append(-1 if checked is None else _code(head, getattr(checked, head)))
        found["units"] = len(units)
        counts[name] = found
        n_units.append(len(units))
    check = {"job": CHECK_JOB, "asked": len(asked), "opus_labels": len(opus),
             "opus_with_voted_main": sum(found["opus_with_voted_main"] for found in counts.values())}
    arrays = {kind: {head: np.array(values, dtype=np.intp) for head, values in by_head.items()}
              for kind, by_head in codes.items()}
    return _Test(kept, *(np.array(rows[key], dtype=np.intp) for key in ("stratum", "pool", "unit")), tuple(n_units),
                 arrays["voted"], arrays["opus"], counts, check, votes.labels_sha256(votes.voted_rows(kept, voted)),
                 votes.labels_sha256(votes.judge_rows(opus)))


def _opus(items: Sequence[Item]) -> tuple[dict[str, Vote], set[str]]:
    """Opus's labels in CHECK_JOB by message id, and the messages the job asked about. Raises ValueError for a job not
    made, made with another label prompt than the votes' (votes.voted reads only the current pin's), or that asks
    about a message in no test pool."""
    if CHECK_JOB not in jobs.job_names():
        raise ValueError(f"Opus's check job {CHECK_JOB} is not made, and rule 1 needs its labels: run ./bin/paste "
                         "v3-check --set 2 first")
    job = jobs.read_job(CHECK_JOB)
    pin = taxonomy.PINNED[LABEL_TEMPLATE]
    if job["template_sha256"] != pin:
        raise ValueError(f"{CHECK_JOB} was made with another label prompt ({LABEL_TEMPLATE} at sha256 "
                         f"{job['template_sha256']}) than the votes ({pin}), so Opus's labels are not their yardstick")
    asked = {item_id for paste in job["pastes"] for item_id in paste["item_ids"]}
    outside = sorted(asked - {item.item_id for item in items})
    if outside:
        raise ValueError(f"{CHECK_JOB} asks Opus about {len(outside)} message{'' if len(outside) == 1 else 's'} in "
                         f"no test pool ({store._some(outside)}), so its labels are not the test check set's")
    return votes.judge(CHECK_JOB), asked


def _generator(test: _Test) -> dict:
    """For each head, over the synthetic test chats with a voted label on it: how many got the label they were
    written for (Item.intended), overall and by platform."""
    synthetic = pools.TEST_POOLS.index(pools.SYNTHETIC_TEST)
    out = {}
    for head in HEADS:
        rows = []
        for item, pool, value in zip(test.items, test.pool, test.voted[head]):
            if pool != synthetic or value < 0:
                continue
            intended = item.intended if isinstance(item.intended, dict) else {}
            if head not in intended:
                raise ValueError(f"synthetic test chat {item.item_id} does not say the {head} label it was written "
                                 "for")
            rows.append((item.platform, bool(value == _code(head, intended[head]))))

        def share(found: list[tuple[str, bool]]) -> dict:
            hits = sum(hit for _, hit in found)
            return {"chats": len(found), "intended": hits, "share": _ratio(hits, len(found))}

        out[head] = {"overall": share(rows),
                     "by_platform": {platform: share([row for row in rows if row[0] == platform])
                                     for platform in PLATFORMS}}
    return out


def _records(version: int) -> dict:
    """reports/v<version>/bench.json, pick.json and spend.json as they are, None for one not written."""
    folder = store.reports_dir() / f"v{version}"
    return {name: json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
            if (folder / f"{name}.json").exists() else None for name in ("bench", "pick", "spend")}


# A model's numbers

def _score(model: ModelFile, test: _Test, n_boot: int, seed: int) -> dict:
    """The model's numbers on the test messages: rules, passes, scopes, gaps, unbiased and confusion."""
    predictions = model.predict(test.items)
    predicted = {"main": np.array([MAIN_LABELS.index(found.main) for found in predictions], dtype=np.intp),
                 "commercial": np.array([_code("commercial", found.commercial) for found in predictions],
                                        dtype=np.intp)}
    point, boot = _share_errors(test, predicted, n_boot, seed)
    low, high = _intervals(boot.transpose(1, 0, 2))
    scopes, confusion = {}, {}
    for s, name in enumerate(SCOPES):
        mask = np.ones(len(test.items), dtype=bool) if name == "overall" else test.stratum == STRATA.index(name)
        scopes[name], confusion[name] = _scope(test, predicted, mask, point[s], low[s], high[s])
    rules = _rules(scopes)
    # The mean width of the model's own five WildChat intervals, beside the unbiased model's.
    wildchat, columns = SCOPES.index("wildchat"), [_COLUMNS.index(("main", label)) for label in MAIN_LABELS]
    width = _mean_width(low[wildchat, columns], high[wildchat, columns])
    return {"rules": rules, "passes": all(found["holds"] for found in rules), "scopes": scopes,
            "gaps": _gaps(point, boot), "unbiased": _unbiased(test, predicted, seed, width), "confusion": confusion}


def _share_errors(test: _Test, predicted: dict[str, np.ndarray], n_boot: int,
                  seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Each scope's share errors, column by column of _COLUMNS: on the messages as they are, [len(SCOPES), K], and in
    each of n_boot resamples, [len(SCOPES), n_boot, K]; NaN where a scope has no scored message for a column.

    A message's difference in a column is its indicator of the label under the model minus under the voted label, and
    it counts for the column when it has a voted label on that head. Each pool's units are resampled within it, from
    the stream [seed, the pool's index], and a scope's share error in a resample is the sum of its messages'
    differences over the sum of their weights, each message weighted by its unit's count."""
    n, k = len(test.items), len(_COLUMNS)
    differences, weights = np.zeros((n, k)), np.zeros((n, k))
    start = 0
    for head, labels in HEADS.items():
        scored = test.voted[head] >= 0
        eye = np.eye(len(labels))
        differences[scored, start:start + len(labels)] = eye[predicted[head][scored]] - eye[test.voted[head][scored]]
        weights[scored, start:start + len(labels)] = 1.0
        start += len(labels)
    strata = len(STRATA)
    totals, sizes = np.zeros((strata, k)), np.zeros((strata, k))
    boot_totals, boot_sizes = np.zeros((strata, n_boot, k)), np.zeros((strata, n_boot, k))
    for p in range(len(pools.TEST_POOLS)):
        rows = test.pool == p
        by_unit, units = np.zeros((strata, test.n_units[p], k)), np.zeros((strata, test.n_units[p], k))
        np.add.at(by_unit, (test.stratum[rows], test.unit[rows]), differences[rows])
        np.add.at(units, (test.stratum[rows], test.unit[rows]), weights[rows])
        counts = _resample(np.random.default_rng([seed, p]), test.n_units[p], n_boot)       # [n_boot, units]
        totals += by_unit.sum(axis=1)
        sizes += units.sum(axis=1)
        boot_totals += counts @ by_unit
        boot_sizes += counts @ units
    point = _divide(np.concatenate([totals.sum(axis=0, keepdims=True), totals]),
                    np.concatenate([sizes.sum(axis=0, keepdims=True), sizes]))
    boot = _divide(np.concatenate([boot_totals.sum(axis=0, keepdims=True), boot_totals]),
                   np.concatenate([boot_sizes.sum(axis=0, keepdims=True), boot_sizes]))
    return point, boot


def _divide(totals: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    return np.divide(totals, sizes, out=np.full(totals.shape, np.nan), where=sizes > 0)


def _scope(test: _Test, predicted: dict[str, np.ndarray], mask: np.ndarray, point: np.ndarray, low: np.ndarray,
           high: np.ndarray) -> tuple[dict, dict]:
    """The numbers of the messages in mask, by head, and their confusion matrices. point, low and high are the
    scope's share errors and their intervals, by column of _COLUMNS."""
    found, confusion = {}, {}
    for head, labels in HEADS.items():
        k = len(labels)
        scored = mask & (test.voted[head] >= 0)
        voted, said = test.voted[head][scored], predicted[head][scored]
        n = int(scored.sum())
        matrix = np.bincount(voted * k + said, minlength=k * k).reshape(k, k)
        hits, rows, cols = np.diag(matrix), matrix.sum(axis=1), matrix.sum(axis=0)
        checked = scored & (test.opus[head] >= 0)
        opus = test.opus[head][checked]
        found[head] = {
            "n": n, "accuracy": _ratio(hits.sum(), n), "kappa": _kappa(voted, said),
            "opus": {"n": int(checked.sum()), "model": _kappa(predicted[head][checked], opus),
                     "voted": _kappa(test.voted[head][checked], opus)},
            "labels": {label: {"precision": _ratio(hits[j], cols[j]), "recall": _ratio(hits[j], rows[j]),
                               "voted_share": _ratio(rows[j], n), "model_share": _ratio(cols[j], n),
                               "share_error": _interval(point, low, high, _COLUMNS.index((head, label)))}
                       for j, label in enumerate(labels)}}
        confusion[head] = matrix.tolist()
    return found, confusion


def _gaps(point: np.ndarray, boot: np.ndarray) -> dict:
    """For each head, label and pair of platforms, the share error on the first platform minus on the second, with
    its interval over the same resamples."""
    pairs = list(itertools.combinations(_PLATFORM_SCOPES, 2))
    point_gaps = np.stack([point[a] - point[b] for a, b in pairs])          # [pairs, K]
    boot_gaps = np.stack([boot[a] - boot[b] for a, b in pairs])             # [pairs, n_boot, K]
    low, high = _intervals(boot_gaps.transpose(1, 0, 2))
    return {head: {label: {pair: _interval(point_gaps[p], low[p], high[p], c) for p, pair in enumerate(GAPS)}
                   for label in labels for c in [_COLUMNS.index((head, label))]}
            for head, labels in HEADS.items()}


def _rules(scopes: dict) -> list[dict]:
    """The bar's two rules, read off the reported numbers."""
    opus, margin, bar = scopes["overall"]["main"]["opus"], BAR["opus_kappa_margin"], BAR["real_share_error"]
    needs = None if opus["voted"] is None else opus["voted"] - margin
    first = {"rule": "opus_kappa", "job": CHECK_JOB, "n": opus["n"], "model_kappa": opus["model"],
             "voted_kappa": opus["voted"], "margin": margin, "needs": needs,
             "holds": opus["model"] is not None and needs is not None and opus["model"] >= needs - _TOL}
    found = [(label, scopes["wildchat"]["main"]["labels"][label]["share_error"]) for label in MAIN_LABELS]
    outside = [{"label": label, "low": interval["low"], "high": interval["high"]} for label, interval in found
               if not _within(interval["low"], interval["high"], bar)]
    ends = [(end, label) for label, interval in found for end in (interval["low"], interval["high"])
            if end is not None]
    worst = max(ends, key=lambda end: abs(end[0]), default=None)
    second = {"rule": "real_share_error", "pool": REAL, "bar": bar, "intervals": len(found), "outside": outside,
              "worst": None if worst is None else {"label": worst[1], "end": worst[0]}, "holds": not outside}
    return [first, second]


def _unbiased(test: _Test, predicted: dict[str, np.ndarray], seed: int, model_width: float | None) -> dict | None:
    """simulate.share_pass on as many messages as WildChat has scored, at the model's disagreement with their voted
    main labels and at their voted shares, each message drawn and resampled on its own, with SIM's runs and
    resamples, against rule 2's margin (BAR); None when WildChat has no scored message."""
    rows = (test.stratum == _WILDCHAT) & (test.voted["main"] >= 0)
    n = int(rows.sum())
    if not n:
        return None
    voted = test.voted["main"][rows]
    d = float(np.mean(predicted["main"][rows] != voted))
    shares = np.bincount(voted, minlength=len(MAIN_LABELS)) / n
    found = simulate.share_pass(shares, d, n, per_user=1, runs=SIM["runs"], boot=SIM["boot"], seed=seed,
                                margin=BAR["real_share_error"])
    return {"messages": n, "d": d, "shares": shares.tolist(), "runs": SIM["runs"], "resamples": SIM["boot"],
            "pass_share": float(found["pass_share"]), "mean_width": found["mean_width"], "model_mean_width": model_width}


# The report

def write_report(result: dict, folder: Path) -> Path:
    """Write report.md, confusion.json (every confusion matrix) and then metrics.json (the result without them, the
    version's record) into folder, and return report.md's path. Every text is made before any file is written, so a
    result json refuses (NaN) writes nothing; each file is replaced whole."""
    version = result["model"]["classifier_version"]
    metrics = {key: value for key, value in result.items() if key != "confusion"}
    confusion = {"classifier_version": version, "rows": "voted", "columns": "model",
                 "labels": {head: list(labels) for head, labels in HEADS.items()}, "scopes": result["confusion"]}
    if "others" in result:
        found = result["others"]
        metrics["others"] = {**found, "candidates": {
            letter: {key: value for key, value in scored.items() if key != "confusion"}
            for letter, scored in found["candidates"].items()}}
        confusion["others"] = {letter: scored["confusion"] for letter, scored in found["candidates"].items()}
    texts = {"report.md": _markdown(result), "confusion.json": _json(confusion), "metrics.json": _json(metrics)}
    folder = Path(folder)
    for name, text in texts.items():
        store._write_bytes(folder / name, text.encode("utf-8"))
    return folder / "report.md"


def verdict(result: dict) -> str:
    version = result["model"]["classifier_version"]
    if result["passes"]:
        return f"v{version} passes the bar."
    return f"v{version} fails the bar: {'; '.join(what for what, _, _, holds in bar_rows(result) if not holds)}."


def bar_rows(result: dict) -> list[tuple[str, str, str, bool]]:
    """Each rule as (what, what it needs, what was found, whether it holds), for the report and the command."""
    first, second = result["rules"]
    if first["voted_kappa"] is None:
        needs = (f"at least the voted labels' kappa with Opus less {first['margin']:g}, which cannot be computed on "
                 "these messages")
    else:
        needs = (f"at least the voted labels' {first['voted_kappa']:.3f} less {first['margin']:g} "
                 f"({first['needs']:.3f})")
    return [(f"rule 1, main-label kappa with Opus on the test check set ({first['n']:,} messages)", needs,
             _kappa_text(first["model_kappa"]), first["holds"]),
            (f"rule 2, {second['pool']} share errors ({second['intervals']} main labels)",
             f"each 90% interval within ±{100 * second['bar']:g} points", _worst(second), second["holds"])]


def _worst(rule: dict) -> str:
    worst = rule["worst"]
    if worst is None:
        return "no interval could be computed"
    text = f"worst end {_signed(worst['end'])} points ({worst['label']})"
    return f"{len(rule['outside'])} of {rule['intervals']} outside; {text}" if rule["outside"] else text


def unbiased_line(result: dict) -> str:
    """The unbiased model of rule 2 in a sentence, for the report and the command."""
    found = result["unbiased"]
    if found is None:
        return "A model with no bias was not simulated: no WildChat test message has a voted main label."
    return (f"A model with no bias, simulated on {found['messages']:,} messages at the model's disagreement on "
            f"WildChat (d = {found['d']:.3f}), passes rule 2 in {_percent(found['pass_share'])} of {found['runs']} "
            f"runs of {found['resamples']} resamples; its "
            f"intervals are {_width(found['mean_width'])} wide on average, the model's "
            f"{_width(found['model_mean_width'])}. This says whether the WildChat test pool is large enough for such "
            "a model to pass; the verdict is the model's alone.")


def others_line(result: dict) -> str | None:
    """The other candidates in a sentence, for the command; None when none was scored."""
    found = result.get("others")
    if not found or not found["candidates"]:
        return None
    parts = []
    for letter, scored in found["candidates"].items():
        first, second = scored["rules"]
        parts.append(f"{letter} main kappa {_kappa_text(scored['scopes']['overall']['main']['kappa'])}, kappa with "
                     f"Opus {_kappa_text(first['model_kappa'])} (the voted labels' "
                     f"{_kappa_text(first['voted_kappa'])}), WildChat share errors {_worst(second)}")
    return f"Other candidates, after the pick, for information only: {'; '.join(parts)}."


def _markdown(result: dict) -> str:
    model = result["model"]
    rows = [[what, needs, found, "yes" if holds else "no"] for what, needs, found, holds in bar_rows(result)]
    lines = [f"# Classifier v{model['classifier_version']} on the test pools", "", verdict(result), "",
             f"Candidate {model['candidate']}: `{model['path']}`, base {model['base']} at "
             f"{model['base_revision'][:12]}, {model['bytes']:,} bytes, sha256 {model['sha256']}. The reference is "
             "each message's voted label (DeepSeek and Haiku, Sonnet where they split), the main label and the "
             "Commercial flag each its own; a message without one is left out of that head's numbers. Rule 1's "
             f"yardstick is Opus's labels on the test check set ({result['check']['job']}). Intervals: the {LOW}th "
             f"to {HIGH}th percentile of {result['n_boot']:,} bootstrap resamples (seed {result['seed']}), each test "
             "pool's units resampled within it with all their messages: WildChat users, search queries and synthetic "
             "cells. Shares and share errors are in percentage points. No message text is in this report.", "",
             "## The bar", "", *_table(["Rule", "Needs", "Found", "Holds"], rows), "", unbiased_line(result), "",
             *_messages(result), *_head(result, "main"), *_head(result, "commercial"), *_generator_section(result),
             *_records_section(result), *_others_section(result)]
    return "\n".join(lines).rstrip("\n") + "\n"


def _messages(result: dict) -> list[str]:
    check = result["check"]
    rows = [[name, f"{c['items']:,}", f"{c['units']:,}", f"{c['main']['scored']:,}", f"{c['main']['undecided']:,}",
             f"{c['commercial']['scored']:,}", f"{c['commercial']['undecided']:,}", f"{c['no_votes']:,}",
             f"{c['opus_labels']:,}", f"{c['opus_with_voted_main']:,}"] for name, c in result["pools"].items()]
    return ["## Messages", "",
            "A message is scored on a head when it has a voted label there. Undecided: DeepSeek and Haiku differ, or "
            "one of them gave no vote, and Sonnet gave none. Units: what a resample draws, among the scored "
            "messages.", "",
            *_table(["Pool", "Messages", "Units", "Main label scored", "Main label undecided", "Flag scored",
                     "Flag undecided", "No vote", "Opus labels", "Opus and a voted main label"], rows), "",
            f"Opus was asked about {check['asked']:,} test messages ({check['job']}) and labelled "
            f"{check['opus_labels']:,}; {check['opus_with_voted_main']:,} of them have a voted main label, rule 1's "
            "messages.", ""]


def _head(result: dict, head: str) -> list[str]:
    labels = HEADS[head]
    scopes = result["scopes"]
    shown = labels if head == "main" else ("yes",)
    columns = ["Label", *scopes]

    def by_label(cell) -> list[list[str]]:
        return [[label, *(cell(scope[head]["labels"][label]) for scope in scopes.values())] for label in shown]

    def shares(found: dict) -> str:
        return f"{_points(found['voted_share'])} / {_points(found['model_share'])}"

    def precision_recall(found: dict) -> str:
        return f"{_fraction(found['precision'])} / {_fraction(found['recall'])}"

    gaps = result["gaps"][head]
    return ["## Main label" if head == "main" else "## Commercial flag", "",
            *_table(["Scope", "Messages", "Accuracy", "Kappa with the voted labels", "Check-set messages",
                     "Model's kappa with Opus", "Voted labels' kappa with Opus"],
                    [[name, f"{found['n']:,}", _percent(found["accuracy"]), _kappa_text(found["kappa"]),
                      f"{found['opus']['n']:,}", _kappa_text(found["opus"]["model"]),
                      _kappa_text(found["opus"]["voted"])]
                     for name, scope in scopes.items() for found in [scope[head]]]),
            "", "Voted share / model share:", "", *_table(columns, by_label(shares)),
            "", "Share error (the model's share minus the voted one) with its 90% interval:", "",
            *_table(columns, by_label(lambda found: _interval_text(found["share_error"]))),
            "", "Precision / recall:", "", *_table(columns, by_label(precision_recall)),
            "", "Platform gaps on the synthetic test (the share error on the first platform minus on the second) with "
                "their 90% intervals, the cells resampled with all their versions; reported, not gated:", "",
            *_table(["Label", *map(_pair, GAPS)],
                    [[label, *(_interval_text(gaps[label][pair]) for pair in GAPS)] for label in shown]),
            "", "Confusion matrix, every scored message (rows: the voted label; columns: the model's; by scope in "
                "confusion.json):", "",
            *_table(["Voted", *labels], [[label, *map(str, row)]
                                        for label, row in zip(labels, result["confusion"]["overall"][head])]), ""]


def _generator_section(result: dict) -> list[str]:
    found = result["generator"]
    scopes = [("all", found["main"]["overall"], found["commercial"]["overall"]),
              *((platform, found["main"]["by_platform"][platform], found["commercial"]["by_platform"][platform])
                for platform in PLATFORMS)]
    return ["## Synthetic test chats against the need they were written for", "",
            "How often a synthetic test chat's voted label is the one its generator was asked to write: a check on "
            "the generator, not on the model.", "",
            *_table(["Platform", "Chats with a voted main label", "Main label as intended", "Chats with a voted flag",
                     "Flag as intended"],
                    [[name, f"{main['chats']:,}", _percent(main["share"]), f"{flag['chats']:,}",
                      _percent(flag["share"])] for name, main, flag in scopes]), ""]


def _records_section(result: dict) -> list[str]:
    records, version = result["records"], result["model"]["classifier_version"]
    lines = ["## Bench, pick and spend", ""]
    measured = records["bench"]
    if measured is None:
        lines += [f"Bench: reports/v{version}/bench.json is not there.", ""]
    else:
        first = next(iter(measured["candidates"].values()), {})
        rows = []
        for letter, found in measured["candidates"].items():
            timing, agreement = found["per_message_ms"], found["runtime_agreement"]
            rows.append([letter, f"{timing['median']:.2f}", f"{timing['mean']:.2f}", f"{timing['p95']:.2f}",
                         f"{found['load_ms']:,.0f}", f"{found['memory_bytes']:,}",
                         "yes" if all(found["meets"].values()) else "no",
                         f"{agreement['matching']} of {agreement['n']}", f"{agreement['max_abs_diff']:.2g}"])
        lines += [f"Bench (reports/v{version}/bench.json): in Chrome {first.get('chrome_version')} with the CPU "
                  f"throttled {measured['throttle']} times, one thread, {first.get('tokens')} tokens a message, "
                  f"{measured['runs']} timed runs. Browser labels: of {measured['agreement_items']} dev messages run "
                  "one per call, how many the browser labels as Python's predict does (runtime_agreement), and the "
                  "largest difference between their probabilities.", "",
                  *_table(["Candidate", "Median ms", "Mean ms", "p95 ms", "Load ms", "Memory bytes",
                           "Meets the budgets", "Browser labels as Python's", "Largest probability difference"],
                          rows), ""]
    chosen = records["pick"]
    if chosen is not None:
        best = chosen["best"]
        dropped = "; ".join(f"{letter} ({reason})" for letter, reason in chosen["dropped"].items()) or "none"
        lines += [f"Pick (reports/v{version}/pick.json): {chosen['pick']}, the smallest file within "
                  f"{chosen['margin']:g} of the best dev kappa among the candidates that meet the speed budgets with "
                  f"the labels they were evaluated on (best: {best['candidate']}, {best['dev_kappa']:.3f}). Dropped: "
                  f"{dropped}.", "",
                  *_table(["Candidate", "Dev kappa", "Bytes", "Dropped", "Within the margin", "Picked"],
                          [[letter, f"{row['dev_kappa']:.3f}", f"{row['bytes']:,}", "yes" if row["dropped"] else "no",
                            "yes" if row["within_margin"] else "no", "yes" if row["picked"] else "no"]
                           for letter, row in chosen["table"].items()]), ""]
    spend = records["spend"]
    if spend is None:
        lines += [f"Spend: reports/v{version}/spend.json is not there.", ""]
    else:
        total = spend["total"]
        lines += [f"Spend (reports/v{version}/spend.json), each line's cap, spent, held and left:", "",
                  *_table(["Line", "Account", "Job", "Cap", "Spent", "Held", "Left"],
                          [*([n, line["account"], line["job"], f"${line['cap']:.2f}", f"${line['spent']:.4f}",
                              _held(line), f"${line['left']:.4f}"] for n, line in spend["lines"].items()),
                           ["all lines", "", "", f"${total['cap']:.2f}", f"${total['spent']:.4f}", _held(total),
                            f"${total['left']:.4f}"]]), "",
                  "Held is a reserve for requests not settled yet, counted in spent: a run that collects them frees "
                  "what they did not cost.", ""]
    return lines


def _held(row: dict) -> str:
    """A spend.json row's held; "not recorded" in a spend.json written before its rows named it."""
    return "not recorded" if row.get("held") is None else f"${row['held']:.4f}"


def _others_section(result: dict) -> list[str]:
    found = result.get("others")
    if not found:
        return []
    rows = []
    for letter, scored in found["candidates"].items():
        first, second = scored["rules"]
        overall = scored["scopes"]["overall"]
        rows.append([letter, f"{scored['model']['bytes']:,}", _kappa_text(overall["main"]["kappa"]),
                     f"{_kappa_text(first['model_kappa'])} ({_kappa_text(first['voted_kappa'])})", _worst(second),
                     _kappa_text(overall["commercial"]["kappa"])])
    return ["## Other candidates, after the pick, for information only", "", found["note"], "",
            *_table(["Candidate", "Bytes", "Main kappa with the voted labels", "Main kappa with Opus (the voted "
                     "labels')", f"{REAL} share errors", "Flag kappa with the voted labels"], rows), ""]
