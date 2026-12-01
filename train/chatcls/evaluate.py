"""Evaluation of a model file on the frozen test pools, and the bar it has to pass (design doc, Evaluation and the bar).

evaluate reads the file with model_file.read_model, which refuses a file whose bytes changed, so every number is the
file's. Its predictions are scored against the reference labels, each item's first label (store.first_labels), on
real-test (WildChat, all ChatGPT) and on synthetic-test (matched sets: each cell written once for each platform).
Nothing is pooled across the two: they are different samples. An item is left out when workflow.set_aside() lists it
for its pool, when it lists the item's cell for the cells pool behind the pool (the gen phase in phases.json that
writes it: cells-test for synthetic-test), or when the item has no first label. Each kind is counted per pool, since
set-asides are a selection on a frozen sample.

A label's share error is its share under the model minus its share under the reference labels. Its 90% interval is
the 5th to the 95th percentile of the statistic over n_boot bootstrap resamples: real-test resamples users (a WildChat
item's hashed_ip, wildchat.user_of), each with all its items, since real-test allows two items per user and they are
not independent; synthetic-test resamples cells, each with all its platform versions. On a platform, a share is taken
over that platform's items in the resample, so a cell that lacks a platform still counts for the others, and a bias
that is the same on every platform leaves every platform gap at zero in every resample. The gap of a pair "p-q" is the
share error on p minus the share error on q.

The bar (BAR), rule by rule:
    real_share_error   on real-test, every label's share error has its interval within +-3 points (10 labels);
    platform_gap       on synthetic-test, for every label and pair of platforms, the gap has its interval within +-5
                       points (60 intervals);
    kappa              kappa against the reference labels is at least the paper's human-vs-human kappa (intent 0.60,
                       topic group 0.47) on real-test and on synthetic-test, each pool by itself; kappa per platform
                       is reported, not gated;
    max_bytes          the model file is at most 10,000,000 bytes (speed is measured in the TypeScript plan).
An interval lies within +-x when both its ends lie in [-x, x]; one that cannot be computed does not. Joint shares of
topic group by intent are reported, not gated.

The chance that an unbiased model passes the two interval rules is simulated, as a diagnostic of the test sets' size;
the verdict is the model's alone. Within each pool, platform and head, d is the model's measured disagreement rate with
the reference labels and p the reference label shares. A run replaces an item's reference label where a uniform u is
below r = min(1, d / (1 - sum p^2)), by the label at a uniform v of p's inverse CDF, its own label included: every
expected share is then the reference share, and the expected disagreement is d. Each of SIM_RUNS runs checks both rules
with SIM_BOOT resamples. Kappa follows from d, and the size is fixed, so neither is simulated.

synthetic-test is simulated under two couplings of a cell's platform versions (COUPLINGS), with the same marginal for
every version. "independent": each version draws its own u and v, so errors never cancel in a gap; the lower bound.
"shared": a cell draws one u and one v per head, which all its versions use, so errors cancel in a gap wherever the
versions' reference labels agree, as the spec's sizing guide assumed; the upper bound. real-test has no cells and is
drawn once a run for both. Each coupling reports its pass shares and its mean gap interval width, which reads against
the model's own (mean_gap_width in synthetic-test's results).

An undefined metric (the precision of a label never predicted, a kappa of one class against itself) is None, so the
JSON files hold null, never NaN.
"""

import copy
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from chatcls import model_file, store, train_model, wildchat, workflow
from chatcls.gen_replies import cell_id_of
from chatcls.stats import cohen_kappa
from chatcls.store import LabelRecord
from chatcls.taxonomy import PLATFORMS

BAR = {"real_share_error": 0.03, "platform_gap": 0.05, "kappa": {"intent": 0.60, "topic_group": 0.47},
       "max_bytes": train_model.MAX_BYTES}
# The frozen test pools, and what a bootstrap resample draws from each.
TEST_POOLS = {"real-test": "user", "synthetic-test": "cell"}
# How a cell's platform versions draw their errors in the unbiased simulation: the lower and the upper bound.
COUPLINGS = ("independent", "shared")
HEADS = model_file.CLASSIFIERS
PAIRS = tuple(itertools.combinations(range(len(PLATFORMS)), 2))      # as indexes into PLATFORMS
LOW, HIGH = 5, 95                  # the percentiles that bound a 90% interval
SIM_RUNS, SIM_BOOT = 200, 500      # the unbiased model's simulated runs, and the resamples in each
PASS_TARGET = 0.8                  # the spec sizes the test sets so that an unbiased model passes this often
# A value at the bar counts as at it whatever its float rounding: a share error of exactly 3 points can come out as
# 0.030000000000000002.
_TOL = 1e-9
# The columns of the share errors: each head's labels in HEADS order, then each (intent, topic group) pair.
_SINGLE = [(head, label) for head, labels in HEADS.items() for label in labels]
_JOINT = [(intent, group) for intent in HEADS["intent"] for group in HEADS["topic_group"]]


def evaluate(model_path: Path, n_boot: int = 2000, seed: int = 0) -> dict:
    """The model file at model_path scored on the test pools against BAR, as the module docstring says.

    Returns {"model", "n_boot", "seed", "bar", "pools", "rules", "passes", "unbiased", "confusion"}. Each pool holds
    its counts and its metrics overall; synthetic-test also by platform, and its platform gaps. "confusion" holds the
    confusion matrices (rows the reference labels, columns the model's, in HEADS order), which write_report puts in a
    file of their own. The file is read once, so the sha256 and size in "model" are those of the bytes read_model
    checked. Deterministic given the file, the pools, the labels, n_boot and seed.

    Raises, before any pool is read: FileNotFoundError for a missing file; ValueError for a file that read_model
    refuses, for a classifier_version that is not a whole number from 1, which could not name the report's folder, and
    for a version that reports/v<N>/ records with another sha256 (store.recorded_sha256), since a model changes only
    with its version and model-eval would put this file's report in place of that record. Also ValueError for an
    n_boot below 1 or a negative seed.
    """
    if type(n_boot) is not int or n_boot < 1:
        raise ValueError(f"n_boot {n_boot!r}: the bootstrap needs a whole number of resamples, at least 1")
    if type(seed) is not int or seed < 0:
        raise ValueError(f"seed {seed!r}: a seed is a whole number from 0")
    path = Path(model_path)
    model = model_file.read_model(path)
    version = model.header["classifier_version"]
    if type(version) is not int or version < 1:
        raise ValueError(f"{path}: classifier_version {version!r} is not a whole number from 1")
    recorded = store.recorded_sha256(version)
    if recorded is not None and recorded != model.sha256:
        raise ValueError(f"{path}: version {version} is recorded in {store.reports_dir() / f'v{version}'} with model "
                         f"sha256 {recorded}, and this file's is {model.sha256}. A model changes only with its version, "
                         "so this one needs a new version number; its report is not written.")
    records = store.read_labels()
    first, second = store.first_labels(records), _second_labels(records)
    aside, phases = workflow.set_aside(), workflow.load_phases()
    pools = {name: _load(name, model, first, second, aside, phases) for name in TEST_POOLS}
    result = {"model": {"file": path.name, "bytes": model.size, "sha256": model.sha256, "classifier_version": version,
                        "base": model.header["base"]},
              "n_boot": n_boot, "seed": seed, "bar": copy.deepcopy(BAR), "pools": {}}
    confusion = {}
    # A stream per pool, so that one pool's draws do not move when the other pool changes.
    for stream, (name, pool) in enumerate(pools.items()):
        result["pools"][name], confusion[name] = _score(pool, n_boot, np.random.default_rng([seed, stream]))
    result["rules"] = _rules(result["pools"], model.size)
    result["passes"] = all(rule["holds"] for rule in result["rules"])
    result["unbiased"] = _unbiased_pass(pools, np.random.default_rng([seed, len(pools)]))
    result["confusion"] = confusion
    return result


# The items

@dataclass(eq=False)
class _Pool:
    """A test pool's evaluated items as arrays. For each head, each item's reference, predicted and repeat label as an
    index into the head's labels (repeat -1 for an item with no second label). Each item's platform, an index into
    PLATFORMS, and its unit, the index of what a resample draws."""
    name: str
    counts: dict
    reference: dict[str, np.ndarray]
    predicted: dict[str, np.ndarray]
    repeat: dict[str, np.ndarray]
    platform: np.ndarray
    unit: np.ndarray
    n_units: int

    @property
    def by_platform(self) -> bool:
        return TEST_POOLS[self.name] == "cell"

    @property
    def group(self) -> np.ndarray:
        """What a share is taken within: the platform in a pool broken down by platform, else the whole pool."""
        return self.platform if self.by_platform else np.zeros_like(self.platform)

    @property
    def n_groups(self) -> int:
        return len(PLATFORMS) if self.by_platform else 1


def _second_labels(records: list[LabelRecord]) -> dict[str, LabelRecord]:
    """Each item's second label, for test-retest kappa: its first record that is_repeat."""
    second: dict[str, LabelRecord] = {}
    for record in records:
        if record.is_repeat:
            second.setdefault(record.item_id, record)
    return second


def _load(name: str, model: model_file.ModelFile, first: dict[str, LabelRecord], second: dict[str, LabelRecord],
          aside: dict[str, dict[str, str]], phases: list[dict]) -> _Pool:
    """The pool's items that are not set aside and have a first label, with the file's predictions, and the count of
    each kind left out."""
    cells = next((phase["cells"] for phase in phases if phase["kind"] == "gen" and phase["pool"] == name), None)
    phase, target = next(((phase["name"], phase["pools"][name]) for phase in phases
                          if phase["kind"] == "label" and name in phase["pools"]), (None, None))
    items = store.read_pool(name)
    own, own_cells = aside.get(name, {}), (aside.get(cells, {}) if cells else {})
    counts = {"items": len(items), "evaluated": 0, "units": 0, "set_aside": 0, "cells_pool": cells,
              "cells_set_aside": len(own_cells), "set_aside_by_cell": 0, "unlabelled": 0,
              "first_labels": sum(item.item_id in first for item in items), "label_phase": phase,
              "label_target": target}
    kept = []
    for item in items:
        if item.platform not in PLATFORMS:
            raise ValueError(f"{name}: item {item.item_id} is on {item.platform!r}, not one of {', '.join(PLATFORMS)}")
        if item.item_id in own:
            counts["set_aside"] += 1
        elif cells is not None and cell_id_of(item) in own_cells:
            counts["set_aside_by_cell"] += 1
        elif item.item_id not in first:
            counts["unlabelled"] += 1
        else:
            kept.append(item)
    counts["evaluated"] = len(kept)
    if TEST_POOLS[name] == "cell":
        keys = [cell_id_of(item) for item in kept]
        lost = [item.item_id for item, key in zip(kept, keys) if key is None]
        if lost:
            raise ValueError(f"{name}: {len(lost)} items, {', '.join(lost[:3])} first, have no cell in their id "
                             "(syn-<cell>-<platform>), so a resample could not keep a cell's versions together")
    else:
        keys = [wildchat.user_of(item) for item in kept]
    units = {key: k for k, key in enumerate(dict.fromkeys(keys))}       # in pool order
    counts["units"] = len(units)
    predicted = model.predict_many(kept)
    reference, codes, repeat = {}, {}, {}
    for head, labels in HEADS.items():
        index = {label: k for k, label in enumerate(labels)}
        firsts = [getattr(first[item.item_id], head) for item in kept]
        seconds = [getattr(second[item.item_id], head) if item.item_id in second else None for item in kept]
        unknown = sorted({value for value in firsts + seconds if value is not None and value not in index})
        if unknown:
            raise ValueError(f"{name}: labels.jsonl gives {head} {', '.join(unknown)}, not among {', '.join(labels)}")
        reference[head] = np.array([index[value] for value in firsts], dtype=np.intp)
        codes[head] = np.array([index[value] for value in predicted[head]], dtype=np.intp)
        repeat[head] = np.array([-1 if value is None else index[value] for value in seconds], dtype=np.intp)
    return _Pool(name, counts, reference, codes, repeat,
                 np.array([PLATFORMS.index(item.platform) for item in kept], dtype=np.intp),
                 np.array([units[key] for key in keys], dtype=np.intp), len(units))


# Metrics and share errors

def _score(pool: _Pool, n_boot: int, rng: np.random.Generator) -> tuple[dict, dict]:
    """The pool's results: its counts and its metrics overall; in a pool broken down by platform (synthetic-test) also
    per platform, and the platform gaps. Then its confusion matrices, laid out the same way."""
    D = _differences(pool, pool.predicted, joint=True)
    point_all, point_groups = _share_errors(pool, D, np.ones((1, pool.n_units)))
    boot_all, boot_groups = _share_errors(pool, D, _resample(rng, pool.n_units, n_boot))
    found = {"unit": TEST_POOLS[pool.name], "counts": pool.counts}
    confusion = {}
    found["overall"], confusion["overall"] = _scope(pool, np.ones(len(pool.platform), dtype=bool), point_all[0],
                                                    *_intervals(boot_all))
    if pool.by_platform:
        found["platforms"], confusion["platforms"] = {}, {}
        for g, platform in enumerate(PLATFORMS):
            found["platforms"][platform], confusion["platforms"][platform] = _scope(
                pool, pool.platform == g, point_groups[g, 0], *_intervals(boot_groups[g]))
        point = _gaps(point_groups)[:, 0]
        low, high = _intervals(_gaps(boot_groups).transpose(1, 0, 2))
        found["gaps"] = {head: {label: {f"{PLATFORMS[i]}-{PLATFORMS[j]}": _interval(point[p], low[p], high[p], c)
                                        for p, (i, j) in enumerate(PAIRS)}
                                for label in labels for c in [_SINGLE.index((head, label))]}
                         for head, labels in HEADS.items()}
        found["mean_gap_width"] = _mean_width(low[:, :len(_SINGLE)], high[:, :len(_SINGLE)])
    return found, confusion


def _scope(pool: _Pool, mask: np.ndarray, point: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[dict, dict]:
    """The metrics of pool's items in mask, and their confusion matrices by head. point, low and high are the share
    errors of the columns _SINGLE then _JOINT, and their intervals."""
    n = int(mask.sum())
    found, confusion = {"n": n, "heads": {}, "joint": {}}, {}
    for head, labels in HEADS.items():
        k = len(labels)
        ref, pred, rep = pool.reference[head][mask], pool.predicted[head][mask], pool.repeat[head][mask]
        matrix = np.bincount(ref * k + pred, minlength=k * k).reshape(k, k)
        hits, rows, cols = np.diag(matrix), matrix.sum(axis=1), matrix.sum(axis=0)
        paired = rep >= 0
        found["heads"][head] = {
            "accuracy": _ratio(hits.sum(), n), "kappa": _kappa(ref, pred),
            "retest": {"pairs": int(paired.sum()), "kappa": _kappa(ref[paired], rep[paired])},
            "labels": {label: {"precision": _ratio(hits[j], cols[j]), "recall": _ratio(hits[j], rows[j]),
                               "reference_share": _ratio(rows[j], n), "model_share": _ratio(cols[j], n),
                               "share_error": _interval(point, low, high, _SINGLE.index((head, label)))}
                       for j, label in enumerate(labels)}}
        confusion[head] = matrix.tolist()
    reference, model = (np.bincount(_joint_codes(codes, mask), minlength=len(_JOINT))
                        for codes in (pool.reference, pool.predicted))
    for c, (intent, group) in enumerate(_JOINT):
        found["joint"].setdefault(intent, {})[group] = {
            "reference_share": _ratio(reference[c], n), "model_share": _ratio(model[c], n),
            "share_error": _interval(point, low, high, len(_SINGLE) + c)}
    return found, confusion


def _joint_codes(codes: dict[str, np.ndarray], mask=slice(None)) -> np.ndarray:
    """Each item's (intent, topic group) pair as its index in _JOINT."""
    return codes["intent"][mask] * len(HEADS["topic_group"]) + codes["topic_group"][mask]


def _differences(pool: _Pool, predicted: dict[str, np.ndarray], joint: bool) -> np.ndarray:
    """Each item's label indicators under predicted minus under the reference labels, float [n, K]: a column per label
    of _SINGLE, then, with joint, one per pair of _JOINT. A row's mean over items is the share errors."""
    def indicators(codes: dict[str, np.ndarray]) -> np.ndarray:
        parts = [np.eye(len(labels))[codes[head]] for head, labels in HEADS.items()]
        if joint:
            parts.append(np.eye(len(_JOINT))[_joint_codes(codes)])
        return np.hstack(parts)
    return indicators(predicted) - indicators(pool.reference)


def _share_errors(pool: _Pool, D: np.ndarray, counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """In each resample (a row of counts, each unit's count there, [B, n_units]), the mean of D's rows weighted by
    their units' counts: over all the pool's items [B, K], and within each group [n_groups, B, K]. NaN where a
    resample holds no item of the group."""
    sums = np.zeros((pool.n_groups, pool.n_units, D.shape[1]))
    np.add.at(sums, (pool.group, pool.unit), D)
    sizes = np.zeros((pool.n_groups, pool.n_units))
    np.add.at(sizes, (pool.group, pool.unit), 1.0)
    totals, weights = counts @ sums, sizes @ counts.T          # [n_groups, B, K] and [n_groups, B]
    return _divide(totals.sum(axis=0), weights.sum(axis=0)), _divide(totals, weights)


def _divide(totals: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """totals [..., K] / weights [...], NaN where the weight is 0."""
    return np.divide(totals, weights[..., None], out=np.full(totals.shape, np.nan), where=weights[..., None] > 0)


def _resample(rng: np.random.Generator, n_units: int, n_boot: int) -> np.ndarray:
    """n_boot resamples of n_units units drawn with replacement, as each unit's count in each: float [n_boot,
    n_units]."""
    if n_units == 0:
        return np.zeros((n_boot, 0))
    picks = rng.integers(0, n_units, size=(n_boot, n_units)) + n_units * np.arange(n_boot)[:, None]
    return np.bincount(picks.ravel(), minlength=n_boot * n_units).reshape(n_boot, n_units).astype(float)


def _gaps(by_group: np.ndarray) -> np.ndarray:
    """For each pair of PAIRS, the first platform's share errors minus the second's: by_group [4, ...] to
    [len(PAIRS), ...]."""
    return np.stack([by_group[i] - by_group[j] for i, j in PAIRS])


def _intervals(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The LOW-th and HIGH-th percentiles of each statistic over axis 0 (the resamples), over the resamples where it
    is defined (not NaN); NaN for a statistic defined in none."""
    flat = values.reshape(len(values), -1)
    low, high = np.full(flat.shape[1], np.nan), np.full(flat.shape[1], np.nan)
    defined = ~np.isnan(flat)
    whole = defined.all(axis=0)
    if whole.any():
        low[whole], high[whole] = np.percentile(flat[:, whole], [LOW, HIGH], axis=0)
    for k in np.flatnonzero(~whole & defined.any(axis=0)):
        low[k], high[k] = np.percentile(flat[defined[:, k], k], [LOW, HIGH])
    return low.reshape(values.shape[1:]), high.reshape(values.shape[1:])


def _within(low, high, x: float) -> bool:
    """Whether the interval [low, high] lies within +-x: both ends in [-x, x]. An end that is None or NaN does not."""
    return low is not None and high is not None and bool(-x - _TOL <= low and high <= x + _TOL)


def _interval(point: np.ndarray, low: np.ndarray, high: np.ndarray, c: int) -> dict:
    return {"estimate": _number(point[c]), "low": _number(low[c]), "high": _number(high[c])}


def _number(x) -> float | None:
    return None if np.isnan(x) else float(x)


def _ratio(a, b) -> float | None:
    return float(a / b) if b else None


def _kappa(a: np.ndarray, b: np.ndarray) -> float | None:
    """Cohen's kappa of a against b. None for no items, or when both give every item one and the same label: kappa is
    0 / 0 there, which stats.cohen_kappa calls 1 or 0."""
    if len(a) == 0 or len(np.union1d(a, b)) == 1:
        return None
    return cohen_kappa(a.tolist(), b.tolist())


# The bar

def _rules(pools: dict, n_bytes: int) -> list[dict]:
    """Each rule of the bar, checked on the reported intervals and kappas."""
    real, gaps = pools["real-test"]["overall"]["heads"], pools["synthetic-test"]["gaps"]
    rules = [_interval_rule("real_share_error", "real-test",
                            [({"head": head, "label": label}, real[head]["labels"][label]["share_error"])
                             for head, label in _SINGLE]),
             _interval_rule("platform_gap", "synthetic-test",
                            [({"head": head, "label": label, "pair": pair}, gaps[head][label][pair])
                             for head, label in _SINGLE for pair in gaps[head][label]])]
    for head in HEADS:
        for pool in TEST_POOLS:
            kappa, bar = pools[pool]["overall"]["heads"][head]["kappa"], BAR["kappa"][head]
            rules.append({"rule": "kappa", "pool": pool, "head": head, "bar": bar, "kappa": kappa,
                          "holds": kappa is not None and kappa >= bar - _TOL})
    rules.append({"rule": "max_bytes", "bar": BAR["max_bytes"], "bytes": n_bytes, "holds": n_bytes <= BAR["max_bytes"]})
    return rules


def _interval_rule(rule: str, pool: str, found: list[tuple[dict, dict]]) -> dict:
    """An interval rule over found, (where, interval) pairs: the intervals outside the bar, and the end farthest from
    zero."""
    bar = BAR[rule]
    outside = [where | {"low": interval["low"], "high": interval["high"]} for where, interval in found
               if not _within(interval["low"], interval["high"], bar)]
    ends = [(end, where) for where, interval in found for end in (interval["low"], interval["high"]) if end is not None]
    worst = max(ends, key=lambda found_end: abs(found_end[0]), default=None)
    return {"rule": rule, "pool": pool, "bar": bar, "intervals": len(found), "outside": outside,
            "worst": None if worst is None else worst[1] | {"end": worst[0]}, "holds": not outside}


# The unbiased model

def _unbiased_pass(pools: dict[str, _Pool], rng: np.random.Generator) -> dict:
    """The share of SIM_RUNS runs of an unbiased model that pass each interval rule, and both, under each coupling of
    COUPLINGS, with the mean width of the simulated gap intervals."""
    real, synthetic = pools["real-test"], pools["synthetic-test"]
    plans = {name: _plan(pool) for name, pool in pools.items()}
    held = {coupling: np.zeros((SIM_RUNS, 2), dtype=bool) for coupling in COUPLINGS}
    widths: dict[str, list] = {coupling: [] for coupling in COUPLINGS}
    for run in range(SIM_RUNS):
        # One real-test draw and one set of cell resamples serve both couplings, so that within a run they differ only
        # in how a cell's versions draw.
        low, high = _real_intervals(real, _simulate(real, plans["real-test"], "independent", rng),
                                    _resample(rng, real.n_units, SIM_BOOT))
        real_holds = all(_within(lo, hi, BAR["real_share_error"]) for lo, hi in zip(low, high))
        counts = _resample(rng, synthetic.n_units, SIM_BOOT)
        for coupling in COUPLINGS:
            low, high = _gap_intervals(synthetic, _simulate(synthetic, plans["synthetic-test"], coupling, rng), counts)
            held[coupling][run] = (real_holds,
                                   all(_within(lo, hi, BAR["platform_gap"]) for lo, hi in zip(low.ravel(), high.ravel())))
            widths[coupling].append(_mean_width(low, high))
    couplings = {}
    for coupling in COUPLINGS:
        shares = {"real_share_error": float(held[coupling][:, 0].mean()),
                  "platform_gap": float(held[coupling][:, 1].mean()), "both": float(held[coupling].all(axis=1).mean())}
        defined = [width for width in widths[coupling] if width is not None]
        couplings[coupling] = {"pass_share": shares, "meets_target": shares["both"] >= PASS_TARGET,
                               "mean_gap_width": sum(defined) / len(defined) if defined else None}
    disagreement: dict = {}
    for name, plan in plans.items():
        for head, groups in plan.items():
            for code, _, d, _ in groups:
                disagreement.setdefault(name, {}).setdefault(PLATFORMS[code], {})[head] = d
    return {"runs": SIM_RUNS, "resamples": SIM_BOOT, "target": PASS_TARGET, "disagreement": disagreement,
            "couplings": couplings}


def _plan(pool: _Pool) -> dict[str, list[tuple[int, np.ndarray, float, np.ndarray]]]:
    """For each head, the platforms the pool's items are on, in PLATFORMS order, each as (its index in PLATFORMS, its
    items' mask, d, p): the model's disagreement rate with the reference labels there, and the reference shares."""
    plan: dict = {}
    for head, labels in HEADS.items():
        plan[head] = []
        for code in range(len(PLATFORMS)):
            mask = pool.platform == code
            if mask.any():
                reference = pool.reference[head][mask]
                plan[head].append((code, mask, float(np.mean(pool.predicted[head][mask] != reference)),
                                   np.bincount(reference, minlength=len(labels)) / len(reference)))
    return plan


def _simulate(pool: _Pool, plan: dict, coupling: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """One run's unbiased predictions for the pool's items, by head (plan as _plan gives it). "independent": each item
    draws its own u and v. "shared": each unit (a cell) draws one u and one v per head, which all its items use."""
    if coupling not in COUPLINGS:
        raise ValueError(f"coupling {coupling!r}: one of {', '.join(COUPLINGS)}")
    simulated = {}
    for head in HEADS:
        codes = pool.reference[head].copy()
        if coupling == "shared":
            u, v = rng.random(pool.n_units), rng.random(pool.n_units)
        for _, mask, d, shares in plan[head]:
            if coupling == "shared":
                own_u, own_v = u[pool.unit[mask]], v[pool.unit[mask]]
            else:
                own_u, own_v = rng.random(int(mask.sum())), rng.random(int(mask.sum()))
            codes[mask] = _unbiased(pool.reference[head][mask], d, shares, own_u, own_v)
        simulated[head] = codes
    return simulated


def _unbiased(reference: np.ndarray, d: float, shares: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """reference, each label replaced where u is below r = min(1, d / (1 - sum shares^2)) by the label at v of shares'
    inverse CDF (labels in HEADS order), its own label included. With u and v uniform this is a model with no bias:
    every expected share is the reference share, and the expected disagreement with reference is d (at most
    1 - sum shares^2, where r reaches 1)."""
    spread = 1.0 - float(np.sum(np.square(shares)))     # the chance that a draw from shares differs from another
    r = 0.0 if spread <= 0 else min(1.0, d / spread)
    # A v at or past the last cumulative share (which float rounding can put below 1) takes the last label with a
    # share, so a label with no share is never drawn.
    drawn = np.minimum(np.searchsorted(np.cumsum(shares), v, side="right"), np.flatnonzero(shares > 0)[-1])
    return np.where(u < r, drawn, reference)


def _real_intervals(pool: _Pool, predicted: dict[str, np.ndarray], counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The intervals of the pool's share errors over all its items, for these predictions (head to codes) and these
    resamples: low and high, one per label of _SINGLE."""
    boot, _ = _share_errors(pool, _differences(pool, predicted, joint=False), counts)
    return _intervals(boot)


def _gap_intervals(pool: _Pool, predicted: dict[str, np.ndarray], counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The intervals of a pool's platform gaps, for these predictions and these resamples: low and high, each
    [len(PAIRS), len(_SINGLE)]."""
    _, by_group = _share_errors(pool, _differences(pool, predicted, joint=False), counts)
    return _intervals(_gaps(by_group).transpose(1, 0, 2))


def _mean_width(low: np.ndarray, high: np.ndarray) -> float | None:
    """The mean width of the intervals whose ends are defined; None when none is."""
    widths = (high - low)[~(np.isnan(low) | np.isnan(high))]
    return float(widths.mean()) if widths.size else None


# The report

def write_report(result: dict, folder: Path) -> Path:
    """Write report.md, metrics.json (result without the confusion matrices) and confusion.json (the matrices) into
    folder, and return report.md's path. Every text is made before any file is written, so a result that holds NaN
    (json refuses it) writes nothing."""
    metrics = {key: value for key, value in result.items() if key != "confusion"}
    confusion = {"classifier_version": result["model"]["classifier_version"], "rows": "reference", "columns": "model",
                 "labels": {head: list(labels) for head, labels in HEADS.items()}, "pools": result["confusion"]}
    texts = {"report.md": _markdown(result), "metrics.json": _json(metrics), "confusion.json": _json(confusion)}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder / "report.md"


def _json(value) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def verdict(result: dict) -> str:
    version = result["model"]["classifier_version"]
    if result["passes"]:
        return f"v{version} passes the bar."
    return f"v{version} fails the bar: {'; '.join(what for what, _, _, holds in bar_rows(result) if not holds)}."


def bar_rows(result: dict) -> list[tuple[str, str, str, bool]]:
    """Each rule of result as (what, what it needs, what was found, whether it holds), for the report and the CLI."""
    rows = []
    for rule in result["rules"]:
        if rule["rule"] in ("real_share_error", "platform_gap"):
            what = (f"real-test share error ({len(_SINGLE)} labels)" if rule["rule"] == "real_share_error"
                    else f"synthetic-test platform gap ({len(_SINGLE)} labels, {len(PAIRS)} pairs)")
            rows.append((what, f"each 90% interval within ±{100 * rule['bar']:g} points", _worst(rule), rule["holds"]))
        elif rule["rule"] == "kappa":
            rows.append((f"{_name(rule['head'])} kappa, {rule['pool']}", f"at least {rule['bar']:.2f}",
                         _kappa_text(rule["kappa"]), rule["holds"]))
        else:
            rows.append(("model file size", f"at most {rule['bar']:,} bytes", f"{rule['bytes']:,} bytes", rule["holds"]))
    return rows


# How the report (first) and the CLI (second) name each coupling.
_COUPLING_NAMES = {"independent": ("independently (lower bound)", "independent draws"),
                   "shared": ("together (upper bound)", "draws shared within a cell")}


def unbiased_lines(result: dict) -> list[str]:
    """The unbiased simulation in two lines, for the CLI: each coupling's pass shares, then the mean gap widths."""
    found = result["unbiased"]
    shares = [f"{_COUPLING_NAMES[coupling][1]} {_percent(share['real_share_error'])} / {_percent(share['platform_gap'])} "
              f"/ {_percent(share['both'])}, {'met' if values['meets_target'] else 'not met'}"
              for coupling, values in found["couplings"].items() for share in [values["pass_share"]]]
    widths = [f"with {_COUPLING_NAMES[coupling][1]} {_points(values['mean_gap_width'])}"
              for coupling, values in found["couplings"].items()]
    return [f"Unbiased model, {found['runs']} runs of {found['resamples']} resamples (real-test share errors / platform "
            f"gaps / both, then whether both reach {found['target']:.0%}): {'; '.join(shares)}.",
            f"Mean width of the {len(_SINGLE) * len(PAIRS)} platform-gap intervals: the model "
            f"{_points(result['pools']['synthetic-test']['mean_gap_width'])} points; unbiased {', '.join(widths)}."]


def _unbiased_section(result: dict) -> list[str]:
    found = result["unbiased"]
    rows = [[_COUPLING_NAMES[coupling][0], _percent(share["real_share_error"]), _percent(share["platform_gap"]),
             _percent(share["both"]), "yes" if values["meets_target"] else "no", _width(values["mean_gap_width"])]
            for coupling, values in found["couplings"].items() for share in [values["pass_share"]]]
    return [f"A model with no bias, at the measured disagreement rates, was simulated in {found['runs']} runs of "
            f"{found['resamples']} resamples each, to show whether the test sets are large enough for such a model to "
            "pass; the verdict above is the model's alone. A cell's platform versions draw the simulated errors either "
            "independently or together, which bound what a real model's errors do:", "",
            *_table(["A cell's versions draw their errors", "Real-test share errors", "Platform gaps", "Both",
                     f"Both in at least {found['target']:.0%}", "Mean gap interval width"], rows), "",
            f"The model's own {len(_SINGLE) * len(PAIRS)} platform-gap intervals are "
            f"{_width(result['pools']['synthetic-test']['mean_gap_width'])} wide on average.", ""]


def _worst(rule: dict) -> str:
    worst = rule["worst"]
    if worst is None:
        return "no interval could be computed"
    where = f"{_name(worst['head'])} {worst['label']}" + (f", {_pair(worst['pair'])}" if "pair" in worst else "")
    text = f"worst end {_signed(worst['end'])} points ({where})"
    return f"{len(rule['outside'])} of {rule['intervals']} outside; {text}" if rule["outside"] else text


def _markdown(result: dict) -> str:
    model = result["model"]
    lines = [f"# Classifier v{model['classifier_version']} on the test pools", "", verdict(result), "",
             f"Model file `{model['file']}`: base {model['base']}, {model['bytes']:,} bytes, sha256 {model['sha256']}. "
             f"Reference labels: each item's first label. Intervals: the {LOW}th to {HIGH}th percentile of "
             f"{result['n_boot']:,} bootstrap resamples (seed {result['seed']}); {_units(result)}, each with all its "
             "evaluated items. Shares and share errors are in percentage points.", "",
             "## The bar", "",
             *_table(["Rule", "Needs", "Found", "Holds"],
                     [[what, needs, found, "yes" if holds else "no"] for what, needs, found, holds in bar_rows(result)]),
             "", *_unbiased_section(result), *_items(result)]
    for head in HEADS:
        lines += _head(result, head)
    return "\n".join(lines + _joint(result)) + "\n"


def _units(result: dict) -> str:
    """What each pool's resamples draw: "real-test resamples its 2,123 users and synthetic-test its 1,000 cells"."""
    return " and ".join(f"{name} {'resamples its ' if k == 0 else 'its '}{_count(pool['counts']['units'], pool['unit'])}"
                        for k, (name, pool) in enumerate(result["pools"].items()))


def _items(result: dict) -> list[str]:
    rows, notes = [], []
    for name, pool in result["pools"].items():
        c = pool["counts"]
        rows.append([name, f"{c['items']:,}", f"{c['evaluated']:,}", f"{c['set_aside'] + c['set_aside_by_cell']:,}",
                     f"{c['unlabelled']:,}"])
        if c["cells_set_aside"]:
            notes.append(f"{name}: {_count(c['cells_set_aside'], 'cell')} set aside in {c['cells_pool']}, which leaves "
                         f"out {_count(c['set_aside_by_cell'], 'item')} of {name} (counted as set aside).")
        target = c["label_target"]
        if c["unlabelled"] and type(target) is int and c["first_labels"] >= target:
            notes.append(f"{name}: {c['label_phase']} stops at {target:,} first labels (train/config/phases.json), so "
                         f"its {_count(c['unlabelled'], 'unlabelled item')} {'was' if c['unlabelled'] == 1 else 'were'} "
                         "never sent, by design.")
        elif c["unlabelled"] and type(target) is int:
            notes.append(f"{name}: {target - c['first_labels']:,} first labels short of {c['label_phase']}'s target "
                         f"of {target:,}.")
        elif c["unlabelled"]:
            notes.append(f"{name}: {_count(c['unlabelled'], 'item')} without a first label.")
    return ["## Items", "", *_table(["Pool", "Items", "Labelled and evaluated", "Set aside", "Unlabelled"], rows), "",
            *[f"- {note}" for note in notes], *([""] if notes else [])]


def _head(result: dict, head: str) -> list[str]:
    labels = HEADS[head]
    scopes = [(name, name, pool["overall"]) for name, pool in result["pools"].items()]
    scopes += [(f"{name} {platform}", platform, scope) for name, pool in result["pools"].items()
               for platform, scope in pool.get("platforms", {}).items()]
    columns = ["Label", *(column for _, column, _ in scopes)]

    def by_label(cell) -> list[list[str]]:
        return [[label, *(cell(scope["heads"][head]["labels"][label]) for _, _, scope in scopes)] for label in labels]

    lines = [f"## {_name(head).capitalize()}", "",
             *_table(["Scope", "Items", "Accuracy", "Kappa", "Labeller test-retest kappa (pairs)"],
                     [[title, f"{scope['n']:,}", _percent(found["accuracy"]), _kappa_text(found["kappa"]),
                       f"{_kappa_text(found['retest']['kappa'])} ({found['retest']['pairs']:,})"]
                      for title, _, scope in scopes for found in [scope["heads"][head]]]),
             "", "The platform columns below are synthetic-test's platforms.", "",
             "Reference share / model share:", "",
             *_table(columns, by_label(lambda found: f"{_points(found['reference_share'])} / "
                                                     f"{_points(found['model_share'])}")),
             "", "Share error with its 90% interval:", "",
             *_table(columns, by_label(lambda found: _interval_text(found["share_error"]))),
             "", "Precision / recall:", "",
             *_table(columns, by_label(lambda found: f"{_fraction(found['precision'])} / {_fraction(found['recall'])}"))]
    for name, pool in result["pools"].items():
        if "gaps" in pool:
            bar = result["bar"]["platform_gap"]
            pairs = list(pool["gaps"][head][labels[0]])
            lines += ["", f"Platform gaps on {name} (share error on the first platform minus on the second) with "
                          f"their 90% intervals; * marks an interval outside ±{100 * bar:g} points, judged before "
                          "rounding:", "",
                      *_table(["Label", *map(_pair, pairs)],
                              [[label, *(_interval_text(gap) + ("" if _within(gap["low"], gap["high"], bar) else " *")
                                         for gap in (pool["gaps"][head][label][pair] for pair in pairs))]
                               for label in labels])]
    for name in result["pools"]:
        matrix = result["confusion"][name]["overall"][head]
        lines += ["", f"Confusion matrix, {name} (rows: reference label; columns: model label; per platform in "
                      "confusion.json):", "",
                  *_table(["Reference", *labels], [[label, *map(str, row)] for label, row in zip(labels, matrix)])]
    return lines + [""]


def _joint(result: dict) -> list[str]:
    lines = ["## Topic group by intent", "",
             "Reference share / model share of each intent and topic group together. Reported, not gated; per "
             "platform and with intervals in metrics.json.", ""]
    for name, pool in result["pools"].items():
        joint = pool["overall"]["joint"]
        lines += [f"{name}:", "",
                  *_table(["Intent", *HEADS["topic_group"]],
                          [[intent, *(f"{_points(joint[intent][group]['reference_share'])} / "
                                      f"{_points(joint[intent][group]['model_share'])}" for group in HEADS["topic_group"])]
                           for intent in HEADS["intent"]]), ""]
    return lines[:-1]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows)]


def _name(head: str) -> str:
    return head.replace("_", " ")


def _pair(pair: str) -> str:
    return pair.replace("-", " - ")


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def _points(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _signed(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def _interval_text(interval: dict) -> str:
    if interval["low"] is None or interval["high"] is None:
        return _signed(interval["estimate"])
    return f"{_signed(interval['estimate'])} [{_signed(interval['low'])}, {_signed(interval['high'])}]"


def _width(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f} points"


def _percent(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.1%}"


def _fraction(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.2f}"


def _kappa_text(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.3f}"
