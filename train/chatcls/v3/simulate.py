"""Simulations that size v3's test sets before they are made: how often a model with no bias passes the platform-gap
rule on n matched synthetic cells (gap_pass) and WildChat's share-error rule (share_pass), and the synthetic test size
the pilot proposes within what the budget lines have left (size_synthetic_test).

Both use v1's unbiased model (chatcls.evaluate._unbiased): each prediction is its reference label, replaced where a
uniform u is below r = min(1, d / (1 - sum(shares**2))) by a draw from shares, its own label included, so every expected
share is the reference share and the expected disagreement is d. Each version of a cell draws its own u and v (v1's
"independent" coupling: errors never cancel in a gap, the lower bound on the pass share). Intervals are v1's: the 5th to
the 95th percentile over bootstrap resamples (evaluate._resample, evaluate._intervals) of cells or of users. Labels are
indexes into shares, which follow labels.MAIN_LABELS.
"""

import math

import numpy as np

from chatcls import evaluate
from chatcls.taxonomy import PLATFORMS

SIZES = (1000, 1260, 1500, 1760, 2000)    # cells, whole rounds of 20 as v3-cells --split test takes them
PASS_TARGET = evaluate.PASS_TARGET         # 0.8, as v1 sized its test sets
MARGIN = 1.25                              # a line must have 25% more left than a size's projected cost


class NoAffordableSize(ValueError):
    """No synthetic test size is affordable. table holds every size's row, so a report can still show it."""

    def __init__(self, message: str, table: list[dict]):
        super().__init__(message)
        self.table = table


def gap_pass(shares: np.ndarray, d: float, n_cells: int, *, runs: int = 200, boot: int = 500, seed: int = 0,
             margin: float = 0.05) -> dict:
    """The share of runs in which an unbiased model with disagreement d passes the gap rule on n_cells matched cells:
    every label's gap, for each of the 6 pairs of platforms, has its 90% interval within +-margin; and the intervals'
    mean width, over the runs.

    A run draws each cell's reference label from shares, shared by its four versions, and each version's prediction by
    v1's unbiased model; then resamples the cells. Every cell has all four versions, so a platform's share error in a
    resample is the count-weighted mean of its versions' differences over the n_cells cells drawn. Raises ValueError for
    shares that are not a distribution, a d outside 0 to 1, or counts below 1."""
    p = _distribution(shares)
    _check(d, n_cells, runs, boot)
    rng = np.random.default_rng(seed)
    eye, held, widths = np.eye(len(p)), 0, []
    for _ in range(runs):
        reference = rng.choice(len(p), size=n_cells, p=p)
        versions = [eye[evaluate._unbiased(reference, d, p, rng.random(n_cells), rng.random(n_cells))] - eye[reference]
                    for _ in PLATFORMS]
        gaps = np.stack([versions[i] - versions[j] for i, j in evaluate.PAIRS], axis=1)       # [cells, pairs, labels]
        counts = evaluate._resample(rng, n_cells, boot)                                       # [boot, cells]
        boots = (counts @ gaps.reshape(n_cells, -1) / n_cells).reshape(boot, *gaps.shape[1:])
        held, width = _tally(boots, margin, held)
        widths.append(width)
    return {"pass_share": held / runs, "mean_width": float(np.mean(widths))}


def share_pass(shares: np.ndarray, d: float, n_items: int, *, per_user: int = 2, runs: int = 200, boot: int = 500,
               seed: int = 0, margin: float = 0.03) -> dict:
    """WildChat's rule (the bar's second): the share of runs in which an unbiased model with disagreement d has every
    label's share error within +-margin on n_items messages, users of per_user messages each (the last one may have
    fewer), users resampled whole; and the intervals' mean width. Each message draws its reference and its prediction on
    its own. Raises ValueError as gap_pass does, and for per_user below 1."""
    p = _distribution(shares)
    _check(d, n_items, runs, boot)
    if isinstance(per_user, bool) or not isinstance(per_user, int) or per_user < 1:
        raise ValueError(f"per_user {per_user!r}: give a whole number from 1")
    rng = np.random.default_rng(seed)
    eye, held, widths = np.eye(len(p)), 0, []
    user = np.arange(n_items) // per_user
    n_users = int(user[-1]) + 1
    sizes = np.bincount(user, minlength=n_users).astype(float)
    for _ in range(runs):
        reference = rng.choice(len(p), size=n_items, p=p)
        errors = eye[evaluate._unbiased(reference, d, p, rng.random(n_items), rng.random(n_items))] - eye[reference]
        by_user = np.stack([np.bincount(user, weights=errors[:, k], minlength=n_users) for k in range(len(p))], axis=1)
        counts = evaluate._resample(rng, n_users, boot)
        boots = (counts @ by_user) / (counts @ sizes)[:, None]                                # [boot, labels]
        held, width = _tally(boots, margin, held)
        widths.append(width)
    return {"pass_share": held / runs, "mean_width": float(np.mean(widths))}


def _tally(boots: np.ndarray, margin: float, held: int) -> tuple[int, float]:
    """held, plus 1 when every statistic's 90% interval over the resamples (axis 0) lies within +-margin; and the
    intervals' mean width."""
    low, high = evaluate._intervals(boots)
    within = all(evaluate._within(lo, hi, margin) for lo, hi in zip(low.ravel(), high.ravel()))
    return held + within, evaluate._mean_width(low, high)


def _distribution(shares) -> np.ndarray:
    p = np.asarray(shares, dtype=float)
    if p.ndim != 1 or not len(p) or not np.all(np.isfinite(p)) or np.any(p < 0) or not math.isclose(p.sum(), 1.0):
        raise ValueError(f"shares {shares!r}: give each label's share, none below 0, adding up to 1")
    return p / p.sum()


def _check(d: float, n: int, runs: int, boot: int) -> None:
    if isinstance(d, bool) or not isinstance(d, (int, float)) or not 0 <= d <= 1:
        raise ValueError(f"d {d!r}: the disagreement rate is a number from 0 to 1")
    for name, value in (("the number of cells or messages", n), ("runs", runs), ("boot", boot)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} {value!r}: give a whole number from 1")


def size_synthetic_test(*, shares, d: float, cost_per_cell: float, cost_per_message: dict[int, float],
                        line_left: dict[int, float], other_messages: int, test_dev_messages: int, split_rate: float,
                        sizes=SIZES) -> dict:
    """The synthetic test's size in cells: per size, gap_pass at its defaults and what each line would need; then the
    pick.

    A size n is affordable when each line can pay for it with MARGIN to spare, from what it has left (line_left): line 4
    Haiku writing the n cells (n * cost_per_cell); lines 2 and 5 the two votes on every message, other_messages and the
    test's 4 * n versions; line 6 the deciding votes on the test and dev messages' splits, (test_dev_messages + 4 * n) *
    split_rate. Training splits need not fit on line 6: they fall back to their two votes. cost_per_message gives lines
    2, 5 and 6 their cost a message.

    The pick is the smallest size whose pass share reaches PASS_TARGET if it is affordable, else the largest affordable
    size. Returns {"table": a row a size, {cells, pass_share, mean_width, needs (dollars per line, margin included),
    short (the lines that cannot pay), affordable}, "pick", "why"}. Raises NoAffordableSize, a ValueError that holds
    the table, when no size is affordable, which is when the smallest (1,000 cells by default) is not, since every cost
    grows with n; and ValueError for sizes that are not whole numbers from 1, in increasing order."""
    if not sizes or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in sizes) \
            or list(sizes) != sorted(set(sizes)):
        raise ValueError(f"sizes {sizes!r}: give whole numbers of cells from 1, in increasing order")
    table = []
    for n in sizes:
        needs = {4: n * cost_per_cell * MARGIN,
                 2: (other_messages + 4 * n) * cost_per_message[2] * MARGIN,
                 5: (other_messages + 4 * n) * cost_per_message[5] * MARGIN,
                 6: (test_dev_messages + 4 * n) * split_rate * cost_per_message[6] * MARGIN}
        short = [line for line, need in needs.items() if need > line_left[line]]
        table.append({"cells": n, **gap_pass(shares, d, n), "needs": {str(line): need for line, need in needs.items()},
                      "short": short, "affordable": not short})
    affordable = [row for row in table if row["affordable"]]
    if not affordable:
        first = table[0]
        raise NoAffordableSize(f"no synthetic test size is affordable: {first['cells']:,} cells, the smallest, needs more "
                               f"than line{'s' if len(first['short']) > 1 else ''} {_lines(first['short'])} "
                               f"{'have' if len(first['short']) > 1 else 'has'} left", table)
    passing = next((row for row in table if row["pass_share"] >= PASS_TARGET), None)
    target = f"{PASS_TARGET:.0%} of runs"
    if passing is not None and passing["affordable"]:
        pick = passing
        why = (f"{pick['cells']:,} cells is the smallest size whose simulated gaps pass in at least {target} "
               f"({pick['pass_share']:.0%}), and every line can afford it")
    else:
        pick = affordable[-1]
        if passing is None:
            why = f"no size passes in {target}; {pick['cells']:,} cells is the largest the lines can afford"
        else:
            why = (f"{passing['cells']:,} cells is the smallest size that passes in {target}, but line"
                   f"{'s' if len(passing['short']) > 1 else ''} {_lines(passing['short'])} cannot afford it; "
                   f"{pick['cells']:,} cells is the largest affordable size ({pick['pass_share']:.0%})")
    return {"table": table, "pick": pick["cells"], "why": why}


def _lines(lines: list[int]) -> str:
    names = [str(line) for line in lines]
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"
