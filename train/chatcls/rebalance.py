"""Rebalancing: one shift per head, the same for every chat, so that the shares of the labels the model picks match
the reference shares.

A head's intercepts are not penalized, so its mean probability for each label already matches the label's training
share. Taking each message's most likely label still favours the common labels and starves the rare ones: v1 gives
42.3% of real-test's WildChat messages the label writing, against 33.9% in the reference labels. A vector d added to a
head's logits moves its decision boundaries without refitting it. Adding the same number to every logit changes no
label, so d is kept at mean 0.

fit_shift searches for d on train_model._predict's rule (each row's argmax, the first label on a tie), so the shares
it matches are the ones the model gives. Each step moves d along the log ratio of the target shares to the current
ones: a label picked too often loses logit, and one picked too rarely gains it. The shares move a row at a time, so
the search can circle short of its tolerance; it returns the best d it saw.

The step's size adapts, since no fixed size suits every head. Logits that vary little from row to row (a strongly
regularized head) need a small step, or each step moves most rows at once and the search circles; logits that vary a
lot need a large one, or most steps move no row. So the step doubles after a look that moved no row, and halves,
from the last accepted look, after a look that overshot.

A look overshoots when phi(d) = mean_i max_j (Z_ij + d_j) - target . d rises above the largest phi of the last
SHIFT_MEMORY accepted looks. phi is convex, unchanged by centring d (the target sums to 1), and its slope is the shares
minus the target. The step lowers a label's logit when its share is above its target and raises it when below, so it
points downhill on phi and a short enough step lowers phi (the floor breaks this only for a label with no row and a
target under half a row). The gap is not the test because it can rise for a while on the way to the target: the rows
an over-picked label sheds go first to a common label already over its target, and a search that backed off whenever
the gap rose stalled there. phi may rise within the window so that the search can cross phi's kinks, where any step
along the same direction raises it.
"""

from collections import deque

import numpy as np

SHIFT_TOL = 0.002     # the search stops once every label's share is within this of its target
SHIFT_STEP = 0.5      # the first step: d moves by this times the log ratio of target to current shares
SHIFT_STEP_MAX = 4.0  # the largest step
SHIFT_ITERS = 2000    # the cap on steps
SHIFT_MEMORY = 10     # a look overshoots when its phi is above the largest phi of the last this many accepted looks


def label_shares(predicted: np.ndarray, k: int) -> np.ndarray:
    """The share of each label index 0..k-1 among predicted."""
    return np.bincount(predicted, minlength=k) / len(predicted)


def top_labels(Z: np.ndarray) -> np.ndarray:
    """Each row's most likely label index, the first on a tie, as train_model._predict takes it."""
    return np.argmax(Z, axis=1)


def fit_shift(Z: np.ndarray, target: np.ndarray, tol: float = SHIFT_TOL,
              max_iter: int = SHIFT_ITERS) -> tuple[np.ndarray, float]:
    """A shift d [k], with mean 0, that brings the top-label shares of Z + d to target, and its residual: the largest
    absolute gap between those shares and target.

    Z holds n rows of k logits. Each step adds step times log(target / shares) to d, with a share of 0 counted as half
    a row so that its log stays finite, and centres d. The step starts at SHIFT_STEP and doubles (up to
    SHIFT_STEP_MAX) after a look that moved no row. After a look that overshot (the module docstring says when), the
    search goes back to the last accepted look and halves the step. It stops once the residual is at most tol, or after
    max_iter steps, and returns the best d it saw (d = 0 included) with its residual, which can be above tol. Raises
    ValueError for a target that is not k shares, each above 0 (the step takes their log), summing to 1 within 1e-9.
    """
    n, k = Z.shape
    target = np.asarray(target, dtype=float)
    if target.shape != (k,):
        raise ValueError(f"the target has shape {target.shape}, but Z has {k} labels")
    # Written so that a NaN share fails the checks too.
    if not np.all(target > 0):
        raise ValueError("every target share must be above 0, since the search takes its log")
    if not abs(target.sum() - 1) <= 1e-9:
        raise ValueError(f"the target shares sum to {target.sum()}, not 1")
    d = np.zeros(k)
    q, gap, phi = _look(Z, d, target)
    best_d, best_gap = d, gap
    # The last accepted look, and the phi of the latest accepted looks.
    here_d, here_q, recent = d, q, deque([phi], maxlen=SHIFT_MEMORY)
    step, previous = SHIFT_STEP, None
    for _ in range(max_iter):
        q, gap, phi = _look(Z, d, target)
        if gap < best_gap:
            best_d, best_gap = d, gap
        if gap <= tol:
            break
        if phi > max(recent):
            d, q = here_d, here_q
            step /= 2
        else:
            if previous is not None and np.array_equal(q, previous):
                step = min(2 * step, SHIFT_STEP_MAX)
            here_d, here_q = d, q
            recent.append(phi)
        previous = q
        d = d + step * (np.log(target) - np.log(np.maximum(q, 1 / (2 * n))))
        d = d - d.mean()
    return best_d, best_gap


def _look(Z: np.ndarray, d: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The top-label shares of Z + d, their largest absolute gap to target, and phi at d."""
    logits = Z + d
    q = label_shares(top_labels(logits), len(target))
    return q, float(np.abs(q - target).max()), float(logits.max(axis=1).mean() - target @ d)
