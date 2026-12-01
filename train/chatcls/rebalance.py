"""Rebalancing: one shift per head, the same for every chat, so that the shares of the labels the model picks match
the reference shares.

A head's intercepts are not penalized, so its mean probability for each label already matches the label's training
share. Taking each message's most likely label still favours the common labels and starves the rare ones: v1 gives
42.3% of real-test's WildChat messages the label writing, against 33.9% in the reference labels. A vector d added to a
head's logits moves its decision boundaries without refitting it. Adding the same number to every logit changes no
label, so d is kept at mean 0.

fit_shift searches for d on train_model._predict's rule (each row's argmax, the first label on a tie), so the shares
it matches are the ones the model gives. The search is a damped fixed point on the log ratio of the target shares to
the current ones: a label picked too often loses logit, and one picked too rarely gains it. The shares move a row at
a time, so the search can circle short of its tolerance; it returns the best d it saw.
"""

import numpy as np

SHIFT_TOL = 0.002     # the search stops once every label's share is within this of its target
SHIFT_STEP = 0.5      # each step moves d by this times the log ratio of target to current shares
SHIFT_ITERS = 2000    # the cap on steps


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

    Z holds n rows of k logits. Each step adds SHIFT_STEP times log(target / shares) to d, with a share of 0 counted
    as half a row so that its log stays finite, and centres d. The search stops once the residual is at most tol, or
    after max_iter steps, and returns the best d it saw (d = 0 included) with its residual, which can be above tol.
    Raises ValueError for a target that is not k shares, each above 0 (the step takes their log), summing to 1 within
    1e-9.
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
    best_d, best_gap = d, _shares_and_gap(Z, d, target)[1]
    for _ in range(max_iter):
        q, gap = _shares_and_gap(Z, d, target)
        if gap < best_gap:
            best_d, best_gap = d, gap
        if gap <= tol:
            break
        d = d + SHIFT_STEP * (np.log(target) - np.log(np.maximum(q, 1 / (2 * n))))
        d = d - d.mean()
    return best_d, best_gap


def _shares_and_gap(Z: np.ndarray, d: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """The top-label shares of Z + d, and their largest absolute gap to target."""
    q = label_shares(top_labels(Z + d), len(target))
    return q, float(np.abs(q - target).max())
