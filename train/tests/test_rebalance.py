"""Rebalancing: the label shares, the top labels and the search for a shift. The logits are seeded or written by hand,
and every expected share and gap is counted here with plain numpy, not with the module's helpers."""

import numpy as np
import pytest

from chatcls import rebalance


def logits() -> np.ndarray:
    """1,000 seeded rows of 3 logits, label 0 lifted by 1.2 so that it is the top label of about 70% of them."""
    Z = np.random.default_rng(20261201).standard_normal((1000, 3))
    Z[:, 0] += 1.2
    return Z


def gap(Z: np.ndarray, d: np.ndarray, target: np.ndarray) -> float:
    """The largest absolute gap between the top-label shares of Z + d and target."""
    shares = np.bincount(np.argmax(Z + d, axis=1), minlength=Z.shape[1]) / len(Z)
    return float(np.abs(shares - target).max())


def spread_logits(rng: np.random.Generator, s: float, k: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """n rows of k head-like logits at spread s (label 0 common, the last label rare), and a target unrelated to them:
    a Dirichlet(2) draw with each share floored at 0.01, then renormalized. The task 2 review's generator."""
    Z = s * rng.standard_normal((n, k)) + s * np.linspace(1.0, -1.0, k)
    target = np.maximum(rng.dirichlet(np.full(k, 2.0)), 0.01)
    return Z, target / target.sum()


def test_label_shares_count_each_label():
    assert rebalance.label_shares(np.array([0, 0, 2]), 3).tolist() == [2 / 3, 0, 1 / 3]
    # A label above every predicted one still gets its share, 0.
    assert rebalance.label_shares(np.array([1]), 3).tolist() == [0, 1, 0]


def test_top_labels_take_the_first_label_on_a_tie():
    Z = np.array([[1.0, 1.0, 0.0], [0.0, 2.0, 2.0], [3.0, 0.0, 3.0]])
    assert rebalance.top_labels(Z).tolist() == [0, 1, 0]


def test_a_shift_brings_the_top_label_shares_to_the_target():
    Z, target = logits(), np.array([0.4, 0.3, 0.3])
    assert 0.65 < np.mean(np.argmax(Z, axis=1) == 0) < 0.75
    d, residual = rebalance.fit_shift(Z, target)
    assert residual <= 0.002
    assert residual == pytest.approx(gap(Z, d, target), abs=1e-12)
    assert abs(d.mean()) < 1e-12


@pytest.mark.parametrize("s", [0.1, 0.3])
@pytest.mark.parametrize("k, n", [(4, 500), (4, 2400), (10, 500), (10, 2400)])
def test_low_spread_logits_still_reach_the_target(s, k, n):
    # Logits that vary little from row to row, as a strongly regularized head gives. A step of 0.5 moves most rows at
    # once, so a fixed step circles until the cap; at 0.1, so does a search that halves its step where it overshot
    # instead of going back.
    rng = np.random.default_rng([20261201, k, n, round(10 * s)])
    for _ in range(3):
        Z, target = spread_logits(rng, s, k, n)
        d, residual = rebalance.fit_shift(Z, target)
        assert residual <= rebalance.SHIFT_TOL
        assert residual == pytest.approx(gap(Z, d, target), abs=1e-12)


@pytest.mark.parametrize("s", [30.0, 300.0])
@pytest.mark.parametrize("k, n", [(4, 500), (4, 2400), (10, 500), (10, 2400)])
def test_high_spread_logits_still_reach_the_target(s, k, n):
    # Logits that vary a lot from row to row: a step of 0.5 moves few rows, so at 300 a step that never grows reaches
    # the cap first.
    rng = np.random.default_rng([20261201, k, n, round(10 * s)])
    for _ in range(3):
        Z, target = spread_logits(rng, s, k, n)
        d, residual = rebalance.fit_shift(Z, target)
        assert residual <= rebalance.SHIFT_TOL
        assert residual == pytest.approx(gap(Z, d, target), abs=1e-12)


def test_the_search_lets_phi_rise_to_cross_a_kink():
    # A draw, found by search, on which a search that backs off at any rise of phi (a window of 1 look) stalls at
    # 0.0024.
    Z, target = spread_logits(np.random.default_rng([20261201, 4, 500, 100, 3]), 10.0, 4, 500)
    d, residual = rebalance.fit_shift(Z, target)
    assert residual <= rebalance.SHIFT_TOL
    assert residual == pytest.approx(gap(Z, d, target), abs=1e-12)


def test_shares_already_on_the_target_need_no_shift():
    Z = logits()
    shares = np.bincount(np.argmax(Z, axis=1), minlength=3) / len(Z)
    # Within 0.002 of the shares but not on them, so that a step would move d.
    d, residual = rebalance.fit_shift(Z, shares + np.array([0.001, -0.001, 0.0]))
    assert np.array_equal(d, np.zeros(3))
    assert residual <= 0.002


def test_the_search_stops_at_its_cap_with_the_best_shift_seen(monkeypatch):
    # Two rows give shares in halves, so the closest any shift comes to the target is 0.25: one row on label 0 and the
    # other on label 1 or 2. The first step raises label 0 by log 2 against the others, which moves row 0 (ahead on
    # label 2 by 0.15) to label 0 and leaves row 1 (ahead on label 1 by 1.6) where it is: 0.25. A few steps later the
    # rows move only together, both to label 0 or to labels 2 and 1, each 0.5 away, so the search ends on a shift worse
    # than its best.
    Z, target = np.array([[0.0, 0.0, 0.15], [0.0, 1.6, 0.0]]), np.array([0.5, 0.25, 0.25])
    looks = []
    real = rebalance.top_labels

    def counted(Z):
        looks.append(1)
        return real(Z)

    monkeypatch.setattr(rebalance, "top_labels", counted)
    d, residual = rebalance.fit_shift(Z, target, max_iter=50)
    assert len(looks) <= 51            # at most the shares at d = 0 and a look after each of the 50 steps
    assert residual > 0.002
    assert residual == gap(Z, d, target) == 0.25


@pytest.mark.parametrize("target", [[0.5, 0.5, 0.0], [0.6, 0.5, -0.1], [0.5, 0.3, 0.3], [0.4, 0.3, 0.3 + 1e-8], [1.0],
                                    [0.25, 0.25, 0.25, 0.25]],
                         ids=["a 0", "a negative share", "sum 1.1", "sum 1 + 1e-8", "1 share", "4 shares"])
def test_a_bad_target_is_refused(target):
    with pytest.raises(ValueError):
        rebalance.fit_shift(logits(), np.array(target))
