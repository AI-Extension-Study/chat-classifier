# test_v3_simulate.py: the simulations that size v3's test sets, and the synthetic test size the pilot proposes
# (v3/simulate.py).
import numpy as np
import pytest

from chatcls.v3 import simulate

UNIFORM = np.full(5, 0.2)
Z90 = 1.6448536269514722            # the normal quantile at 0.95: a 90% interval is about 2 * Z90 standard deviations wide
LEFT = {2: 10.0, 4: 5.0, 5: 5.0, 6: 10.0}


def test_the_simulations_are_reproducible_and_more_cells_narrow_the_gaps():
    small = simulate.gap_pass(UNIFORM, 0.2, 400, runs=10, boot=300, seed=3)
    assert set(small) == {"pass_share", "mean_width"} and 0 <= small["pass_share"] <= 1
    assert simulate.gap_pass(UNIFORM, 0.2, 400, runs=10, boot=300, seed=3) == small
    assert simulate.gap_pass(UNIFORM, 0.2, 400, runs=10, boot=300, seed=4) != small
    large = simulate.gap_pass(UNIFORM, 0.2, 1600, runs=10, boot=300, seed=3)
    assert large["mean_width"] < small["mean_width"]
    # The widths are the unbiased model's. With r = d / (1 - sum p^2) = 0.25, a label of share p in one version moves
    # with variance 2 r p (1 - p) about its reference, and two versions of a cell share their reference but draw their
    # errors apart, so their gap has variance 2 r p (1 - p) (2 - r), 0.14 here: over n cells a 90% interval is about
    # 2 * Z90 * sqrt(0.14 / n) wide.
    for n, found in ((400, small), (1600, large)):
        assert found["mean_width"] == pytest.approx(2 * Z90 * np.sqrt(0.14 / n), rel=0.1)
    # A model that never disagrees has every gap at 0: every run passes, with intervals of no width.
    assert simulate.gap_pass(UNIFORM, 0.0, 100, runs=3, boot=50) == {"pass_share": 1.0, "mean_width": 0.0}
    # 100 cells cannot pass the 5-point rule (intervals about 12 points wide); 3,000 pass it every time.
    assert simulate.gap_pass(UNIFORM, 0.2, 100, runs=5, boot=200)["pass_share"] == 0.0
    assert simulate.gap_pass(UNIFORM, 0.2, 3000, runs=5, boot=200)["pass_share"] == 1.0
    # share_pass, WildChat's rule: users of two messages, resampled whole. A message's share error has variance
    # 2 r p (1 - p), 0.08 here, independent of its user's other message, so over n messages an interval is about
    # 2 * Z90 * sqrt(0.08 / n) wide.
    few = simulate.share_pass(UNIFORM, 0.2, 2000, runs=10, boot=300, seed=3)
    assert simulate.share_pass(UNIFORM, 0.2, 2000, runs=10, boot=300, seed=3) == few
    many = simulate.share_pass(UNIFORM, 0.2, 8000, runs=10, boot=300, seed=3)
    assert many["mean_width"] < few["mean_width"]
    for n, found in ((2000, few), (8000, many)):
        assert found["mean_width"] == pytest.approx(2 * Z90 * np.sqrt(0.08 / n), rel=0.1)
    assert simulate.share_pass(UNIFORM, 0.0, 500, runs=3, boot=50) == {"pass_share": 1.0, "mean_width": 0.0}
    assert simulate.share_pass(UNIFORM, 0.2, 200, runs=5, boot=200)["pass_share"] == 0.0
    assert simulate.share_pass(UNIFORM, 0.2, 8000, runs=5, boot=200)["pass_share"] == 1.0
    # A user of three messages, the last user short: 10 messages are 4 users.
    assert simulate.share_pass(UNIFORM, 0.0, 10, per_user=3, runs=2, boot=20)["pass_share"] == 1.0


@pytest.mark.parametrize("call", [
    lambda: simulate.gap_pass(np.full(5, 0.3), 0.2, 100),                 # shares that do not add up to 1
    lambda: simulate.gap_pass(np.array([1.2, -0.2, 0, 0, 0]), 0.2, 100),  # a share below 0
    lambda: simulate.gap_pass(UNIFORM, 1.5, 100),                         # d outside 0 to 1
    lambda: simulate.gap_pass(UNIFORM, 0.2, 0),
    lambda: simulate.gap_pass(UNIFORM, 0.2, 100, runs=0),
    lambda: simulate.share_pass(UNIFORM, 0.2, 100, per_user=0),
    lambda: simulate.share_pass(UNIFORM, 0.2, 100, boot=0),
])
def test_the_simulations_refuse_what_they_cannot_simulate(call):
    with pytest.raises(ValueError):
        call()


def size(**changes):
    args = {"shares": UNIFORM, "d": 0.2, "cost_per_cell": 0.001, "cost_per_message": {2: 1e-4, 5: 4e-5, 6: 2e-4},
            "line_left": LEFT, "other_messages": 40_000, "test_dev_messages": 13_000, "split_rate": 0.4}
    return simulate.size_synthetic_test(**{**args, **changes})


def test_sizing_takes_the_smallest_passing_affordable_size_else_the_largest_affordable(monkeypatch):
    passes = {1000: 0.5, 1260: 0.7, 1500: 0.8, 1760: 0.9, 2000: 0.95}
    calls = []

    def gap_pass(shares, d, n_cells, **kwargs):
        calls.append((list(shares), d, n_cells, kwargs))
        return {"pass_share": passes[n_cells], "mean_width": 10 / n_cells}

    monkeypatch.setattr(simulate, "gap_pass", gap_pass)
    out = size()
    # The sizes are whole rounds of 20 cells, as v3-cells --split test takes them, each simulated at its defaults.
    assert simulate.SIZES == (1000, 1260, 1500, 1760, 2000) and all(n % 20 == 0 for n in simulate.SIZES)
    assert calls == [([0.2] * 5, 0.2, n, {}) for n in simulate.SIZES]
    assert out["pick"] == 1500 and "1,500" in out["why"]       # the smallest that passes in 80% of runs, affordable
    assert [row["cells"] for row in out["table"]] == list(simulate.SIZES)
    assert out["table"][2] == {"cells": 1500, "pass_share": 0.8, "mean_width": 10 / 1500, "affordable": True, "short": [],
                               "needs": pytest.approx({"4": 1500 * 0.001 * 1.25, "2": 46_000 * 1e-4 * 1.25,
                                                       "5": 46_000 * 4e-5 * 1.25, "6": 19_000 * 0.4 * 2e-4 * 1.25})}
    # Line 4 affords 1,260 cells but not 1,500: then the largest affordable size, 1,260, though it passes in only 70%.
    tight = {**LEFT, 4: 1260 * 0.001 * 1.25}
    out = size(line_left=tight)
    assert out["pick"] == 1260 and [row["affordable"] for row in out["table"]] == [True, True, False, False, False]
    assert out["table"][2]["short"] == [4] and "1,260" in out["why"] and "line 4" in out["why"]
    # Each line can be the short one, each with its own count: lines 2 and 5 label every message, the synthetic test's
    # four versions of a cell included, and line 6 decides only the test and dev messages' splits, with the same 25%
    # margin.
    for line, left in ((2, (40_000 + 4 * 1260) * 1e-4 * 1.25), (5, (40_000 + 4 * 1260) * 4e-5 * 1.25),
                       (6, (13_000 + 4 * 1260) * 0.4 * 2e-4 * 1.25)):
        out = size(line_left={**LEFT, line: left})
        assert out["pick"] == 1260 and out["table"][1]["affordable"] and out["table"][2]["short"] == [line]
    # Training messages cost line 6 nothing: their splits keep their two votes.
    out = size(other_messages=10 ** 6, cost_per_message={2: 0.0, 5: 0.0, 6: 2e-4})
    assert out["pick"] == 1500 and out["table"][-1]["needs"]["6"] == pytest.approx(21_000 * 0.4 * 2e-4 * 1.25)
    # No size passes: the largest affordable one.
    passes.update(dict.fromkeys(passes, 0.79))
    assert size()["pick"] == 2000 and size(line_left=tight)["pick"] == 1260
    # Refused when 1,000 cells, the smallest size, is not affordable; the error holds the table, for the report.
    assert size(line_left={**LEFT, 4: 1000 * 0.001 * 1.25})["pick"] == 1000
    with pytest.raises(simulate.NoAffordableSize, match="1,000 cells, the smallest, needs more than line 4 has left") as no:
        size(line_left={**LEFT, 4: 1000 * 0.001 * 1.25 - 1e-9})
    assert isinstance(no.value, ValueError) and [row["cells"] for row in no.value.table] == list(simulate.SIZES)
    assert [row["short"] for row in no.value.table] == [[4]] * 5 and not any(row["affordable"] for row in no.value.table)
