# test_stats.py
import pytest
from chatcls.stats import cohen_kappa
def test_kappa_values():
    assert cohen_kappa(list("xxyy"), list("xyyy")) == 0.5
    assert cohen_kappa(list("abab"), list("abab")) == 1.0
    assert cohen_kappa(list("aaaa"), list("aaaa")) == 1.0

def test_kappa_three_labels_and_below_chance():
    # observed 5/6; expected (2*1 + 2*3 + 2*2) / 36 = 1/3; kappa (5/6 - 1/3) / (2/3) = 0.75
    assert cohen_kappa(list("aabbcc"), list("abbbcc")) == 0.75
    assert cohen_kappa(list("ab"), list("ba")) == -1.0

def test_kappa_refuses_unequal_or_empty_input():
    with pytest.raises(ValueError):
        cohen_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        cohen_kappa([], [])
