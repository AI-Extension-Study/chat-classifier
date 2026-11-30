"""Agreement between two labellings of the same items."""

from collections import Counter
from typing import Sequence


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    """Cohen's kappa of a[i] against b[i]: (observed - expected agreement) / (1 - expected).

    Expected agreement is the chance that a label drawn from a's label shares matches one drawn from
    b's. It is 1 only when both sides give every item one and the same label, where kappa is 0/0;
    then this returns 1.0 if observed agreement is 1, else 0.0.
    """
    if len(a) != len(b):
        raise ValueError(f"the two labellings have {len(a)} and {len(b)} labels")
    n = len(a)
    if n == 0:
        raise ValueError("kappa needs at least one item")
    agree = sum(x == y for x, y in zip(a, b))
    count_a, count_b = Counter(a), Counter(b)
    # Both agreements times n * n stay integers, so the only rounding is the last division.
    expected = sum(count_a[label] * count_b[label] for label in count_a)
    if expected == n * n:
        return 1.0 if agree == n else 0.0
    return (agree * n - expected) / (n * n - expected)
