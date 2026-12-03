"""v3's check sets, which Claude Opus 5.5 labels as the yardstick, and the pilot set (design: Labelling).

Check 1 (CHECK1, 500 messages) comes from the training pools, train and dev units alike, before the full vote, to check
the voters; the first PILOT_SHARE of each stratum's draw is the pilot set (300), which all three voters label. Check 2
(CHECK2, 1,000) comes from the test pools after the full vote, to score the chosen model. Each stratum (pools.stratum_of:
the source, and a synthetic chat's platform) is drawn on its own: random.Random(f"{SEED}:{stratum}") samples its items
sorted by id, so a draw depends neither on the pools' order nor on the other strata. Without ORCAS (search.SOURCES), its
share goes to Natural Questions and MS MARCO, half each. check1_items and pilot_items read the training pools only.
"""

import random

from chatcls.items import Item
from chatcls.v3 import pools, search

CHECK1 = {"wildchat": 200, "nq": 33, "msmarco": 33, "orcas": 34, "synthetic-chatgpt": 50, "synthetic-gemini": 50,
          "synthetic-claude": 50, "synthetic-ai_mode": 50}
PILOT_SHARE = 0.6
CHECK2 = {"wildchat": 300, "nq": 33, "msmarco": 33, "orcas": 34, "synthetic-chatgpt": 150, "synthetic-gemini": 150,
          "synthetic-claude": 150, "synthetic-ai_mode": 150}
SEED = 20261203


def check1_items() -> list[Item]:
    """Check 1: each stratum of CHECK1 drawn from pools.TRAIN_POOLS, strata in CHECK1's order."""
    return [item for drawn in _draws(pools.TRAIN_POOLS, CHECK1).values() for item in drawn]


def pilot_items() -> list[Item]:
    """The pilot set: the first round(PILOT_SHARE * k) items of each stratum's check-1 draw of k, 300 in all."""
    return [item for drawn in _draws(pools.TRAIN_POOLS, CHECK1).values()
            for item in drawn[:round(PILOT_SHARE * len(drawn))]]


def check2_items() -> list[Item]:
    """Check 2: each stratum of CHECK2 drawn from pools.TEST_POOLS, 1,000 in all."""
    return [item for drawn in _draws(pools.TEST_POOLS, CHECK2).values() for item in drawn]


def _sizes(sizes: dict[str, int]) -> dict[str, int]:
    """sizes, with ORCAS's share given to nq and msmarco, half each, when search.SOURCES does not use ORCAS."""
    if search.SOURCES["orcas"]["use"]:
        return dict(sizes)
    moved = {stratum: k for stratum, k in sizes.items() if stratum != "orcas"}
    orcas = sizes.get("orcas", 0)
    moved["nq"] += orcas // 2
    moved["msmarco"] += orcas - orcas // 2
    return moved


def _draws(names: tuple[str, ...], sizes: dict[str, int]) -> dict[str, list[Item]]:
    """Each stratum's draw from the named pools, in sizes' order (_sizes). Raises ValueError for a stratum with fewer
    items than its draw, and for pools that hold a stratum no draw takes (ORCAS's queries while search.SOURCES does not
    use ORCAS): the check would leave out a source the votes label."""
    plan = _sizes(sizes)
    by_stratum: dict[str, list[Item]] = {}
    for item in pools.read(names):
        by_stratum.setdefault(pools.stratum_of(item), []).append(item)
    extra = sorted(set(by_stratum) - set(plan))
    if extra:
        raise ValueError(f"{', '.join(names)} hold {', '.join(extra)} items, which no stratum of the draw takes; for "
                         "orcas, check search.SOURCES['orcas']['use']")
    draws = {}
    for stratum, k in plan.items():
        population = sorted(by_stratum.get(stratum, []), key=lambda item: item.item_id)
        if len(population) < k:
            raise ValueError(f"stratum {stratum} has {len(population)} items in {', '.join(names)}, fewer than the {k} "
                             "the draw takes")
        draws[stratum] = random.Random(f"{SEED}:{stratum}").sample(population, k)
    return draws
