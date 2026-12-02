"""v3's pools: their names, the unit each item is split by, the dev split, and reading several pools at once.

A unit is what must stay on one side of a split: a WildChat user (user:<hashed_ip>), a search query
(query:<normalized query>), or a synthetic cell (cell:<cell id>). The design splits synthetic chats by need, and a cell
is one need, so its four versions stay together: one need written four ways on both sides would inflate dev kappa (v1's
Review Focus 2). The test pools are split off when they are made (v3/wildchat.py, v3/search.py, v3/gen.py); dev is
drawn from the train pools by unit hash, so it does not depend on the order of the items, and a pool that grows never
moves a unit.
"""

import hashlib
from collections import Counter
from dataclasses import replace
from typing import Sequence

from chatcls import store
from chatcls.gen_replies import cell_id_of
from chatcls.items import Item
from chatcls.v3 import search
from chatcls.wildchat import user_of

WILDCHAT_TRAIN = "v3-wildchat-train"
WILDCHAT_TEST = "v3-wildchat-test"
SEARCH_TRAIN = "v3-search-train"
SEARCH_TEST = "v3-search-test"
SYNTHETIC_TRAIN = "v3-synthetic-train"
SYNTHETIC_TEST = "v3-synthetic-test"
CELLS_TRAIN = "v3-cells-train"
CELLS_TEST = "v3-cells-test"
TRAIN_POOLS = (WILDCHAT_TRAIN, SEARCH_TRAIN, SYNTHETIC_TRAIN)
TEST_POOLS = (WILDCHAT_TEST, SEARCH_TEST, SYNTHETIC_TEST)
DEV_SHARE = 0.2


def unit_of(item: Item) -> str:
    """user:<hashed_ip> for a WildChat item, query:<normalized query> for a search query, cell:<cell id> for a synthetic
    chat. Raises ValueError for any other source, and for an item of these sources that does not name its unit."""
    if item.source == "wildchat":
        return f"user:{user_of(item)}"
    if item.source in search.SOURCES:
        return f"query:{search.query_of(item)}"
    if item.source == "synthetic":
        cell = cell_id_of(item)
        if cell is None:
            raise ValueError(f"synthetic item {item.item_id} names no cell: its id is not syn-<cell id>-{item.platform}")
        return f"cell:{cell}"
    raise ValueError(f"item {item.item_id}: source {item.source!r} has no unit; v3 splits wildchat, "
                     f"{', '.join(search.SOURCES)} and synthetic items")


def is_dev(item: Item) -> bool:
    """Whether a train-pool item is in dev: the first 8 hex digits of sha256("v3-dev:" + its unit), over 2^32, are below
    DEV_SHARE. Every item of a unit gets the same answer."""
    digest = hashlib.sha256(f"v3-dev:{unit_of(item)}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 2 ** 32 < DEV_SHARE


def group_of(item: Item) -> str:
    """wildchat, nq, msmarco, orcas or synthetic. Raises ValueError for any other source."""
    if item.source in ("wildchat", "synthetic") or item.source in search.SOURCES:
        return item.source
    raise ValueError(f"item {item.item_id}: source {item.source!r} is in no v3 group")


def stratum_of(item: Item) -> str:
    """The item's group, with a synthetic chat's platform: synthetic-chatgpt, synthetic-gemini, ..."""
    group = group_of(item)
    return f"{group}-{item.platform}" if group == "synthetic" else group


def read(names: Sequence[str], missing_ok: bool = False) -> list[Item]:
    """The named pools' items, pool by pool in the order given, each with meta["pool"] set to its pool's name (the files
    are not changed). With missing_ok, a pool not made yet reads as empty (store.read_pool). Raises ValueError for an
    item id found in two pools, or a pool named twice."""
    named = sorted(name for name, count in Counter(names).items() if count > 1)
    if named:
        raise ValueError(f"pools named more than once: {', '.join(named)}")
    first: dict[str, str] = {}
    items = []
    for name in names:
        for item in store.read_pool(name, missing_ok=missing_ok):
            if item.item_id in first:
                raise ValueError(f"item {item.item_id} is in two pools, {first[item.item_id]} and {name}")
            first[item.item_id] = name
            items.append(replace(item, meta={**(item.meta or {}), "pool": name}))
    return items
