"""v3's WildChat pools: a test pool of US users' chats and a train pool from every other user, with no user in both
and none of v1's real-test users in either.

v1's filter keeps only US chats. Its rows hold 13,110 English non-toxic users outside real-test, at most 18,981
messages at two a user (counted 2026-12-02), and its dedupe leaves 9,803 of those users with 13,705 messages: short of
the design's ~30,000 either way. So FILTER drops the country: the test pool still comes from US chats only (the
participants are in the US, and v1's real-test is US), and training takes the rest. The sample is v1's
(chatcls.wildchat.sample_items); only the filter and the split are new.
"""

from dataclasses import replace
from pathlib import Path
from typing import Sequence

import pyarrow.dataset as ds

from chatcls import store
from chatcls.items import Item
from chatcls.wildchat import filter_expression, iter_rows, sample_items, split_pools, user_of

FILTER = {"language": "English", "toxic": False}
SEED = 20261202
N_TEST = 5000
N_TRAIN = 25000
TEST_COUNTRY = "United States"
# v1's test pool; v2 used the same pools, so its users are the ones v1 and v2 were tested on.
EXCLUDED_POOL = "real-test"


def excluded_users() -> set[str]:
    """The hashed_ips of v1's real-test pool, whose users v3 leaves out of both its pools."""
    return {user_of(item) for item in store.read_pool(EXCLUDED_POOL)}


def sample(paths: Sequence[Path], seed: int = SEED) -> list[tuple[str, Item]]:
    """wildchat.sample_items (one random user turn per conversation, openers and follow-ups alike, templates and
    repeated conversations dropped) over the rows that pass FILTER, with each item's meta gaining its conversation's
    "country" (None when WildChat has none)."""
    countries: dict[str, object] = {}

    def rows():
        for row in iter_rows(paths, FILTER):
            # sample_items keeps a repeated conversation_hash's first row, so its first country is the one that counts.
            countries.setdefault(row["conversation_hash"], row["country"])
            yield row

    return [(ip, replace(item, meta={**item.meta, "country": countries[item.meta["conversation_hash"]]}))
            for ip, item in sample_items(rows(), seed)]


def split(sampled: Sequence[tuple[str, Item]], excluded: set[str], *, seed: int = SEED, n_test: int = N_TEST,
          n_train: int = N_TRAIN) -> tuple[list[Item], list[Item]]:
    """(test, train): the excluded users are dropped; split_pools fills the test pool from the US items of the users
    left; then it fills the train pool from every item of every user that gave nothing to test.

    So no user is in both pools, a user gives at most two items, and every test item is a US chat (a user with chats
    from two countries offers test only the US ones, and gives train nothing once in test). Raises ValueError for an
    item with no "country" in its meta (sample sets it), and, through split_pools, when the items run out.
    """
    no_country = [item.item_id for _, item in sampled if not isinstance(item.meta, dict) or "country" not in item.meta]
    if no_country:
        raise ValueError(f"{len(no_country)} items have no country in their meta, {no_country[0]} the first; "
                         "v3.wildchat.sample sets it, so these did not come from it")
    kept = [(ip, item) for ip, item in sampled if ip not in excluded]
    test, _ = split_pools([(ip, item) for ip, item in kept if item.meta["country"] == TEST_COUNTRY], n_test, 0, seed)
    in_test = {user_of(item) for item in test}
    _, train = split_pools([(ip, item) for ip, item in kept if ip not in in_test], 0, n_train, seed)
    return test, train


def row_counts(paths: Sequence[Path], excluded: set[str]) -> dict[str, int]:
    """The rows that pass FILTER, their users, the users outside real-test, and how many of those have a US row: the
    counts before the sample's dedupe, which drops whole users (the plan's Task 6 quotes these). Reads two columns."""
    table = ds.dataset([str(path) for path in paths], format="parquet").to_table(
        columns=["hashed_ip", "country"], filter=filter_expression(FILTER))
    ips, countries = table.column("hashed_ip").to_pylist(), table.column("country").to_pylist()
    users = set(ips)
    us = {ip for ip, country in zip(ips, countries) if country == TEST_COUNTRY}
    return {"rows_after_filter": len(ips), "users_in_rows": len(users),
            "users_in_rows_outside_real_test": len(users - excluded),
            "us_users_in_rows_outside_real_test": len(us - excluded)}


def counts(sampled: Sequence[tuple[str, Item]], excluded: set[str]) -> dict[str, int]:
    """The sample's items and users, the users outside real-test, and how many of those have a US item: what the split
    draws from."""
    users = {ip for ip, _ in sampled}
    us = {ip for ip, item in sampled if ip not in excluded and item.meta["country"] == TEST_COUNTRY}
    return {"items_after_dedupe": len(sampled), "users": len(users), "users_outside_real_test": len(users - excluded),
            "us_users_outside_real_test": len(us)}
