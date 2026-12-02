"""WildChat-1M: download it, keep English, US, non-toxic conversations, sample one item from each,
and split the items into a test and a train pool that share no user.

Field meanings are from the dataset card (README.md at WILDCHAT_REVISION). conversation_hash hashes
a conversation's content, so two conversations with the same content share it. hashed_ip is the
conversation's most common hashed IP address, the only user key WildChat has.
"""

import functools
import operator
import random
import re
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import pyarrow.dataset as ds
from huggingface_hub import snapshot_download

from chatcls.items import MAX_CONTEXT_TURNS, Item, Turn

WILDCHAT_REPO = "allenai/WildChat-1M"
WILDCHAT_REVISION = "7d6490e462285cf85d91eabea0f9a954fbddcd1f"
# The revision's 14 files: 837,989 conversations, 3.36 GB.
WILDCHAT_FILES = tuple(f"data/train-{k:05d}-of-00014.parquet" for k in range(14))

# A row is kept when each column equals its value. A null fails.
ROW_FILTER = {"language": "English", "country": "United States", "toxic": False}
_COLUMNS = ["conversation_hash", "hashed_ip", "language", "country", "toxic", "conversation"]
_ROLES = ("user", "assistant")

TEMPLATE_CHARS = 200
# Shorter repeats ("hi", "continue") are real usage and keep their weight; longer ones are scripts or templates.
MIN_DEDUPE_CHARS = 50
_DIGIT = re.compile(r"\d")


def download(dest: Path) -> list[Path]:
    """The revision's 14 parquet files, under dest/data/. Downloads them unless all 14 are there.

    Only data/*.parquet is fetched. The files are read as data; nothing runs code from dest.
    Raises FileNotFoundError if the download leaves one out.
    """
    dest = Path(dest)
    paths = [dest / name for name in WILDCHAT_FILES]
    if not all(path.is_file() for path in paths):
        snapshot_download(repo_id=WILDCHAT_REPO, repo_type="dataset", revision=WILDCHAT_REVISION,
                          allow_patterns=["data/*.parquet"], local_dir=dest)
        missing = [path.name for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"the download left out {', '.join(missing)} in {dest / 'data'}")
    return paths


def iter_rows(paths: Sequence[Path], row_filter: dict = ROW_FILTER) -> Iterator[dict]:
    """The rows that pass row_filter (v1's ROW_FILTER unless given), file by file in the order given, with the six
    columns sampling needs. v3 passes its own filter, which keeps any country.

    The filter is a pyarrow.dataset expression: row groups whose Parquet statistics rule out a match
    are skipped, and failing rows are dropped inside pyarrow, so only passing rows become Python dicts.
    """
    dataset = ds.dataset([str(path) for path in paths], format="parquet")
    for batch in dataset.to_batches(columns=_COLUMNS, filter=filter_expression(row_filter)):
        yield from batch.to_pylist()


def filter_expression(row_filter: dict) -> ds.Expression:
    """row_filter as a pyarrow.dataset expression: each column equals its value. A null fails the comparison, so a
    row with a null in a filtered column is dropped."""
    return functools.reduce(operator.and_, [ds.field(column) == value for column, value in row_filter.items()])


def template_key(text: str) -> str:
    """text lowercased, each whitespace run made one space (none at the ends), every digit made 0,
    then cut to its first TEMPLATE_CHARS characters.

    Normalizing before the cut keeps extra whitespace from moving the window.
    """
    return _DIGIT.sub("0", " ".join(text.lower().split()))[:TEMPLATE_CHARS]


def sample_items(rows: Iterable[dict], seed: int) -> list[tuple[str, Item]]:
    """One (hashed_ip, item) per conversation, in row order.

    The target is a non-empty user turn chosen uniformly by an RNG seeded with (seed,
    conversation_hash). The item holds the target and up to MAX_CONTEXT_TURNS turns before it, with
    id wc-<conversation_hash>-<target's 0-based index in the conversation>.

    Dropped: a conversation with no non-empty user turn; a repeat of a conversation_hash (the same
    content, whose item would repeat an id); and a target of at least MIN_DEDUPE_CHARS normalized
    characters whose template_key was seen before (the first is kept). Shorter targets are never
    dropped as repeats.

    Raises ValueError for a missing conversation_hash, hashed_ip or conversation, or a turn whose
    role is not "user" or "assistant" or whose content is not a string.
    """
    sampled = []
    hashes_seen: set[str] = set()
    templates_seen: set[str] = set()
    for row in rows:
        conversation_hash, hashed_ip = row["conversation_hash"], row["hashed_ip"]
        for name, value in (("conversation_hash", conversation_hash), ("hashed_ip", hashed_ip)):
            if not isinstance(value, str) or not value:
                raise ValueError(f"a row's {name} is {value!r}, not a non-empty string")
        if not isinstance(row["conversation"], list):
            raise ValueError(f"conversation {conversation_hash} has no list of turns")
        turns = [_turn(conversation_hash, turn) for turn in row["conversation"]]
        if conversation_hash in hashes_seen:
            continue
        hashes_seen.add(conversation_hash)
        targets = [k for k, turn in enumerate(turns) if turn.role == "user" and turn.text.strip()]
        if not targets:
            continue
        # random.Random takes no tuple, so the pair becomes one string seed.
        k = random.Random(f"{seed}:{conversation_hash}").choice(targets)
        key = template_key(turns[k].text)
        # The key is the normalized message cut at TEMPLATE_CHARS, so it reaches MIN_DEDUPE_CHARS
        # exactly when the whole normalized message does.
        if len(key) >= MIN_DEDUPE_CHARS:
            if key in templates_seen:
                continue
            templates_seen.add(key)
        item = Item(f"wc-{conversation_hash}-{k}", "wildchat", "chatgpt",
                    tuple(turns[max(0, k - MAX_CONTEXT_TURNS):k + 1]),
                    meta={"hashed_ip": hashed_ip, "conversation_hash": conversation_hash})
        sampled.append((hashed_ip, item))
    return sampled


def _turn(conversation_hash: str, turn: dict) -> Turn:
    # Roles pass through unchanged. render_item treats any role but "user" as an assistant turn, so
    # an unexpected one is refused here rather than guessed.
    role, text = turn["role"], turn["content"]
    if role not in _ROLES:
        raise ValueError(f"conversation {conversation_hash}: role {role!r} is not user or assistant")
    if not isinstance(text, str):
        raise ValueError(f"conversation {conversation_hash}: a {role} turn's content is {text!r}, not a string")
    return Turn(role, text)


def user_of(item: Item) -> str:
    """The user of a WildChat item: the hashed_ip that sample_items puts in its meta. Training's dev split and the test
    pools' resamples keep a user's items together by it. Raises ValueError for an item with no hashed_ip, which
    sample_items always sets, so its pool is broken."""
    ip = item.meta.get("hashed_ip") if isinstance(item.meta, dict) else None
    if not isinstance(ip, str) or not ip:
        raise ValueError(f"WildChat item {item.item_id} has no hashed_ip, so its user's items cannot be kept together; "
                         "wildchat.sample_items always sets one, so the pool is broken")
    return ip


def split_pools(sampled: Sequence[tuple[str, Item]], n_test: int, n_train: int, seed: int,
                per_ip_cap: int = 2) -> tuple[list[Item], list[Item]]:
    """A test pool of n_test items and a train pool of n_train items with no hashed_ip in both.

    The hashed_ips are sorted, then shuffled by random.Random(seed). In that order each one gives up
    to per_ip_cap of its items, picked at random, to the test pool until it holds n_test, then to
    the train pool until it holds n_train. A hashed_ip gives to one pool only: the one that fills
    the test pool gives no leftover items to train. Each pool keeps the order of the walk, so a
    prefix of a pool is a random sample of users.

    Raises ValueError if the items run out first.
    """
    by_ip: dict[str, list[Item]] = {}
    for hashed_ip, item in sampled:
        by_ip.setdefault(hashed_ip, []).append(item)
    rng = random.Random(seed)
    ips = sorted(by_ip)
    rng.shuffle(ips)
    test: list[Item] = []
    train: list[Item] = []
    for hashed_ip in ips:
        pool, size = (test, n_test) if len(test) < n_test else (train, n_train)
        room = size - len(pool)
        if room <= 0:
            break
        group = by_ip[hashed_ip]
        pool.extend(rng.sample(group, min(per_ip_cap, len(group), room)))
    if len(test) < n_test or len(train) < n_train:
        raise ValueError(f"{len(sampled)} items from {len(by_ip)} hashed_ips, at most {per_ip_cap} each, fill "
                         f"{len(test)} of {n_test} test and {len(train)} of {n_train} train items")
    return test, train
