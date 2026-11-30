"""The command line, run from train/ as python -m chatcls <command>."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
from typing import Iterable, Iterator

from chatcls import cells, store, wildchat
from chatcls.taxonomy import REPO_ROOT

# The real pools (plan, Global Constraints). One seed serves the sampling and the split.
WILDCHAT_SEED = 20261130
REAL_TEST_SIZE = 4000
REAL_TRAIN_SIZE = 3000

# The synthetic cell pools (plan, Global Constraints): name -> (split, size, seed).
CELL_POOLS = {"cells-train": ("train", 400, 1), "cells-test": ("test", 1000, 2)}
CELL_VALUES = REPO_ROOT / "train" / "config" / "cell_values.json"
# Per-platform length quantiles from the study's exports, the only thing from them in this repo (IRB).
PLATFORM_LENGTHS = REPO_ROOT / "train" / "config" / "platform_lengths.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m chatcls")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("wildchat", help="download WildChat-1M and freeze the real-test and real-train pools")
    commands.add_parser("cells", help="draw the synthetic cells and freeze the cells-train and cells-test pools")
    args = parser.parse_args(argv)
    if args.command == "wildchat":
        build_wildchat_pools()
    elif args.command == "cells":
        build_cell_pools()
    return 0


def build_wildchat_pools() -> None:
    """Download WildChat-1M into data/external/wildchat-1m/, sample it, freeze real-test and real-train,
    and record the build under "wildchat" in MANIFEST.json."""
    dest = store.data_dir() / "external" / "wildchat-1m"
    paths = wildchat.download(dest)
    print(f"{wildchat.WILDCHAT_REPO} at {wildchat.WILDCHAT_REVISION}: {len(paths)} files in {dest / 'data'}")
    rows = _Counted(wildchat.iter_rows(paths))
    sampled = wildchat.sample_items(rows, WILDCHAT_SEED)
    print(f"rows after the filter: {rows.n}")
    print(f"items after dedupe: {len(sampled)}")
    test, train = wildchat.split_pools(sampled, REAL_TEST_SIZE, REAL_TRAIN_SIZE, WILDCHAT_SEED)
    store.freeze_pool("real-test", test)
    store.freeze_pool("real-train", train)
    store.record_manifest("wildchat", {
        "repo": wildchat.WILDCHAT_REPO,
        "revision": wildchat.WILDCHAT_REVISION,
        "filter": wildchat.ROW_FILTER,
        "seed": WILDCHAT_SEED,
        "rows_after_filter": rows.n,
        "items_after_dedupe": len(sampled),
        "pool_sizes": {"real-test": len(test), "real-train": len(train)},
        "versions": _versions(),
    })
    print(f"froze real-test ({len(test)} items) and real-train ({len(train)} items); "
          f"MANIFEST.json has their sha256 and the wildchat entry")


def build_cell_pools() -> None:
    """Draw the cells of CELL_POOLS from CELL_VALUES and PLATFORM_LENGTHS, freeze each pool, and record
    the seeds, the sizes and the sha256 of both inputs under "cells" in MANIFEST.json."""
    # The bytes that are hashed are the bytes parsed, so the manifest names the inputs actually used.
    values_bytes, lengths_bytes = CELL_VALUES.read_bytes(), PLATFORM_LENGTHS.read_bytes()
    values, lengths = json.loads(values_bytes), json.loads(lengths_bytes)
    # Every pool is drawn before any is frozen, so inputs that make_cells refuses leave nothing behind.
    pools = {name: cells.make_cells(size, split, seed, values, lengths)
             for name, (split, size, seed) in CELL_POOLS.items()}
    for name, drawn in pools.items():
        store.freeze_records(name, [cells.cell_to_dict(cell) for cell in drawn])
    store.record_manifest("cells", {
        "seeds": {name: seed for name, (_, _, seed) in CELL_POOLS.items()},
        "pool_sizes": {name: len(drawn) for name, drawn in pools.items()},
        "cell_values_sha256": hashlib.sha256(values_bytes).hexdigest(),
        "platform_lengths_sha256": hashlib.sha256(lengths_bytes).hexdigest(),
        # random.Random draws the cells, so the Python version is the one that matters for a rebuild.
        "versions": {"python": platform.python_version()},
    })
    sizes = " and ".join(f"{name} ({len(drawn)} cells)" for name, drawn in pools.items())
    print(f"froze {sizes}; MANIFEST.json has their sha256 and the cells entry")


class _Counted:
    """Passes items through and counts them, so the rows can stream into sample_items."""

    def __init__(self, items: Iterable):
        self.items, self.n = items, 0

    def __iter__(self) -> Iterator:
        for item in self.items:
            self.n += 1
            yield item


def _versions() -> dict[str, str]:
    """The versions that built the pools, so they can be traced if data/ is ever rebuilt."""
    packages = ("numpy", "pandas", "pyarrow", "huggingface_hub")
    return {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in packages}}
