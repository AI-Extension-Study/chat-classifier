"""The command line, run from train/ as python -m chatcls <command>."""

import argparse
import importlib.metadata
import platform
from typing import Iterable, Iterator

from chatcls import store, wildchat

# The real pools (plan, Global Constraints). One seed serves the sampling and the split.
WILDCHAT_SEED = 20261130
REAL_TEST_SIZE = 4000
REAL_TRAIN_SIZE = 3000


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m chatcls")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("wildchat", help="download WildChat-1M and freeze the real-test and real-train pools")
    args = parser.parse_args(argv)
    if args.command == "wildchat":
        build_wildchat_pools()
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
