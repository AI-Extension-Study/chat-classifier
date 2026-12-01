"""The command line, run from train/ as python -m chatcls <command>."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Iterable, Iterator

from chatcls import cells, store, wildchat, workflow
from chatcls.taxonomy import REPO_ROOT, PromptChanged

# The real pools (plan, Global Constraints). One seed serves the sampling and the split.
WILDCHAT_SEED = 20261130
REAL_TEST_SIZE = 4000
REAL_TRAIN_SIZE = 3000

# The synthetic cell pools (plan, Global Constraints): name -> (split, size, seed).
CELL_POOLS = {"cells-train": ("train", 400, 1), "cells-test": ("test", 1000, 2)}
CELL_VALUES = REPO_ROOT / "train" / "config" / "cell_values.json"
# Per-platform length quantiles from the study's exports, the only thing from them in this repo (IRB).
PLATFORM_LENGTHS = REPO_ROOT / "train" / "config" / "platform_lengths.json"


# What the paste loop's commands print as one line, with exit code 1. Anything else is a bug and keeps
# its traceback; so does everything with CHATCLS_DEBUG=1 set.
LOOP_ERRORS = (workflow.OpenBatch, workflow.WaitForOpen, workflow.AllDone, store.AlreadyIngested, store.PoolExists,
               store.UnknownBatch, PromptChanged, ValueError, OSError, subprocess.CalledProcessError)
PASTE_INTO = "paste it into a new chat with the chatbot, memory off."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m chatcls")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("wildchat", help="download WildChat-1M and freeze the real-test and real-train pools")
    commands.add_parser("cells", help="draw the synthetic cells and freeze the cells-train and cells-test pools")
    next_ = commands.add_parser("next", help="make the next batch and save its paste in data/batches/")
    next_.add_argument("--copy", action="store_true", help="also put the paste on the clipboard")
    next_.add_argument("--phase", help="make a batch of this phase instead of the current one")
    copy = commands.add_parser("copy", help="put an open batch's paste back on the clipboard, to paste it again")
    copy.add_argument("batch_id")
    ingest = commands.add_parser("ingest", help="read the chatbot's reply from the clipboard and store it")
    ingest.add_argument("--file", type=Path, help="read the reply from this file instead")
    ingest.add_argument("--labeller", default=workflow.DEFAULT_LABELLER,
                        help="the model's name as the chatbot's model menu shows it, stored with every label and "
                             f"generator batch (default {workflow.DEFAULT_LABELLER})")
    commands.add_parser("status", help="show each phase's progress and the labeller's agreement with itself")
    abandon = commands.add_parser("abandon", help="give up a batch; its items go back in the queue")
    abandon.add_argument("batch_id")
    skip = commands.add_parser("skip", help="set aside item or cell N of a batch, so no batch takes it again")
    skip.add_argument("batch_id")
    skip.add_argument("n", type=int, help="the <<<ITEM n>>> number in a label batch, or the n-th CELL in a "
                                          "generator batch")
    unskip = commands.add_parser("unskip", help="put a set-aside item or cell back in the queue")
    unskip.add_argument("id", help="the item or cell id, as status lists it")
    args = parser.parse_args(argv)
    if args.command == "wildchat":
        build_wildchat_pools()
    elif args.command == "cells":
        build_cell_pools()
    else:
        loop = {"next": _next, "copy": _copy, "ingest": _ingest, "status": _status, "abandon": _abandon,
                "skip": _skip, "unskip": _unskip}
        try:
            loop[args.command](args)
        except LOOP_ERRORS as error:
            if os.environ.get("CHATCLS_DEBUG") == "1":
                raise
            print(_one_line(error), file=sys.stderr)
            return 1
    return 0


def _one_line(error: Exception) -> str:
    # str() of a KeyError is the repr of its message, quotes included.
    message = error.args[0] if isinstance(error, KeyError) and error.args else error
    return " ".join(str(message).split()) or type(error).__name__


def _next(args: argparse.Namespace) -> None:
    out = workflow.next_batch(copy=args.copy, phase=args.phase)
    record = store.load_manifest(out["batch_id"])
    if out["kind"] == "gen":
        what = f"{out['n']} cells for {out['pool']}"
    else:
        repeats = len(record["repeat_ids"])
        what = f"{out['n']} items from {out['pool']}" + (f", {repeats} of them repeats" if repeats else "")
    print(f"{out['batch_id']} ({record['phase']}): {what}, {out['chars']:,} characters.")
    if args.copy:
        print(f"It is on the clipboard: {PASTE_INTO}")
    else:
        print(f"The paste is in {store.paste_path(out['batch_id'])}.")


def _copy(args: argparse.Namespace) -> None:
    workflow.copy_batch(args.batch_id)
    print(f"{args.batch_id} is on the clipboard: {PASTE_INTO}")


def _ingest(args: argparse.Namespace) -> None:
    text = args.file.read_text(encoding="utf-8") if args.file else workflow.read_clipboard()
    report = workflow.ingest(text, labeller=args.labeller)
    accepted, missing, skipped = report["accepted"], report["missing"], report["skipped"]
    if report["kind"] == "label":
        print(f"{report['batch_id']}: {accepted} of {accepted + len(missing)} items labelled.")
    else:
        print(f"{report['batch_id']}: {accepted} of {accepted + len(missing)} cells accepted, "
              f"{report['added']} chats added.")
        if skipped:
            print("SKIP lines: " + ", ".join(f"{cell_id} {platform}" for cell_id, platform in skipped))
    back = [missing_id for missing_id in missing if missing_id not in report["set_aside"]]
    if back:
        print("Back in the queue: " + ", ".join(back))
    if report["set_aside"]:
        print(f"Set aside, not back in the queue: {', '.join(report['set_aside'])} (./bin/paste unskip ID puts one back)")
    for title, lines in (("Errors in the reply (nothing from these lines was stored):", report["errors"]),
                         ("Length warnings (the chats were kept):", report["warnings"])):
        if lines:
            print("\n  ".join([title, *lines]))


def _status(args: argparse.Namespace) -> None:
    print(workflow.status())


def _abandon(args: argparse.Namespace) -> None:
    workflow.abandon(args.batch_id)
    print(f"{args.batch_id} is abandoned; its items go back in the queue.")


def _skip(args: argparse.Namespace) -> None:
    out = workflow.skip(args.batch_id, args.n)
    what = "cell" if args.batch_id.startswith("G") else "item"
    print(f"Set aside {what} {args.n} of {args.batch_id}, {out['id']} in {out['pool']}: no batch takes it again "
          f"(./bin/paste unskip {out['id']} puts it back).")
    if out["open"]:
        print(f"{args.batch_id} is still open: abandon it (./bin/paste abandon {args.batch_id}), then make the "
              "next batch.")


def _unskip(args: argparse.Namespace) -> None:
    pools = workflow.unskip(args.id)
    print(f"{args.id} is back in the queue of {', '.join(pools)}.")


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
