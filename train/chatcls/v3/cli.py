"""v3's commands for ./bin/paste, which chatcls/cli.py registers: so far v3-spend, v3-pools, v3-cells and v3-gen;
later tasks add the rest."""

import argparse
import importlib.metadata
import json
import platform
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator

from chatcls import store, wildchat
from chatcls.items import Item
from chatcls.taxonomy import PLATFORMS, REPO_ROOT
from chatcls.v3 import anthropic_run, budget, gen, jobs, pools, search
from chatcls.v3 import cells as v3_cells
from chatcls.v3 import wildchat as v3_wildchat
from chatcls.v3.labels import MAIN_LABELS

# What v3's commands print as one line with exit code 1, like the paste loop's (chatcls.cli.LOOP_ERRORS).
ERRORS = (budget.LineBusy, budget.OverBudget, jobs.PeakHours, anthropic_run.ApiError, anthropic_run.IncompleteBatch,
          anthropic_run.OpenCreate)


def add_commands(commands) -> dict[str, Callable[[argparse.Namespace], None]]:
    """Add v3's commands to the CLI's subparsers, and return each one's handler by name."""
    spend = commands.add_parser("v3-spend", help="show each v3 budget line's cap, spending and what is left, then "
                                                 "each job's spending")
    spend.add_argument("--write", action="store_true", help="also write reports/v3/spend.json")
    pools_ = commands.add_parser("v3-pools", help="sample and split v3's WildChat and search-query pools and print the "
                                                  "counts; nothing is frozen without --freeze")
    pools_.add_argument("--freeze", action="store_true", help="also freeze v3-wildchat-test, v3-wildchat-train, "
                                                              "v3-search-test and v3-search-train, and record v3_wildchat "
                                                              "and v3_search in MANIFEST.json")
    cells_ = commands.add_parser("v3-cells", help="draw a split's synthetic cells, balanced over the main labels and the "
                                                  "Commercial flag, and freeze v3-cells-<split>")
    cells_.add_argument("--split", choices=tuple(gen.RUNS), required=True)
    cells_.add_argument("--n", type=int, help=f"how many cells: train takes {gen.N_TRAIN_CELLS:,} unless given; test "
                                              "needs N, the size the pilot's simulation picked, in whole rounds of the "
                                              "strata (20 cells) so every label comes out exact")
    gen_ = commands.add_parser("v3-gen", help="send a split's generator job (train: DeepSeek flash on line 1; test: "
                                              "Claude Haiku 5.5 on line 4), then collect its chats; or, with --freeze, "
                                              "freeze v3-synthetic-<split>")
    gen_.add_argument("--split", choices=tuple(gen.RUNS), required=True)
    gen_.add_argument("--budget", type=float, help="the most this run may spend, in dollars")
    gen_.add_argument("--only", help="comma-separated paste ids (P0001,P0002): send only these")
    gen_.add_argument("--peak-ok", action="store_true", help="let a DeepSeek job run at DeepSeek's peak hours, when its "
                                                             "prices are twice the off-peak ones")
    gen_.add_argument("--freeze", action="store_true", help="send nothing: freeze v3-synthetic-<split> from the job's "
                                                            "results, refused while a paste is unfinished")
    gen_.add_argument("--partial", action="store_true", help="with --freeze: freeze although pastes are unfinished; their "
                                                             "cells never join the pool")
    return {"v3-spend": _spend, "v3-pools": _pools, "v3-cells": _cells, "v3-gen": _gen}


def spend_record() -> dict:
    """Per line its account, job, cap, spent and left; per job its line, provider, model, spent, and the reserve it
    holds for its unsettled requests (part of spent); and the totals. Spent counts every reserve not settled yet."""
    lines = {}
    for n, line in budget.LINES.items():
        spent = budget.line_spent(n)
        lines[str(n)] = {**line, "spent": round(spent, 6), "left": round(line["cap"] - spent, 6)}
    per_job = {}
    for name in jobs.job_names():
        job, ledger = jobs.read_job(name, pastes=False), jobs.ledger(name)
        per_job[name] = {"line": job["line"], "provider": job["provider"], "model": job["model"],
                         "spent": round(ledger["spent"], 6), "held": round(ledger["held"], 6), "unsettled": ledger["unsettled"]}
    cap = sum(line["cap"] for line in budget.LINES.values())
    spent = sum(line["spent"] for line in lines.values())
    return {"lines": lines, "jobs": per_job, "total": {"cap": cap, "spent": round(spent, 6), "left": round(cap - spent, 6)}}


def _spend(args: argparse.Namespace) -> None:
    record = spend_record()
    print("Budget lines (spent includes the reserve of every request not settled yet):")
    for n, line in record["lines"].items():
        print(f"  {n}  {line['account']}  {line['job']}: cap ${line['cap']:.2f}, spent ${line['spent']:.4f}, "
              f"left ${line['left']:.4f}")
    total = record["total"]
    print(f"  all lines: cap ${total['cap']:.2f}, spent ${total['spent']:.4f}, left ${total['left']:.4f}")
    print("Jobs:" if record["jobs"] else "Jobs: none yet.")
    for name, job in record["jobs"].items():
        held = ""
        if job["unsettled"]:
            requests = "request" if job["unsettled"] == 1 else "requests"
            held = f", of which ${job['held']:.4f} is held for {job['unsettled']} unsettled {requests}"
        print(f"  {name} (line {job['line']}, {job['model']}): ${job['spent']:.4f}{held}")
    if args.write:
        path = store.reports_dir() / "v3" / "spend.json"
        with store._replacing(path) as tmp:
            tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        # Relative to the repo when it is in it, so the printout names no machine path.
        print(f"Wrote {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}.")


# The four pools v3-pools makes, in the order it freezes them.
POOLS = (pools.WILDCHAT_TEST, pools.WILDCHAT_TRAIN, pools.SEARCH_TEST, pools.SEARCH_TRAIN)


def _pools(args: argparse.Namespace) -> None:
    """Sample and split the WildChat and search pools and print the counts; with --freeze, freeze the four pools and
    record how they were made under v3_wildchat and v3_search in MANIFEST.json."""
    if args.freeze:
        # Checked before the minutes of sampling, so a second --freeze stops at once and freezes nothing.
        frozen = [name for name in POOLS if store._pool_path(name).exists()]
        if frozen:
            raise store.PoolExists(f"{', '.join(frozen)} {'is' if len(frozen) == 1 else 'are'} frozen already, and a "
                                   "frozen pool is never rewritten")
    external = store.data_dir() / "external"
    wildchat_test, wildchat_train, wildchat_record = _wildchat_pools(external / "wildchat-1m")
    search_test, search_train, search_record = _search_pools(external)
    if not args.freeze:
        print("Nothing frozen: ./bin/paste v3-pools --freeze freezes these four pools.")
        return
    made = dict(zip(POOLS, (wildchat_test, wildchat_train, search_test, search_train)))
    for name, items in made.items():
        store.freeze_pool(name, items)
    store.record_manifest("v3_wildchat", wildchat_record)
    store.record_manifest("v3_search", search_record)
    sizes = [f"{name} ({len(items):,}{' items' if k == 0 else ''})" for k, (name, items) in enumerate(made.items())]
    print(f"Froze {', '.join(sizes[:-1])} and {sizes[-1]}; MANIFEST.json has their sha256, v3_wildchat and v3_search.")


def _wildchat_pools(folder: Path) -> tuple[list[Item], list[Item], dict]:
    paths = wildchat.download(folder)
    excluded = v3_wildchat.excluded_users()
    rows = v3_wildchat.row_counts(paths, excluded)
    sampled = v3_wildchat.sample(paths, v3_wildchat.SEED)
    counts = v3_wildchat.counts(sampled, excluded)
    # The sizes are read here rather than as split's defaults, so that a test can make them small.
    test, train = v3_wildchat.split(sampled, excluded, seed=v3_wildchat.SEED, n_test=v3_wildchat.N_TEST,
                                    n_train=v3_wildchat.N_TRAIN)
    print(f"WildChat ({wildchat.WILDCHAT_REPO} at {wildchat.WILDCHAT_REVISION[:12]}, {len(paths)} files):")
    print(f"  rows after the v3 filter (English, not toxic, any country): {rows['rows_after_filter']:,}")
    print(f"  users in those rows: {rows['users_in_rows']:,}; "
          f"outside real-test: {rows['users_in_rows_outside_real_test']:,}; "
          f"US users among them: {rows['us_users_in_rows_outside_real_test']:,}")
    print(f"  items after dedupe: {counts['items_after_dedupe']:,}")
    # The dedupe drops whole users (repeated conversations, templates), so the sample has fewer than the rows.
    print(f"  users in the sample: {counts['users']:,}; outside real-test: {counts['users_outside_real_test']:,}; "
          f"US users among them: {counts['us_users_outside_real_test']:,}")
    print(f"  {pools.WILDCHAT_TEST}: {len(test):,} items from {_users(test):,} US users")
    print(f"  {pools.WILDCHAT_TRAIN}: {len(train):,} items from {_users(train):,} users")
    record = {"repo": wildchat.WILDCHAT_REPO, "revision": wildchat.WILDCHAT_REVISION, "filter": v3_wildchat.FILTER,
              "test_country": v3_wildchat.TEST_COUNTRY, "excluded": f"the users of {v3_wildchat.EXCLUDED_POOL}",
              "excluded_users": len(excluded), "seed": v3_wildchat.SEED, **rows, **counts,
              "pool_sizes": {pools.WILDCHAT_TEST: len(test), pools.WILDCHAT_TRAIN: len(train)}, "versions": _versions()}
    return test, train, record


def _users(items: list[Item]) -> int:
    return len({wildchat.user_of(item) for item in items})


def _search_pools(external: Path) -> tuple[list[Item], list[Item], dict]:
    paths = search.download(external)
    readers = {"nq": search.read_nq, "msmarco": search.read_msmarco, "orcas": lambda files: search.read_orcas(files[0])}
    rows = {name: _Counted(readers[name](files)) for name, files in paths.items()}
    found = search.candidates(rows.get("nq"), rows.get("msmarco"), rows.get("orcas"))
    items = search.draw(found, seed=search.SEED, sizes=search.SIZES)
    test, train = search.split(items)
    print("Search queries:")
    sources = {}
    for name, source in search.SOURCES.items():
        sources[name] = {key: list(value) if isinstance(value, tuple) else value for key, value in source.items()}
        if not source["use"]:
            navigational = "; Navigational comes from synthetic chats only" if name == "orcas" else ""
            print(f"  {name}: not used (use is False in search.SOURCES: {source['licence']}){navigational}")
            continue
        counts = {"rows": rows[name].n, "candidates": len(found[name]),
                  "sample": sum(item.source == name for item in items),
                  "test": sum(item.source == name for item in test), "train": sum(item.source == name for item in train)}
        by_type = ""
        if name == "msmarco":
            found_kinds = Counter(meta["query_type"] for _, meta in found[name].values())
            kinds = {kind: found_kinds[kind] for kind in search.MSMARCO_TYPES}
            counts["candidates_by_type"] = kinds
            by_type = f" ({', '.join(f'{kind} {n:,}' for kind, n in kinds.items())})"
        sources[name].update(counts)
        print(f"  {name}: {counts['rows']:,} rows, {counts['candidates']:,} candidates{by_type}, {counts['sample']:,} "
              f"sampled: {counts['test']:,} test, {counts['train']:,} train")
    print(f"  {pools.SEARCH_TEST}: {len(test):,} queries; {pools.SEARCH_TRAIN}: {len(train):,} queries")
    record = {"seed": search.SEED, "sizes": search.SIZES, "msmarco_types": list(search.MSMARCO_TYPES),
              "test_share": search.TEST_SHARE, "sources": sources,
              "pool_sizes": {pools.SEARCH_TEST: len(test), pools.SEARCH_TRAIN: len(train)}, "versions": _versions()}
    return test, train, record


class _Counted:
    """Passes rows through and counts them, so a source's rows can stream into search.candidates."""

    def __init__(self, rows: Iterable):
        self.rows, self.n = rows, 0

    def __iter__(self) -> Iterator:
        for row in self.rows:
            self.n += 1
            yield row


def _versions() -> dict[str, str]:
    """The versions that made the pools, as chatcls.cli records them for v1's, so a rebuild can be traced."""
    packages = ("numpy", "pandas", "pyarrow", "huggingface_hub")
    return {"python": platform.python_version(), **{name: importlib.metadata.version(name) for name in packages}}


def _cells(args: argparse.Namespace) -> None:
    """Freeze the split's cell pool: N_TRAIN_CELLS cells for train unless --n says otherwise; --n for test."""
    n = args.n
    if n is None:
        if args.split == "test":
            raise ValueError("v3-cells --split test needs --n N, the number of test cells the pilot's simulation picked")
        n = gen.N_TRAIN_CELLS
    gen.freeze_cells(args.split, n)
    name = gen.RUNS[args.split]["cells"]
    made = [v3_cells.cell_from_dict(row) for row in store.read_records(name)]
    kinds = Counter(cell.need.main for cell in made)
    yes = sum(cell.need.commercial for cell in made)
    print(f"Froze {name}: {len(made):,} cells ({', '.join(f'{label} {kinds[label]:,}' for label in MAIN_LABELS)}; "
          f"Commercial yes on {yes:,}). MANIFEST.json has its sha256 and v3_cells.")


def _gen(args: argparse.Namespace) -> None:
    """Send the split's generator job through jobs.run_job, on the job's line, then collect its chats; or, with
    --freeze, freeze its chat pool."""
    split = args.split
    run = gen.RUNS[split]
    if args.freeze:
        if args.budget is not None or args.only is not None or args.peak_ok:
            raise ValueError("v3-gen --freeze sends nothing, so it takes no --budget, --only or --peak-ok")
        gen.freeze(split, partial=args.partial)
        items = store.read_pool(run["pool"])
        found = gen.collect(split)        # results.jsonl is as freeze left it, so this only counts
        platforms = Counter(item.platform for item in items)
        cells_in = len({pools.unit_of(item) for item in items})     # one unit per cell
        print(f"Froze {run['pool']}: {len(items):,} chats from {cells_in:,} cells ("
              + ", ".join(f"{name} {platforms[name]:,}" for name in PLATFORMS)
              + f"); {len(found['skips']):,} SKIP lines; {len(found['incomplete']):,} cells incomplete. MANIFEST.json "
              "has its sha256 and v3_synthetic.")
        return
    if args.partial:
        raise ValueError("--partial goes with --freeze")
    if args.budget is None:
        raise ValueError("v3-gen needs --budget USD, the most this run may spend (or --freeze)")
    if store._pool_path(run["pool"]).exists():
        raise store.PoolExists(f"{run['pool']} is frozen, so no chat sent now could join it; nothing was sent")
    name = gen.make_job(split)
    only = None if args.only is None else [paste_id.strip() for paste_id in args.only.split(",") if paste_id.strip()]
    line = run["line"]
    print(_line_status(line))
    result = jobs.run_job(name, args.budget, gen.check, peak_ok=args.peak_ok, only=only)
    taken = "of the pastes --only names" if only is not None else "of the job's pastes"
    print(f"{name}: this run spent ${result['cost']:.4f}; {taken}, {len(result['unfinished']):,} are still to send and "
          f"{len(result['failed']):,} finished with no try that passed. Line {line} now: spent "
          f"${result['line_spent']:.4f}, left ${result['line_left']:.4f}.")
    found = gen.collect(split)
    folder = jobs.jobs_root() / name
    shown = folder.relative_to(REPO_ROOT) if folder.is_relative_to(REPO_ROOT) else folder
    print(f"Collected from each paste's best try: {len(found['accepted']):,} cells accepted, "
          f"{len(found['incomplete']):,} incomplete or not sent yet, {len(found['skips']):,} SKIP lines, "
          f"{len(found['chats']):,} chats in {shown}/results.jsonl; the replies are {shown}/<paste>.<try>.txt.")
    # The chats that name a label get their own list, so the many length warnings cannot hide them from a smoke run.
    named = [warning for warning in found["warnings"] if gen.NAMES_A_LABEL in warning]
    other = [warning for warning in found["warnings"] if gen.NAMES_A_LABEL not in warning]
    if named:
        print(f"Chats that name a label ({len(named):,}; the templates forbid it, and the chats were kept):")
        for warning in named[:20]:
            print(f"  {warning}")
        if len(named) > 20:
            print(f"  and {len(named) - 20:,} more")
    if other:
        print(f"Other warnings ({len(other):,}; the chats were kept), the first five:")
        for warning in other[:5]:
            print(f"  {warning}")


def _line_status(line: int) -> str:
    cap, spent = budget.LINES[line]["cap"], budget.line_spent(line)
    return f"Line {line} ({budget.LINES[line]['job']}): cap ${cap:.2f}, spent ${spent:.4f}, left ${cap - spent:.4f}."
