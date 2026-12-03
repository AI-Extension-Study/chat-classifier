"""v3's commands for ./bin/paste, which chatcls/cli.py registers: v3-spend, v3-pools, v3-cells, v3-gen, v3-pilot,
v3-check, v3-vote, v3-pilot-report, v3-status, v3-train, v3-bench, v3-pick and v3-eval."""

import argparse
import importlib.metadata
import json
import logging
import math
import platform
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

from chatcls import api_run, store, wildchat
from chatcls.items import Item
from chatcls.taxonomy import PLATFORMS, REPO_ROOT
from chatcls.v3 import anthropic_run, budget, gen, jobs, pilot, pools, samples, search, votes
from chatcls.v3 import cells as v3_cells
from chatcls.v3 import wildchat as v3_wildchat
from chatcls.v3.labels import JUDGE, MAIN_LABELS, VOTERS, consensus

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
                                              "Claude Sonnet 5.5 on line 4), then collect its chats; or, with --freeze, "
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
    peak_ok = "let a DeepSeek job run at DeepSeek's peak hours, when its prices are twice the off-peak ones"
    pilot_ = commands.add_parser("v3-pilot", help="send a voter's pilot job: deepseek (line 2, from round 2 line 8) and "
                                                  "haiku (line 3) label the check-1 set, 500 messages of the training "
                                                  "pools; sonnet (line 3) the pilot set and the check-1 messages where "
                                                  "the two split")
    pilot_.add_argument("--voter", choices=VOTERS, required=True)
    pilot_.add_argument("--budget", type=float, required=True, help="the most this run may spend, in dollars")
    pilot_.add_argument("--round", type=int, default=1, help="the pilot's round (default 1); 2 and up are reruns after "
                                                             "a rule is sharpened, as pilot<K>-<voter>")
    pilot_.add_argument("--peak-ok", action="store_true", help=peak_ok)
    check_ = commands.add_parser("v3-check", help="send Claude Opus 5.5's check on line 7: set 1 is the check-1 set from "
                                                  f"the training pools, at most ${votes.CHECK1_CAP:.2f} over all its "
                                                  "rounds; set 2 is 1,000 messages of the test pools")
    check_.add_argument("--set", type=int, choices=votes.CHECK_SETS, required=True, dest="set_no")
    check_.add_argument("--budget", type=float, required=True, help="the most this run may spend, in dollars")
    check_.add_argument("--round", type=int, default=1, help="the check's round (default 1), as check<set>r<K>-opus")
    vote_ = commands.add_parser("v3-vote", help="send a voter's full vote: deepseek (line 2) and haiku (line 5) on every "
                                                "message of the six pools, test first, then dev, then train; sonnet "
                                                "(line 6) on the messages where the two split or a vote is missing")
    vote_.add_argument("--voter", choices=VOTERS, required=True)
    vote_.add_argument("--budget", type=float, required=True, help="the most this run may spend, in dollars")
    vote_.add_argument("--peak-ok", action="store_true", help=peak_ok)
    vote_.add_argument("--partial", action="store_true", help="with --voter sonnet: make the decider's job from the votes "
                                                              "so far, though a voter's job has pastes not finished (its "
                                                              "line ran dry); the job is then fixed, and votes that come "
                                                              "in later are never decided")
    report = commands.add_parser("v3-pilot-report", help="write reports/v3/pilot.md and pilot.json from a round's pilot "
                                                          "and check-1 jobs, with the proposed synthetic test size")
    report.add_argument("--round", type=int, default=1, help="the pilot's round (default 1)")
    commands.add_parser("v3-status", help="per pool: messages, each voter's votes, splits, decided and unresolved "
                                          "messages, and what each voter refused, left out or has not been sent")
    train_ = commands.add_parser("v3-train", help="train a candidate on the training pools' vote shares, choose its "
                                                  "learning rate and epoch on dev, and write "
                                                  "data/models/v3-candidate-<X>.bin and its record, .json")
    # train.CANDIDATES' letters, written out so that the other commands start without loading torch.
    train_.add_argument("--candidate", choices=("A", "B", "C"), required=True,
                        help="A: potion-base-8M, static; B: BERT-Mini; C: all-MiniLM-L6-v2")
    bench_ = commands.add_parser("v3-bench", help="time each candidate's model file in Chrome with the CPU throttled "
                                                  "4 times (ms per message at 160 tokens, load, memory), check its "
                                                  "labels against Python's, and write reports/v3/bench.json")
    bench_.add_argument("--self-check", action="store_true", help="check the memory measurement instead: a filled "
                                                                  "32 MB buffer must raise it by 30,000,000 bytes; "
                                                                  "measures no candidate and writes nothing")
    bench_.add_argument("--candidates", default="A,B,C", help="comma-separated letters (default A,B,C); with "
                                                              "--self-check, the first one's file is the one served")
    commands.add_parser("v3-pick", help="pick the candidate on dev under the speed budgets: the smallest file within "
                                        "0.02 of the best dev kappa; write reports/v3/pick.json")
    eval_ = commands.add_parser("v3-eval", help="score the picked candidate's model file on the test pools against the "
                                                "bar, and write reports/v3/report.md, metrics.json and confusion.json")
    eval_.add_argument("model_file", type=Path, help="the picked candidate's file, data/models/v3-candidate-<X>.bin")
    eval_.add_argument("--boot", type=int, default=2000, help="bootstrap resamples for the intervals (default 2000)")
    eval_.add_argument("--others", action="store_true", help="also score the other candidates' files in data/models/, "
                                                             "after the pick and for information only")
    return {"v3-spend": _spend, "v3-pools": _pools, "v3-cells": _cells, "v3-gen": _gen, "v3-pilot": _pilot,
            "v3-check": _check, "v3-vote": _vote, "v3-pilot-report": _pilot_report, "v3-status": _status,
            "v3-train": _train, "v3-bench": _bench, "v3-pick": _pick, "v3-eval": _eval}


# The loggers v3-train quiets while it runs: torch's (its exporter logs the opset it converts from and a missing
# torchvision), onnxscript's (its version converter), transformers' (its loading report; train.fetch refuses a
# checkpoint that leaves weights unfilled), and the root logger, where onnxruntime's quantizer logs.
QUIET_LOGGERS = ("torch", "onnxscript", "transformers", "")


@contextmanager
def _quiet(names: Sequence[str]) -> Iterator[None]:
    """The named loggers at ERROR inside the block, and at their own levels again after it. torch and transformers
    set their loggers' levels when they are imported, so the block starts after those imports."""
    loggers = [logging.getLogger(name) for name in names]
    levels = [logger.level for logger in loggers]
    for logger in loggers:
        logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        for logger, level in zip(loggers, levels):
            logger.setLevel(level)


def _train(args: argparse.Namespace) -> None:
    """train.run, once the labels it reads are finished (votes.check_finished), printing as it goes, with the
    libraries' log lines quiet so that the printout is the run's own. Each line is flushed: piped to a log, stdout is
    block-buffered, and a long run would show nothing until its buffer filled or the run ended."""
    def say(line: str) -> None:
        print(line, flush=True)

    votes.check_finished("v3-train", say=say)
    from chatcls.v3 import train     # here: it loads torch and transformers, which the other commands do without

    with _quiet(QUIET_LOGGERS):
        train.run(args.candidate, say=say)


def _shown(path: Path) -> Path:
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path


def _refuse_recorded(command: str) -> None:
    """Refuse v3-bench and v3-pick once evaluation has recorded version 3 (store.recorded_sha256), as v3-train and
    export.write_candidate do: its candidates are fixed, and metrics.json embeds bench.json and pick.json, so a new one
    could name another candidate than metrics.json."""
    recorded = store.recorded_sha256(3)
    if recorded is not None:
        raise ValueError(f"{command}: version 3 is recorded in {_shown(store.reports_dir() / 'v3' / 'metrics.json')} "
                         f"with model sha256 {recorded}, so its bench and pick records are fixed; a new candidate is "
                         "version 4's")


def _bench_letters(value: str) -> list[str]:
    """--candidates' letters, in the order given."""
    from chatcls.v3.model_file import CANDIDATES

    letters = [letter.strip() for letter in value.split(",")]
    if not value.strip() or len(set(letters)) != len(letters) or not set(letters) <= set(CANDIDATES):
        raise ValueError(f"--candidates takes letters of {', '.join(CANDIDATES)}, each once, comma-separated, not "
                         f"{value!r}")
    return letters


def _bench(args: argparse.Namespace) -> None:
    """bench.run_bench on each candidate's file, printing its numbers as it finishes, then bench.write; or, with
    --self-check, the self-check alone. It refuses first once version 3 is recorded, then, as every Run 3 command does,
    while the labels it reads are not finished (votes.check_finished): the dev items it measures on are the ones with a
    vote."""
    _refuse_recorded("v3-bench")
    votes.check_finished("v3-bench")
    from chatcls.v3 import bench     # here: its runs load torch through train.split

    folder = store.data_dir() / "models"
    paths = {letter: folder / f"v3-candidate-{letter}.bin" for letter in _bench_letters(args.candidates)}
    for path in paths.values():
        if not path.exists():
            raise ValueError(f"{_shown(path)} does not exist: train it (v3-train), since v3-pick needs all three "
                             "candidates, each with its bench result")
    if args.self_check:
        checked = bench.run_bench(next(iter(paths.values())), self_check=True)
        found = checked["self_check"]
        print(f"Self-check passed: in Chrome {checked['chrome_version']} with the CPU throttled {checked['throttle']} "
              f"times, a filled {found['allocated_bytes']:,}-byte ArrayBuffer raised the measured memory by "
              f"{checked['memory_bytes']:,} bytes (at least {found['required_bytes']:,} needed).")
        return
    results = {}
    for letter, path in paths.items():
        result = results[letter] = bench.run_bench(path)
        if len(results) == 1:
            print(f"In Chrome {result['chrome_version']} with the CPU throttled {result['throttle']} times, "
                  f"{'one thread' if result['threads'] == 1 else str(result['threads']) + ' threads'}, "
                  f"{result['tokens']} tokens a message, {result['runs']} timed runs after {result['warmup']} warm-up "
                  "runs:")
        print(f"  {letter}: {_bench_line(result)}")
    print(f"Wrote {_shown(bench.write(results))}.")


def _bench_line(result: dict) -> str:
    """One candidate's numbers, the budgets it fails, and its runtime agreement."""
    from chatcls.v3 import bench

    timing, agreement = result["per_message_ms"], result["runtime_agreement"]
    names = {"per_message_ms": f"the per-message budget ({bench.BUDGET['per_message_ms']:g} ms)",
             "load_ms": f"the load budget ({bench.BUDGET['load_ms']:,.0f} ms)",
             "memory_bytes": f"the memory budget ({bench.BUDGET['memory_bytes']:,} bytes)"}
    over = [names[key] for key, met in bench.meets(result).items() if not met]
    return (f"median {timing['median']:.2f} ms per message (mean {timing['mean']:.2f}, p95 {timing['p95']:.2f}), load "
            f"{result['load_ms']:,.0f} ms, memory {result['memory_bytes']:,} bytes; "
            f"{'over ' + ' and '.join(over) if over else 'meets every budget'}. Browser labels match Python's on "
            f"{agreement['matching']} of {agreement['n']} dev items, largest probability difference "
            f"{agreement['max_abs_diff']:.2g}.")


def _pick(args: argparse.Namespace) -> None:
    """pick.pick on the candidates' files, records and bench results, unless version 3 is recorded and once the labels
    are finished (votes.check_finished), printing the table, what was dropped and why, the best and the pick, then
    pick.write."""
    from chatcls.v3 import pick

    _refuse_recorded("v3-pick")
    votes.check_finished("v3-pick")
    result = pick.pick(pick.load(), votes.dev_labels_sha256())
    print("Candidates (dev: main-label kappa with the voted labels; Chrome: median ms per message, load ms and memory "
          "bytes):")
    for letter, row in result["table"].items():
        agreement = row["runtime_agreement"]
        print(f"  {letter}: dev kappa {row['dev_kappa']:.3f}, {row['bytes']:,} bytes; "
              f"{row['per_message_ms']['median']:.2f} ms, {row['load_ms']:,.0f} ms, {row['memory_bytes']:,} bytes; "
              f"browser labels match Python's on {agreement['matching']} of {agreement['n']}")
    for letter, reason in result["dropped"].items():
        print(f"Dropped: {letter} ({reason}).")
    if not result["dropped"]:
        print("Dropped: none.")
    if result["best"] is None:
        print("Best dev kappa among the rest: none, every candidate was dropped.")
        print("Pick: none. No candidate meets the speed budgets with the labels it was evaluated on, so v3 stays out "
              "of the extension (design: Speed budgets for the extension).")
    else:
        best, chosen = result["best"], result["pick"]
        print(f"Best dev kappa among the rest: {best['dev_kappa']:.3f} ({best['candidate']}).")
        print(f"Pick: {chosen}, the smallest file within {pick.MARGIN:g} of the best (dev kappa "
              f"{result['table'][chosen]['dev_kappa']:.3f}).")
        # The controller's ruling on speed: a dropped candidate this much better stops Run 3 for the user. Five
        # decimals, so a difference near the margin reads as it is.
        for found in result["dropped_better"]:
            picked = result["table"][chosen]["dev_kappa"]
            print(f"{found['candidate']} beats the pick, {chosen}, by {found['by']:.5f} on dev "
                  f"({found['dev_kappa_main']:.5f} against {picked:.5f}) but was dropped: "
                  f"{'; '.join(found['reasons'])}. Stop before v3-eval and ask the user.")
    print(f"Wrote {_shown(pick.write(result))}.")


def _eval(args: argparse.Namespace) -> None:
    """evaluate.evaluate on the picked file and its report, written before anything else is scored; then, with
    --others, evaluate.others on each other candidate's file in data/models/, and the report again with them. Prints
    the verdict, each rule with what it needs and what was found, the unbiased model, what was scored, the other
    candidates and the paths written.

    A refusal while scoring another candidate leaves the pick's report as written and ends the command with one line
    naming that candidate and the reason, and exit code 1. Each other candidate is scored by itself so that the line
    can name it; others scores on the same messages and resamples either way.

    Nothing is read for scoring until the votes and Opus's check 2 are finished (votes.check_finished)."""
    votes.check_finished("v3-eval", check2=True)
    from chatcls.v3 import evaluate     # here: it loads onnxruntime, which the other commands do without
    from chatcls.v3.model_file import CANDIDATES

    result = evaluate.evaluate(args.model_file, n_boot=args.boot)
    version, picked = result["model"]["classifier_version"], result["model"]["candidate"]
    folder = store.reports_dir() / f"v{version}"
    path = evaluate.write_report(result, folder)
    print(evaluate.verdict(result))
    for what, needs, found, holds in evaluate.bar_rows(result):
        print(f"  {what}: {found}; needs {needs}. {'Holds' if holds else 'Fails'}.")
    print(evaluate.unbiased_line(result))
    scored = [f"{name} {counts['main']['scored']:,} of {counts['items']:,} messages"
              for name, counts in result["pools"].items()]
    print(f"Scored on the main label: {', '.join(scored)}; a message without a voted label is left out.")
    refused = None
    if args.others:
        models = store.data_dir() / "models"
        paths = {letter: models / f"v{version}-candidate-{letter}.bin" for letter in CANDIDATES if letter != picked}
        found = None
        for letter, other in paths.items():
            if not other.exists():
                continue
            try:
                one = evaluate.others([other], n_boot=args.boot)
            except ValueError as error:
                refused = (f"--others: candidate {letter} was not scored ({error}), so the report written is the "
                           f"pick's alone, as v3-eval writes it without --others")
                break
            found = one if found is None else {**found, "candidates": {**found["candidates"], **one["candidates"]}}
        if refused is None:
            if found is not None:
                result["others"] = found
                path = evaluate.write_report(result, folder)
            print(evaluate.others_line(result) or "--others: data/models/ holds no other candidate's file, so none "
                                                  "was scored.")
    print(f"Wrote {_shown(path)}, metrics.json and confusion.json.")
    if refused is not None:
        raise ValueError(refused)


def spend_record() -> dict:
    """Per line its account, job, cap, spent, held and left; per job its line, provider, model, spent, and the reserve
    it holds for its unsettled requests (held, part of spent); and the totals. Spent counts every reserve not settled
    yet; a line's held is the sum of its jobs' held, so the report can say how much of spent is reserve."""
    per_job, held = {}, {}
    for name in jobs.job_names():
        job, ledger = jobs.read_job(name, pastes=False), jobs.ledger(name)
        per_job[name] = {"line": job["line"], "provider": job["provider"], "model": job["model"],
                         "spent": round(ledger["spent"], 6), "held": round(ledger["held"], 6), "unsettled": ledger["unsettled"]}
        held[job["line"]] = held.get(job["line"], 0.0) + ledger["held"]
    lines = {}
    for n, line in budget.LINES.items():
        spent = budget.line_spent(n)
        lines[str(n)] = {**line, "spent": round(spent, 6), "held": round(held.get(n, 0.0), 6),
                         "left": round(line["cap"] - spent, 6)}
    cap = sum(line["cap"] for line in budget.LINES.values())
    spent = sum(line["spent"] for line in lines.values())
    held_total = sum(line["held"] for line in lines.values())
    return {"lines": lines, "jobs": per_job, "total": {"cap": cap, "spent": round(spent, 6),
                                                       "held": round(held_total, 6), "left": round(cap - spent, 6)}}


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


# The label jobs: the pilot, Opus's checks and the full vote

def _budget(asked: float) -> float:
    """--budget, checked before anything is made."""
    if not math.isfinite(asked) or asked < 0:
        raise ValueError(f"--budget {asked!r}: give the most this run may spend, in dollars, from 0 up")
    return asked


def _pilot(args: argparse.Namespace) -> None:
    """Make the voter's pilot job for the round if it is not there yet, and send it. Sonnet's is made from the round's
    deepseek and haiku pilot votes, so only once both of those jobs are done."""
    voter, round_no = args.voter, args.round
    name = votes.pilot_job(voter, round_no)
    _budget(args.budget)
    if voter == "sonnet":
        again = f" --round {round_no}" if round_no > 1 else ""
        needed = {votes.pilot_job(other, round_no): f"./bin/paste v3-pilot --voter {other}{again} --budget USD"
                  for other in VOTERS[:2]}
        _refuse_unfinished(_voter_jobs(needed), needed)
    votes.make_job(name, pilot.job_items(voter, round_no), voter=voter, line=votes.pilot_line(voter, round_no))
    _send(name, args.budget, peak_ok=args.peak_ok)


def _check(args: argparse.Namespace) -> None:
    """Make Opus's check job for the set and round if it is not there yet, and send it. Check 1 spends at most
    votes.CHECK1_CAP over all its rounds, so check 2 keeps the rest of line 7."""
    name = votes.check_job(args.set_no, args.round)
    allowed = _budget(args.budget)
    items = samples.check1_items() if args.set_no == 1 else samples.check2_items()
    votes.make_job(name, items, voter=JUDGE, line=votes.CHECK_LINE)
    if args.set_no == 1:
        spent = sum(jobs.job_spent(job) for job in votes.check_jobs(1))
        allowed = max(0.0, min(allowed, votes.CHECK1_CAP - spent))
        print(f"Check 1 spends at most ${votes.CHECK1_CAP:.2f} of line {votes.CHECK_LINE} over all its rounds, so check 2 "
              f"keeps the rest; it has spent ${spent:.4f}, so this run may spend ${allowed:.4f}.")
    _send(name, allowed)


def _vote(args: argparse.Namespace) -> None:
    """Make the voter's vote job if it is not there yet, and send it: deepseek and haiku over every message of the six
    pools, the same pastes; sonnet over decider_items, once both of their jobs are done, or with --partial from the
    votes so far. The decider's job is made once: a later run sends what is left of it, whatever the voters' jobs
    hold by then."""
    voter = args.voter
    name = votes.VOTE_JOBS[voter]
    _budget(args.budget)
    if args.partial and voter != "sonnet":
        raise ValueError("--partial goes with --voter sonnet: it makes the decider's job from the votes so far")
    if voter == "sonnet" and name in jobs.job_names():
        print(f"{name} is made already, and fixed: this run sends what is left of it.")
        _send(name, args.budget, peak_ok=args.peak_ok)
        return
    if voter == "sonnet":
        needed = {votes.VOTE_JOBS[other]: f"./bin/paste v3-vote --voter {other} --budget USD" for other in VOTERS[:2]}
        left = _voter_jobs(needed)
        if not args.partial:
            _refuse_unfinished(left, needed, ", or, if its line cannot pay for the rest, pass --partial to make the "
                                             "decider's job from the votes so far")
    items = pools.read([*pools.TEST_POOLS, *pools.TRAIN_POOLS])
    if voter == "sonnet":
        items = votes.decider_items(items)
        if not items:
            print("No message needs the decider: deepseek and haiku agree on every one, and none lacks a vote.")
            return
    votes.make_job(name, items, voter=voter, line=votes.VOTE_LINES[voter])
    if args.partial:
        print("--partial: " + ", ".join(f"{job} {_pastes(len(ids))} not finished" for job, ids in left.items())
              + f". The decider's job {name} is made from the votes so far and is fixed from now on: votes that come in "
                "later are never decided.")
    _send(name, args.budget, peak_ok=args.peak_ok)


def _voter_jobs(needed: dict[str, str]) -> dict[str, list[str]]:
    """Each voter's job a decider's job is made from (needed maps it to the command that runs it), with its pastes not
    finished. Raises ValueError, before anything is made, for a job not made yet: the decider needs both voters'."""
    made = set(jobs.job_names())
    for name, command in needed.items():
        if name not in made:
            raise ValueError(f"job {name} is not made yet, and the decider's job is made from its votes: run {command} "
                             "first")
    return {name: votes.unfinished(name) for name in needed}


def _refuse_unfinished(left: dict[str, list[str]], needed: dict[str, str], instead: str = "") -> None:
    """Refuse while a voter's job has pastes not finished: the decider's job is made once, so one made early would leave
    out splits still to come. instead says what else the command can do."""
    for name, ids in left.items():
        if ids:
            raise ValueError(f"job {name} has {_pastes(len(ids))} not finished ({gen._some(ids)}), and the decider's job "
                             f"is made once, from its votes: finish it with {needed[name]}{instead}")


def _pastes(n: int) -> str:
    return f"{n:,} paste{'' if n == 1 else 's'}"


def _send(name: str, budget_: float, peak_ok: bool = False) -> None:
    """Run the job within budget_ on its line, printing the line's cap, spent and left before and after, and this run's
    spend; then collect its votes."""
    job = jobs.read_job(name)
    line = job["line"]
    print(_line_status(line))
    result = jobs.run_job(name, budget_, votes.check, peak_ok=peak_ok)
    print(f"{name}: this run spent ${result['cost']:.4f}; of the job's {len(job['pastes']):,} pastes, "
          f"{len(result['unfinished']):,} are still to send and {len(result['failed']):,} finished with no try that "
          "passed.")
    print(_line_status(line))
    found = votes.collect(name)
    asked = sum(len(paste["item_ids"]) for paste in job["pastes"])
    folder = jobs.jobs_root() / name
    shown = folder.relative_to(REPO_ROOT) if folder.is_relative_to(REPO_ROOT) else folder
    print(f"Collected from each paste's best try: {len(found):,} votes on the job's {asked:,} messages, in "
          f"{shown}/results.jsonl; the replies are {shown}/<paste>.<try>.txt.")


def _pilot_report(args: argparse.Namespace) -> None:
    result = pilot.compare(args.round)
    path = pilot.write(result, store.reports_dir() / "v3")
    shown = path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
    pick = result["sizing"]["pick"]
    proposed = (f"proposed synthetic test size: {pick:,} cells" if pick is not None
                else "no synthetic test size is affordable, and the report says why")
    print(f"Wrote {shown} and {shown.with_suffix('.json').name}; {proposed}.")


def _status(args: argparse.Namespace) -> None:
    """Per pool, and per training pool's dev part: messages, each voter's votes, splits, decided and unresolved
    messages, what each voter's finished pastes left without a vote, and what is not sent yet."""
    made = set(jobs.job_names())
    names = {voter: votes.VOTE_JOBS[voter] for voter in VOTERS if votes.VOTE_JOBS[voter] in made}
    by_item = votes.votes_of(list(names.values()))
    finished = {voter: _finished_items(name) for voter, name in names.items()}
    read = f"Votes in {', '.join(names.values())}." if names else "No vote job is made yet."
    print(f"{read} A split: deepseek and haiku differ on the main label or the flag. Decided: the message has a voted "
          "main label and flag. Refused or missing: a voter's finished paste gave the message no vote. Not sent yet: its "
          "paste is still to send.")
    for name in (*pools.TEST_POOLS, *pools.TRAIN_POOLS):
        items = pools.read([name], missing_ok=True)
        if not items:
            print(f"{name}: not made yet.")
            continue
        print(f"{name}: {_counts(items, by_item, finished)}")
        if name in pools.TRAIN_POOLS:
            print(f"  of which dev: {_counts([item for item in items if pools.is_dev(item)], by_item, finished)}")


def _finished_items(name: str) -> dict[str, bool]:
    """Each message of the job, and whether its paste is finished."""
    job = jobs.read_job(name)
    log = api_run.read_log(jobs.jobs_root() / name / "log.jsonl")
    return {item_id: api_run.finished(log.get(paste["id"], [])) for paste in job["pastes"] for item_id in paste["item_ids"]}


def _counts(items: Sequence[Item], by_item: dict, finished: dict[str, dict[str, bool]]) -> str:
    voted, missing, unsent = Counter(), Counter(), Counter()
    splits = decided = 0
    for item in items:
        found = {vote.voter: vote for vote in by_item.get(item.item_id, [])}
        for voter in VOTERS:
            done = finished.get(voter, {}).get(item.item_id)        # None: the voter's job does not hold the message
            voted[voter] += voter in found
            missing[voter] += done is True and voter not in found
            unsent[voter] += done is False
        first, second = found.get("deepseek"), found.get("haiku")
        splits += (first is not None and second is not None
                   and (first.main, first.commercial) != (second.main, second.commercial))
        if found:
            agreed = consensus(list(found.values()))
            decided += agreed.main is not None and agreed.commercial is not None

    def each(counts: Counter) -> str:
        return ", ".join(f"{voter} {counts[voter]:,}" for voter in VOTERS)

    return (f"{len(items):,} message{'' if len(items) == 1 else 's'}; votes {each(voted)}; splits {splits:,}; decided "
            f"{decided:,}, unresolved {len(items) - decided:,}; refused or missing {each(missing)}; not sent yet "
            f"{each(unsent)}.")
