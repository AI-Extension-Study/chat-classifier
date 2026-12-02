"""v3's commands for ./bin/paste, which chatcls/cli.py registers: so far v3-spend; later tasks add the rest."""

import argparse
import json
from typing import Callable

from chatcls import store
from chatcls.taxonomy import REPO_ROOT
from chatcls.v3 import anthropic_run, budget, jobs

# What v3's commands print as one line with exit code 1, like the paste loop's (chatcls.cli.LOOP_ERRORS).
ERRORS = (budget.LineBusy, budget.OverBudget, jobs.PeakHours, anthropic_run.ApiError, anthropic_run.IncompleteBatch,
          anthropic_run.OpenCreate)


def add_commands(commands) -> dict[str, Callable[[argparse.Namespace], None]]:
    """Add v3's commands to the CLI's subparsers, and return each one's handler by name."""
    spend = commands.add_parser("v3-spend", help="show each v3 budget line's cap, spending and what is left, then "
                                                 "each job's spending")
    spend.add_argument("--write", action="store_true", help="also write reports/v3/spend.json")
    return {"v3-spend": _spend}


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
