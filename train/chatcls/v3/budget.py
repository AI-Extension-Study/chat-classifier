"""v3's budget: the design's eight lines of $5 and $10, each a hard cap on its own job (user, 2026-12-02).

train/config/v3_budget.json holds the lines: the account that pays, the job, the cap in dollars. A line has spent
what the ledgers of its job folders say (jobs.job_spent): every cost logged, plus the reserve of every request not
settled yet, which may still be billed. A run spends at most what its line has left (budget_for), and holds the
line's lock for the whole run, so two runs never spend from one line at once.
"""

import json
import math
import os
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from chatcls import store
from chatcls.taxonomy import REPO_ROOT

BUDGET_FILE = REPO_ROOT / "train" / "config" / "v3_budget.json"
ACCOUNTS = ("deepseek", "anthropic")
LEFT_FLOOR = 0.001                         # a line with this much left, or less, sends nothing more


class LineBusy(Exception):
    """Another run holds the line's lock, or a run that crashed left it behind."""


class OverBudget(Exception):
    """The line has $0.001 or less left."""


def _load(path: Path) -> dict[int, dict]:
    lines = {}
    for n, line in json.loads(path.read_text(encoding="utf-8")).items():
        if not (n.isdigit() and isinstance(line, dict) and set(line) == {"account", "job", "cap"}
                and line["account"] in ACCOUNTS and isinstance(line["cap"], (int, float)) and line["cap"] > 0):
            raise ValueError(f"{path}: line {n} is not an account, a job and a cap above 0: {line!r}")
        lines[int(n)] = line
    return lines


LINES: dict[int, dict] = _load(BUDGET_FILE)


def _check(line: int) -> dict:
    if isinstance(line, bool) or line not in LINES:
        raise ValueError(f"no budget line {line}: the lines are {', '.join(map(str, LINES))} (train/config/v3_budget.json)")
    return LINES[line]


def line_spent(line: int) -> float:
    """What the line has spent: the sum of job_spent over the jobs whose job.json names it."""
    _check(line)
    from chatcls.v3 import jobs            # here, since jobs imports this module for its runs

    return sum(jobs.job_spent(name) for name in jobs.job_names() if jobs.read_job(name, pastes=False)["line"] == line)


def remaining(line: int) -> float:
    return _check(line)["cap"] - line_spent(line)


def budget_for(line: int, asked: float) -> float:
    """What a run on the line may spend: the budget asked for, or what the line has left if that is less. Raises
    OverBudget when $0.001 or less is left, and ValueError for a budget that is not a number of dollars from 0 up."""
    if isinstance(asked, bool) or not isinstance(asked, (int, float)) or not math.isfinite(asked) or asked < 0:
        raise ValueError(f"budget {asked!r}: give the most this run may spend, in dollars")
    left = remaining(line)
    if left <= LEFT_FLOOR:
        raise OverBudget(_over_budget(line, left))
    return min(asked, left)


def _over_budget(line: int, left: float) -> str:
    from chatcls.v3 import jobs

    held = {name: jobs.ledger(name)["held"] for name in jobs.job_names() if jobs.read_job(name, pastes=False)["line"] == line}
    held = {name: amount for name, amount in held.items() if amount > 0}
    message = f"line {line} ({LINES[line]['job']}) has ${max(left, 0):.4f} left of its ${LINES[line]['cap']:.2f} cap"
    if held:
        message += (f"; ${sum(held.values()):.4f} of its spending is the reserve of requests not settled yet ("
                    + ", ".join(f"{name} ${amount:.4f}" for name, amount in held.items())
                    + "). A run of a job whose batches are still out collects them, which frees what they did not cost")
    return message


@contextmanager
def line_lock(line: int) -> Iterator[Path]:
    """Hold the line: create data/v3/locks/line-<n>.lock, which no other run can create while it exists, and remove
    it when the block ends, however it ends, if it is still the file this run created: should a person delete it
    mid-run and another run take the line, that run's lock stays. Raises LineBusy if the file is there already."""
    _check(line)
    path = store.data_dir() / "v3" / "locks" / f"line-{line}.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            holder = " ".join(path.read_text(encoding="utf-8").split())[:200]
        except OSError:
            holder = ""
        raise LineBusy(f"line {line} is busy: {path} exists{f' ({holder})' if holder else ''}, so another run is "
                       f"spending from it. If no run is going (one crashed), delete {path} and run again.") from None
    own = os.fstat(fd)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"process {os.getpid()}, since {datetime.now(timezone.utc).isoformat(timespec='seconds')}\n")
        yield path
    finally:
        try:
            there = os.stat(path)
        except FileNotFoundError:
            there = None
        if there is not None and (there.st_dev, there.st_ino) == (own.st_dev, own.st_ino):
            path.unlink(missing_ok=True)
