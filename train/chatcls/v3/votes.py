"""v3's label jobs: the pastes that show the messages to a voter or to Opus, the check of a reply, and the votes that
come back (design: Labelling).

A label job is a job folder of kind label (jobs.py) whose pastes make_pastes builds with LABEL_TEMPLATE, the pinned v3
prompt; MODELS gives each labeller's provider and model. ordered puts test items first, then dev, then train, so a cap
that stops a job leaves training items unsent. collect reads each paste's best try (jobs.best_text with check) and
writes the job's results.jsonl; votes_of reads votes job by job, and refuses a job made with another prompt than the
current pin, so votes of two prompts never mix. Opus's labels (judge) are a check, never a vote.

The jobs and their budget lines (design: Budget): the pilot's DeepSeek part on line 2, from round 2 on the reserve
(line 8), its Anthropic parts on line 3; the full votes on lines 2, 5 and 6; Opus's two checks on line 7, where check 1
takes at most CHECK1_CAP in all its rounds, so check 2 keeps the rest. A rerun after a rule is sharpened is round K:
pilotK-<voter> and check1rK-opus (pilot_job, check_job).
"""

import hashlib
import json
import random
import re
from collections import Counter
from typing import Callable, Mapping, Sequence

import numpy as np

from chatcls import api_run, store, taxonomy
from chatcls.gen_replies import cell_id_of
from chatcls.items import Item
from chatcls.label_batches import build_label_batch
from chatcls.v3 import jobs, pools
from chatcls.v3.gen import _some, _try_of
from chatcls.v3.labels import (JUDGE, LABEL_TEMPLATE, VOTERS, Consensus, Vote, consensus, needs_decider,
                               parse_reply)

MAX_ITEMS = 40                 # a paste's items, and its characters: v1's caps (label_batches)
MAX_CHARS = 60_000
PASTE_SEED = 20261203
MODELS = {"deepseek": ("deepseek", "deepseek-flash"), "haiku": ("anthropic", "claude-haiku-5-5"),
          "sonnet": ("anthropic", "claude-sonnet-5-5"), "opus": ("anthropic", "claude-opus-5-5")}
VOTE_JOBS = {"deepseek": "vote-deepseek", "haiku": "vote-haiku", "sonnet": "vote-sonnet"}
VOTE_LINES = {"deepseek": 2, "haiku": 5, "sonnet": 6}
PILOT_LINES = {"deepseek": 2, "haiku": 3, "sonnet": 3}
RESERVE_LINE = 8               # DeepSeek's pilot from round 2 on
CHECK_LINE = 7
CHECK1_CAP = 2.0               # dollars, over every round of check 1
CHECK_SETS = (1, 2)
_LABELLERS = {pair: name for name, pair in MODELS.items()}
_PARTS = ("test", "dev", "train")


# The jobs' names and lines

def _round(round_no: int) -> int:
    if isinstance(round_no, bool) or not isinstance(round_no, int) or round_no < 1:
        raise ValueError(f"round {round_no!r}: give a whole number from 1")
    return round_no


def _voter(voter: str) -> str:
    if voter not in VOTERS:
        raise ValueError(f"voter {voter!r}: use one of {', '.join(VOTERS)}")
    return voter


def pilot_job(voter: str, round_no: int = 1) -> str:
    """pilot-<voter> in round 1, pilot<K>-<voter> in round K."""
    _voter(voter)
    return f"pilot-{voter}" if _round(round_no) == 1 else f"pilot{round_no}-{voter}"


def pilot_line(voter: str, round_no: int = 1) -> int:
    """The line a voter's pilot spends from: DeepSeek's moves to the reserve from round 2 on."""
    _voter(voter)
    return RESERVE_LINE if voter == "deepseek" and _round(round_no) > 1 else PILOT_LINES[voter]


def check_job(set_no: int, round_no: int = 1) -> str:
    """check<set>-opus in round 1, check<set>r<K>-opus in round K."""
    if set_no not in CHECK_SETS or isinstance(set_no, bool):
        raise ValueError(f"check set {set_no!r}: use 1 or 2")
    return f"check{set_no}-{JUDGE}" if _round(round_no) == 1 else f"check{set_no}r{round_no}-{JUDGE}"


def check_jobs(set_no: int) -> list[str]:
    """The made jobs of a check set, every round's: check<set>-opus and check<set>r<K>-opus."""
    check_job(set_no)
    named = re.compile(rf"check{set_no}(r[0-9]+)?-{JUDGE}")
    return [name for name in jobs.job_names() if named.fullmatch(name)]


# The order of the items and the pastes

def _part(item: Item) -> str:
    """test, dev or train, by the item's pool (meta["pool"], which pools.read sets) and, in a training pool,
    pools.is_dev. Raises ValueError for an item with no pool or a pool that is not one of v3's six."""
    pool = (item.meta or {}).get("pool")
    if pool in pools.TEST_POOLS:
        return "test"
    if pool in pools.TRAIN_POOLS:
        return "dev" if pools.is_dev(item) else "train"
    what = "names no pool" if pool is None else f"is from pool {pool!r}, not one of v3's six"
    raise ValueError(f"item {item.item_id} {what}, so whether it is test, dev or train cannot be told; read the items "
                     "with pools.read, which names each one's pool")


def _parts(items: Sequence[Item]) -> dict[str, list[Item]]:
    """The items by part, each part sorted by id and shuffled with PASTE_SEED."""
    parts: dict[str, list[Item]] = {part: [] for part in _PARTS}
    seen: set[str] = set()
    for item in items:
        part = _part(item)
        if item.item_id in seen:
            raise ValueError(f"item {item.item_id} is given twice")
        seen.add(item.item_id)
        parts[part].append(item)
    for members in parts.values():
        members.sort(key=lambda item: item.item_id)
        random.Random(PASTE_SEED).shuffle(members)
    return parts


def ordered(items: Sequence[Item]) -> list[Item]:
    """The items test first (meta["pool"] in pools.TEST_POOLS), then dev (pools.is_dev), then train, each part sorted by
    id and shuffled with random.Random(PASTE_SEED), so the same items in any order come out the same. A cap that stops a
    job then leaves training items unsent, not test or dev ones. Raises ValueError for an item with no pool or a pool
    that is not one of v3's six, and for an item given twice."""
    return [item for members in _parts(items).values() for item in members]


def _cell(item: Item) -> tuple[str, str]:
    """What a paste holds at most one of: a synthetic chat's cell, or the item itself (v1's _cell_key)."""
    cell = cell_id_of(item)
    return ("cell", cell) if cell is not None else ("item", item.item_id)


def make_pastes(items: Sequence[Item]) -> list[dict]:
    """The label pastes for items, P0001, P0002, ...: each {"id", "kind": "label", "paste", "item_ids"}, its id also its
    batch id.

    The items go in ordered's order, part by part, so no paste mixes test, dev and train. Each paste is v1's
    build_label_batch over the part's items not placed yet, in order, at most MAX_ITEMS items and MAX_CHARS characters
    with LABEL_TEMPLATE, passing over an item whose cell is in the paste already: it waits for the next paste, as in
    v1's _one_per_cell, since a cell's explicit version beside its terse ones would show the voter the need behind them
    and tie their labels together. The same items always give the same pastes. Raises ValueError for no items, and as
    ordered does."""
    if not items:
        raise ValueError("no items to paste")
    template = taxonomy.load_prompt(LABEL_TEMPLATE)
    pastes: list[dict] = []
    for left in _parts(items).values():
        while left:
            paste_id = f"P{len(pastes) + 1:04d}"
            chosen, cells, looked = [], set(), 0
            for item in left:
                if len(chosen) == MAX_ITEMS:
                    break
                looked += 1
                cell = _cell(item)
                if cell not in cells:
                    cells.add(cell)
                    chosen.append(item)
            text, ids = build_label_batch(paste_id, chosen, template, MAX_ITEMS, MAX_CHARS)
            placed = set(ids)
            # What the paste passed over or had no room for keeps its place at the front.
            left = [item for item in left[:looked] if item.item_id not in placed] + left[looked:]
            pastes.append({"id": paste_id, "kind": "label", "paste": text, "item_ids": ids})
    return pastes


def make_job(name: str, items: Sequence[Item], *, voter: str, line: int) -> str:
    """The label job name of the labeller voter (one of MODELS) over items, on budget line `line`, made with make_pastes
    if it is not there yet; returns name. Making it again with the same items, labeller and line gives the same job, and
    anything else is refused (jobs.create_job), since a job folder is never rewritten."""
    if voter not in MODELS:
        raise ValueError(f"labeller {voter!r}: use one of {', '.join(MODELS)}")
    provider, model = MODELS[voter]
    jobs.create_job(name, line=line, provider=provider, model=model, kind="label", template=LABEL_TEMPLATE,
                    pastes=make_pastes(items))
    return name


def unfinished(name: str) -> list[str]:
    """The job's pastes not finished: no try passed check, and fewer than api_run.TRIES tries are logged. A paste in a
    batch that is out, or in a create that may have made one, is among them, since its try is not logged yet."""
    job = jobs.read_job(name)
    log = api_run.read_log(jobs.jobs_root() / name / "log.jsonl")
    return [paste["id"] for paste in job["pastes"] if not api_run.finished(log.get(paste["id"], []))]


# Replies and votes

def check(paste: dict, text: str) -> tuple[bool, str, int]:
    """Whether a reply to the paste has a valid row for every item, why not, and how many valid rows it has; -1 when
    parse_reply finds it fatal (empty, the prompt itself, another batch's reply, a numbering it cannot trust). A number
    given twice keeps none of its rows (parse_reply), so those items count as missing and the paste goes again. The
    paste's id is its batch id."""
    reply = parse_reply(text, paste["id"], len(paste["item_ids"]))
    if reply.fatal:
        return False, reply.fatal, -1
    missing = len(paste["item_ids"]) - len(reply.rows)
    return not missing, f"{missing} items without a valid row" if missing else "", len(reply.rows)


def _labeller(job: dict) -> str:
    """A label job's labeller: a voter, or JUDGE. Raises ValueError for any other job."""
    name = job["job"]
    if job.get("kind") != "label" or job.get("template") != LABEL_TEMPLATE:
        raise ValueError(f"job {name} is not a v3 label job: its kind is {job.get('kind')!r} and its template "
                         f"{job.get('template')!r}")
    labeller = _LABELLERS.get((job.get("provider"), job.get("model")))
    if labeller is None:
        raise ValueError(f"job {name}'s model {job.get('model')!r} is none of v3's labellers' ({', '.join(MODELS)})")
    return labeller


def as_vote(row: Mapping) -> Vote:
    """A results.jsonl row as a Vote: a dict, or a row of a table read from the file. A table holds a flag as a numpy
    bool, which consensus refuses, so it is cast to bool; any other value than True or False is refused, since bool()
    would make "no" True."""
    flag = row["commercial"]
    if not isinstance(flag, (bool, np.bool_)):
        raise ValueError(f"item {row['item_id']}: the commercial flag {flag!r} is not True or False")
    return Vote(row["item_id"], row["voter"], row["main"], bool(flag))


def collect(name: str) -> list[Vote]:
    """The job's votes from each paste's best try (jobs.best_text with check): one for each item that try gives a valid
    row, by the job's labeller (a voter, or JUDGE for an Opus job), pastes in job order and items in paste order.

    Rewrites the job's results.jsonl from them, one line per vote, {item_id, voter, main, commercial, paste, try,
    model}, model being the one the API reported, and only when its bytes change. A paste with no usable try gives no
    votes. Raises ValueError for a job that is not a v3 label job."""
    job = jobs.read_job(name)
    labeller = _labeller(job)
    folder = jobs.jobs_root() / name
    log = api_run.read_log(folder / "log.jsonl")
    rows = []
    for paste in job["pastes"]:
        text = jobs.best_text(name, paste["id"], check)
        if text is None:
            continue
        entry = _try_of(folder, paste["id"], log.get(paste["id"], []), text)
        reply = parse_reply(text, paste["id"], len(paste["item_ids"]))
        rows += [{"item_id": paste["item_ids"][n - 1], "voter": labeller, "main": found.main, "commercial": found.commercial,
                  "paste": paste["id"], "try": entry["try"], "model": entry.get("model")}
                 for n, found in sorted(reply.rows.items())]
    data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")
    path = folder / "results.jsonl"
    if not (path.exists() and path.read_bytes() == data):
        with store._replacing(path) as tmp:
            tmp.write_bytes(data)
    return [as_vote(row) for row in rows]


def votes_of(names: Sequence[str], *, current_prompt_only: bool = True) -> dict[str, list[Vote]]:
    """Each item's votes in the named vote jobs (collect, job by job), by item id, in the order of names.

    Raises ValueError, before collecting anything, for a job named twice, a job that is not a voter's label job (Opus's
    labels are a check, which judge reads), and, unless current_prompt_only is False, a job made with another prompt
    than LABEL_TEMPLATE's current pin: votes of two prompts never mix. The pilot report reads with False, so each round
    is read as it was made. Also raises ValueError for an item with two votes by one voter."""
    repeated = sorted(name for name, count in Counter(names).items() if count > 1)
    if repeated:
        raise ValueError(f"jobs named more than once: {', '.join(repeated)}")
    pin = taxonomy.PINNED[LABEL_TEMPLATE]
    for name in names:
        job = jobs.read_job(name, pastes=False)
        if _labeller(job) == JUDGE:
            raise ValueError(f"job {name} is {JUDGE}'s, whose labels are a check, never a vote: judge reads them")
        if current_prompt_only and job["template_sha256"] != pin:
            raise ValueError(f"job {name} was made with {LABEL_TEMPLATE} at sha256 {job['template_sha256']}, and its "
                             f"current pin is {pin}: its votes are another prompt's, so they are not read with this one's")
    by_item: dict[str, list[Vote]] = {}
    for name in names:
        for vote in collect(name):
            held = by_item.setdefault(vote.item_id, [])
            if any(other.voter == vote.voter for other in held):
                raise ValueError(f"item {vote.item_id} has two votes by {vote.voter} in jobs {', '.join(names)}")
            held.append(vote)
    return by_item


def judge(name: str) -> dict[str, Vote]:
    """Opus's labels in a check job (collect), by item id: a check, never a vote. Raises ValueError for a job whose
    labeller is not Opus."""
    labeller = _labeller(jobs.read_job(name, pastes=False))
    if labeller != JUDGE:
        raise ValueError(f"job {name} is {labeller}'s, a voter's: judge reads {JUDGE}'s check jobs only")
    return {vote.item_id: vote for vote in collect(name)}


def voted(items: Sequence[Item]) -> dict[str, Consensus]:
    """The consensus of each of the items that has a vote in the vote jobs made so far (VOTE_JOBS), by item id; an item
    with no vote is left out. Reads only jobs made with the current prompt (votes_of)."""
    made = set(jobs.job_names())
    by_item = votes_of([VOTE_JOBS[voter] for voter in VOTERS if VOTE_JOBS[voter] in made])
    return {item.item_id: consensus(by_item[item.item_id]) for item in items if item.item_id in by_item}


def needing_decider(items: Sequence[Item], deepseek: str, haiku: str) -> list[Item]:
    """The items whose votes in the job deepseek (deepseek's) and the job haiku (haiku's) differ on the main label or
    the flag, or of which one is missing, in ordered's order. Raises ValueError when a job is not made or is not that
    voter's, and as votes_of does."""
    for name, voter in ((deepseek, "deepseek"), (haiku, "haiku")):
        labeller = _labeller(jobs.read_job(name, pastes=False))
        if labeller != voter:
            raise ValueError(f"job {name} is {labeller}'s, not {voter}'s")
    by_item = votes_of([deepseek, haiku])
    return [item for item in ordered(items) if needs_decider(by_item.get(item.item_id, []))]


def decider_items(items: Sequence[Item]) -> list[Item]:
    """The items the decider votes on (needs_decider over vote-deepseek and vote-haiku): those where the two voters
    differ, and those one of them gave no vote (a refusal, an item left out after the last try, a paste not sent). In
    ordered's order, test first, so a cap that stops the decider leaves training items, which keep their two votes."""
    return needing_decider(items, VOTE_JOBS["deepseek"], VOTE_JOBS["haiku"])


# The labels a number rests on, as a digest

def labels_sha256(rows: Sequence[Sequence]) -> str:
    """The sha256 (hex) of json.dumps(rows sorted by item id, their first field, separators=(",", ":"),
    allow_nan=False): the fingerprint of the labels a record's numbers rest on. rows are voted_rows' or judge_rows'."""
    text = json.dumps(sorted(rows, key=lambda row: row[0]), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def voted_rows(items: Sequence[Item], consensus: Mapping[str, Consensus]) -> list[list]:
    """A row per item that has a consensus (voted gives one to every item with a vote): [item id, main, commercial,
    main_shares as a list, commercial_share], with None where the voters split and no decider voted. An item with no
    vote has no row."""
    return [[item.item_id, found.main, found.commercial, list(found.main_shares), found.commercial_share]
            for item in items if (found := consensus.get(item.item_id)) is not None]


def judge_rows(labels: Mapping[str, Vote]) -> list[list]:
    """A row per Opus label (judge's): [item id, main, commercial]."""
    return [[item_id, vote.main, vote.commercial] for item_id, vote in labels.items()]


def dev_labels_sha256() -> str:
    """labels_sha256 of the dev labels as they are now: voted_rows of the training pools' dev items that have a vote,
    the items train.split gives as dev and train.run scores each candidate against."""
    items = pools.read(pools.TRAIN_POOLS)
    return labels_sha256(voted_rows([item for item in items if pools.is_dev(item)], voted(items)))


# Run 3's guard: every number rests on finished labels

def _finish(name: str, budget: str = "USD") -> str:
    """The command that sends what is left of a job Run 3 reads; at --budget 0 it sends nothing new and collects a
    batch that is out."""
    if name == check_job(2):
        return f"./bin/paste v3-check --set 2 --budget {budget}"
    voter = next(voter for voter, job in VOTE_JOBS.items() if job == name)
    return f"./bin/paste v3-vote --voter {voter} --budget {budget}"


def _count(n: int, what: str) -> str:
    return f"{n:,} {what}{'' if n == 1 else 's'}"


def check_finished(command: str, *, check2: bool = False, say: Callable[[str], None] = print) -> None:
    """Refuse to run command (v3-train, v3-bench, v3-pick or v3-eval) while the labels it reads may still change, so
    that its numbers rest on the labels as they will stay. Called before anything is fetched, fitted, read for scoring
    or written.

    Raises ValueError, naming each job, what is unfinished (a count and some paste ids) and the command that finishes
    it, when: vote-deepseek or vote-haiku is not made; vote-sonnet is not made while decider_items over the six pools is
    not empty; a vote job has an unsettled intent, a batch out or a create open (jobs._batches_out, as gen.freeze reads
    it), whose results may still come in; or an unfinished paste (unfinished) of a vote job holds a test or dev message,
    or one in none of the pools read. With check2 (v3-eval), check2-opus too: made, no batch out, no unfinished paste.

    Unfinished pastes that hold only training messages outside dev do not stop it: the plan lets a capped decider leave
    training messages with the votes they have, which train as shares. say gets one line counting them."""
    made = set(jobs.job_names())
    items = pools.read([*pools.TEST_POOLS, *pools.TRAIN_POOLS], missing_ok=True)
    parts = {item.item_id: _part(item) for item in items}
    problems: list[str] = []
    counted: list[tuple[str, int, int]] = []        # (job, its training-only unfinished pastes, their messages)
    for voter in VOTERS:
        name = VOTE_JOBS[voter]
        if name in made:
            problems += _unfinished_problems(name, parts, counted, training_ok=True)
        elif voter != "sonnet":
            problems.append(f"job {name} is not made: run {_finish(name)}")
        elif VOTE_JOBS["deepseek"] in made and VOTE_JOBS["haiku"] in made:
            needing = [item.item_id for item in decider_items(items)]
            if needing:
                problems.append(f"job {name} is not made, and {_count(len(needing), 'message')} "
                                f"{'needs' if len(needing) == 1 else 'need'} the decider ({_some(needing)}): run "
                                f"{_finish(name)}")
    if check2:
        name = check_job(2)
        if name in made:
            problems += _unfinished_problems(name, parts, counted, training_ok=False)
        else:
            problems.append(f"job {name} is not made: run {_finish(name)}")
    if problems:
        raise ValueError(f"{command} needs finished labels: {'; '.join(problems)}")
    if counted:
        pastes = sum(n for _, n, _ in counted)
        say(f"{command}: {_count(pastes, 'label paste')} not finished, holding only training messages outside dev, "
            "which train on the votes they have, as shares: "
            + ", ".join(f"{name} {n:,} ({_count(messages, 'message')})" for name, n, messages in counted) + ".")


def _unfinished_problems(name: str, parts: Mapping[str, str], counted: list, *, training_ok: bool) -> list[str]:
    """What keeps job name from being finished, for check_finished: a batch out, and its unfinished pastes. With
    training_ok, pastes whose messages are all training ones outside dev (parts) are added to counted instead."""
    problems = []
    if jobs._batches_out(jobs.jobs_root() / name):
        problems.append(f"job {name} has a batch out (its results not all logged) or a create that may have made one: "
                        f"collect it with {_finish(name, '0')}, which sends nothing new")
    left = unfinished(name)
    if left:
        wanted = set(left)
        held = {paste["id"]: paste["item_ids"] for paste in jobs.read_job(name)["pastes"] if paste["id"] in wanted}
        stopping = [paste_id for paste_id in left
                    if not training_ok or any(parts.get(item_id) != "train" for item_id in held[paste_id])]
        if stopping:
            holding = ""
            if training_ok:
                holding = f" that {'holds' if len(stopping) == 1 else 'hold'} test or dev messages"
            problems.append(f"job {name} has {_count(len(stopping), 'paste')} not finished{holding} "
                            f"({_some(stopping)}): finish {'it' if len(stopping) == 1 else 'them'} with "
                            f"{_finish(name)}")
        else:
            counted.append((name, len(left), sum(len(held[paste_id]) for paste_id in left)))
    return problems
