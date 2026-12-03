"""The pilot (design: Labelling, "Pilot first"): the items of each voter's pilot job, and the report that compares the
voters with each other and with Opus, and proposes the synthetic test's size, before the full vote is paid for.

A round's jobs are pilot-<voter> and check1-opus (round K: pilotK-<voter> and check1rK-opus; votes.pilot_job and
votes.check_job). DeepSeek and Haiku label the check-1 set, Sonnet the pilot set and the other check-1 items where they
split, and Opus the check-1 set. compare reads a round's jobs as they were made, whatever prompt that was (votes.votes_of
with current_prompt_only False), so a round's report can be made again after the prompt changes. No message text, and no
item id, goes in the report: only counts, rates, kappas and dollars.
"""

import json
from collections import Counter
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from chatcls import api_run, store
from chatcls.evaluate import _count, _kappa_text, _percent, _table, _width
from chatcls.items import Item
from chatcls.stats import cohen_kappa
from chatcls.taxonomy import PLATFORMS
from chatcls.v3 import anthropic_run, budget, gen, jobs, pools, samples, search, simulate, votes
from chatcls.v3 import wildchat as v3_wildchat
from chatcls.v3.labels import JUDGE, MAIN_LABELS, VOTERS, consensus, needs_decider

PAIRS = (("deepseek", "haiku"), ("deepseek", "sonnet"), ("haiku", "sonnet"))
GROUPS = ("wildchat", *search.SOURCES, "synthetic")
# The pools whose every message lines 2 and 5 label besides the synthetic test, which the sizing adds as 4 * n.
OTHER_POOLS = (pools.WILDCHAT_TRAIN, pools.WILDCHAT_TEST, pools.SEARCH_TRAIN, pools.SEARCH_TEST, pools.SYNTHETIC_TRAIN)
HAIKU = votes.MODELS["haiku"][1]
# Line 1's tokens a cell are DeepSeek's, the only measure there is before line 4 runs; Haiku's tokenizer and habits
# differ, so a test cell is priced 50% higher.
CELL_COST_FACTOR = 1.5
SIZED_LINES = (2, 4, 5, 6)


def job_items(voter: str, round_no: int = 1) -> list[Item]:
    """The items of a voter's pilot job in round_no: the check-1 set for deepseek and haiku; for sonnet, the pilot set
    and the other check-1 items where that round's deepseek and haiku pilot votes split or one is missing, in check-1's
    order. Raises ValueError for another voter, and as votes.needing_decider does."""
    if voter in ("deepseek", "haiku"):
        return samples.check1_items()
    if voter != "sonnet":
        raise ValueError(f"voter {voter!r}: use one of {', '.join(VOTERS)}")
    check1 = samples.check1_items()
    chosen = {item.item_id for item in samples.pilot_items()}
    split = {item.item_id for item in votes.needing_decider(check1, votes.pilot_job("deepseek", round_no),
                                                            votes.pilot_job("haiku", round_no))}
    return [item for item in check1 if item.item_id in chosen | split]


def compare(round_no: int = 1) -> dict:
    """The round's pilot report, as a dict that holds no message text and no item id.

    - between_voters: kappa and agreement of each pair of PAIRS on the pilot set, main label and flag apart, over the
      items both voted on;
    - against_opus: each voter's and the voted labels' kappa and agreement with Opus on the check-1 set;
    - confusion: the voted main label against Opus's on check 1 (rows Opus, MAIN_LABELS' order); most_confused: its
      three label pairs confused most often, either way, with the messages Opus gave either label;
    - splits: how often deepseek and haiku split on check 1, or a vote is missing (needs_decider), overall and by group;
    - intended: how often a synthetic check-1 chat's voted main label is the one it was written for, overall, by
      platform and by intended label;
    - costs: each labeller's measured cost a message, and lines 2, 5 and 6 at full size with the picked test size;
    - sizing: simulate.size_synthetic_test, with d the mean of deepseek's and haiku's disagreement with the voted main
      label on check 1, the voted shares of the synthetic check-1 chats, and a cell's cost from line 1's measured tokens
      per accepted cell at Haiku's batch prices, times CELL_COST_FACTOR;
    - wildchat_rule: simulate.share_pass for WildChat's 5,000 test messages, two a user, at the same d and the WildChat
      check-1 messages' voted shares.

    When no test size is affordable, sizing holds the error in place of the pick, with the table, and the costs are
    projected at the smallest size, so the report is still written.

    Reads the round's jobs, the training pools, line 1's job (gen-train) and the pools' sizes in MANIFEST.json, never a
    test pool. Raises ValueError for a round whose four jobs were made with different label prompts (their votes and
    Opus's labels would not be comparable), for a job, a pool or a record that is not there yet, and for a voter or a
    share with no messages to measure it on."""
    names = {voter: votes.pilot_job(voter, round_no) for voter in VOTERS}
    named = {**names, JUDGE: votes.check_job(1, round_no)}
    prompts = {name: jobs.read_job(name, pastes=False)["template_sha256"] for name in named.values()}
    if len(set(prompts.values())) > 1:
        raise ValueError(f"round {round_no}'s jobs were made with different label prompts, so its votes and Opus's labels "
                         "cannot be compared: " + ", ".join(f"{name} {sha256}" for name, sha256 in prompts.items()))
    check1, chosen = samples.check1_items(), samples.pilot_items()
    by_item = votes.votes_of(list(names.values()), current_prompt_only=False)
    opus = votes.judge(named[JUDGE])
    mine = {item_id: {vote.voter: vote for vote in found} for item_id, found in by_item.items()}
    voted = {item.item_id: consensus(by_item[item.item_id]) for item in check1 if item.item_id in by_item}
    labelled = {voter: {item_id for item_id, found in mine.items() if voter in found} for voter in VOTERS}
    labelled[JUDGE] = set(opus)
    asked = {labeller: _asked(name) for labeller, name in named.items()}
    result = {"round": round_no, "jobs": named, "prompts": prompts,
              "messages": {"check1": len(check1), "pilot": len(chosen),
                           "by_stratum": dict(Counter(pools.stratum_of(item) for item in check1))},
              "labelled": {labeller: {"asked": len(asked[labeller]), "labelled": len(asked[labeller] & labelled[labeller])}
                           for labeller in named}}
    result["between_voters"] = {
        f"{a}-{b}": _scores([(mine.get(item.item_id, {}).get(a), mine.get(item.item_id, {}).get(b)) for item in chosen])
        for a, b in PAIRS}
    result["against_opus"] = {
        **{voter: _scores([(mine.get(item.item_id, {}).get(voter), opus.get(item.item_id)) for item in check1])
           for voter in VOTERS},
        "voted": _scores([(voted.get(item.item_id), opus.get(item.item_id)) for item in check1])}
    matrix = np.zeros((len(MAIN_LABELS), len(MAIN_LABELS)), dtype=int)
    for item in check1:
        found, truth = voted.get(item.item_id), opus.get(item.item_id)
        if found is not None and found.main is not None and truth is not None:
            matrix[MAIN_LABELS.index(truth.main), MAIN_LABELS.index(found.main)] += 1
    result["confusion"] = {"rows": "opus", "columns": "voted", "labels": list(MAIN_LABELS), "matrix": matrix.tolist()}
    result["most_confused"] = _most_confused(matrix)
    split = {item.item_id: needs_decider(by_item.get(item.item_id, [])) for item in check1}
    result["splits"] = {"overall": _rate(check1, split),
                        "by_group": {group: _rate([item for item in check1 if pools.group_of(item) == group], split)
                                     for group in GROUPS}}
    result["intended"] = _intended(check1, voted)
    result.update(_sizing(check1, mine, voted, {labeller: _measured(name) for labeller, name in named.items()},
                          result["splits"]["overall"]["rate"]))
    return result


def _sizing(check1: Sequence[Item], mine: dict, voted: dict, costs: dict, split_rate: float) -> dict:
    """The report's sizing, wildchat_rule and costs (compare): the simulations' inputs from check 1, line 1 and the
    budget lines, and the full vote's cost at the picked size."""
    d_of = {voter: _disagreement(check1, mine, voted, voter) for voter in VOTERS[:2]}
    d = (d_of["deepseek"] + d_of["haiku"]) / 2
    synthetic_shares = _shares([voted.get(item.item_id) for item in check1 if pools.group_of(item) == "synthetic"])
    wildchat_shares = _shares([voted.get(item.item_id) for item in check1 if pools.group_of(item) == "wildchat"])
    line_1 = _line_1()
    sizes = _pool_sizes()
    dev = sum(pools.is_dev(item) for item in pools.read(pools.TRAIN_POOLS))
    other = sum(sizes[name] for name in OTHER_POOLS)
    test_dev = sizes[pools.WILDCHAT_TEST] + sizes[pools.SEARCH_TEST] + dev
    per_message = {line: _per_message(costs, voter) for line, voter in ((2, "deepseek"), (5, "haiku"), (6, "sonnet"))}
    left = {line: budget.remaining(line) for line in SIZED_LINES}
    try:
        sizing = {**simulate.size_synthetic_test(
            shares=np.array(synthetic_shares), d=d, cost_per_cell=line_1["cost_per_cell"], cost_per_message=per_message,
            line_left=left, other_messages=other, test_dev_messages=test_dev, split_rate=split_rate), "error": None}
    except simulate.NoAffordableSize as error:
        # The report is what shows why, so it is still written: the error in place of the pick, with the table.
        sizing = {"table": error.table, "pick": None, "why": None, "error": str(error)}
    rule = simulate.share_pass(np.array(wildchat_shares), d, v3_wildchat.N_TEST)
    n = sizing["pick"] if sizing["pick"] is not None else sizing["table"][0]["cells"]
    every, tested = other + 4 * n, test_dev + 4 * n
    return {
        "sizing": {**sizing, "inputs": {
            "d": d, "disagreement": d_of, "shares": synthetic_shares, "tokens_per_cell": line_1["tokens_per_cell"],
            "accepted_cells": line_1["accepted_cells"], "cost_per_cell": line_1["cost_per_cell"],
            "other_messages": other, "dev_messages": dev, "test_dev_messages": test_dev, "split_rate": split_rate}},
        "wildchat_rule": {"messages": v3_wildchat.N_TEST, "shares": wildchat_shares, "d": d, **rule},
        "costs": {"measured": costs, "at_full_size": {
            "cells": n, "messages": every, "test_and_dev_messages": tested, "lines": {
                "2": {"projected": every * per_message[2], "left": left[2]},
                "5": {"projected": every * per_message[5], "left": left[5]},
                "6": {"every_split": every * split_rate * per_message[6],
                      "test_and_dev_splits": tested * split_rate * per_message[6], "left": left[6]}}}}}


def _asked(name: str) -> set[str]:
    """The messages a job asked its labeller about."""
    return {item_id for paste in jobs.read_job(name)["pastes"] for item_id in paste["item_ids"]}


def _kappa(a: Sequence, b: Sequence) -> float | None:
    """Cohen's kappa; None for no messages, or when both sides give every message one and the same label, where kappa
    is 0 / 0 (as evaluate._kappa)."""
    if not a or len(set(a) | set(b)) == 1:
        return None
    return cohen_kappa(list(a), list(b))


def _agreement(pairs: list[tuple]) -> dict:
    n = len(pairs)
    a, b = [x for x, _ in pairs], [y for _, y in pairs]
    return {"n": n, "kappa": _kappa(a, b), "agreement": sum(x == y for x, y in pairs) / n if n else None}


def _scores(pairs: list[tuple]) -> dict:
    """Kappa and agreement of the main label and of the flag, each over the messages both sides gave a value. A side
    is a Vote or a Consensus, or None; a Consensus may have a main label and no flag, or the other way round."""
    def values(field: str) -> list[tuple]:
        return [(getattr(a, field), getattr(b, field)) for a, b in pairs
                if a is not None and b is not None and getattr(a, field) is not None and getattr(b, field) is not None]
    return {"main": _agreement(values("main")), "commercial": _agreement(values("commercial"))}


def _most_confused(matrix: np.ndarray, k: int = 3) -> list[dict]:
    """The k label pairs confused most often, either way round, with no confusion left out; ties in MAIN_LABELS'
    order. opus_items: the messages Opus gave either label, which share is of."""
    pairs = []
    for i in range(len(MAIN_LABELS)):
        for j in range(i + 1, len(MAIN_LABELS)):
            count, of = int(matrix[i, j] + matrix[j, i]), int(matrix[i].sum() + matrix[j].sum())
            if count:
                pairs.append({"labels": [MAIN_LABELS[i], MAIN_LABELS[j]], "count": count, "opus_items": of,
                              "share": count / of})
    return sorted(pairs, key=lambda pair: -pair["count"])[:k]


def _rate(items: Sequence[Item], split: dict[str, bool]) -> dict:
    n = len(items)
    splits = sum(split[item.item_id] for item in items)
    return {"items": n, "splits": splits, "rate": splits / n if n else None}


def _intended(check1: Sequence[Item], voted: dict) -> dict:
    """How often a synthetic check-1 chat's voted main label is the label it was written for."""
    found = [(item, voted[item.item_id].main) for item in check1 if pools.group_of(item) == "synthetic"
             and item.item_id in voted and voted[item.item_id].main is not None]

    def share(keep: Callable[[Item], bool]) -> dict:
        mine = [(item, main) for item, main in found if keep(item)]
        hits = sum(main == item.intended["main"] for item, main in mine)
        return {"items": len(mine), "intended": hits, "share": hits / len(mine) if mine else None}

    return {"overall": share(lambda item: True),
            "by_platform": {name: share(lambda item, name=name: item.platform == name) for name in PLATFORMS},
            "by_kind": {label: share(lambda item, label=label: item.intended["main"] == label) for label in MAIN_LABELS}}


def _disagreement(check1: Sequence[Item], mine: dict, voted: dict, voter: str) -> float:
    """How often the voter's main label differs from the voted one, over the check-1 messages that have both."""
    pairs = [(mine[item.item_id][voter].main, voted[item.item_id].main) for item in check1
             if voter in mine.get(item.item_id, {}) and item.item_id in voted and voted[item.item_id].main is not None]
    if not pairs:
        raise ValueError(f"no check-1 message has both {voter}'s vote and a voted main label, so its disagreement "
                         "cannot be measured")
    return sum(a != b for a, b in pairs) / len(pairs)


def _shares(found: list) -> list[float]:
    """Each main label's share among the voted main labels found, in MAIN_LABELS' order."""
    mains = [c.main for c in found if c is not None and c.main is not None]
    if not mains:
        raise ValueError("no voted main label to take the shares from")
    counts = Counter(mains)
    return [counts[label] / len(mains) for label in MAIN_LABELS]


def _measured(name: str) -> dict:
    """What a job has cost so far, a message: its logged cost over the messages of the pastes it has sent."""
    job = jobs.read_job(name)
    log = api_run.read_log(jobs.jobs_root() / name / "log.jsonl")
    messages = sum(len(paste["item_ids"]) for paste in job["pastes"] if log.get(paste["id"]))
    spent = jobs.ledger(name)["logged"]
    return {"messages": messages, "spent": spent, "per_message": spent / messages if messages else None}


def _per_message(costs: dict, voter: str) -> float:
    found = costs[voter]["per_message"]
    if found is None:
        raise ValueError(f"{voter}'s pilot job has sent nothing, so its cost a message is not known")
    return found


def _line_1() -> dict:
    """Line 1's tokens per accepted training cell, from gen-train's log (every try, the failed ones too) and the
    accepted cells MANIFEST.json records for v3-synthetic-train, and what a cell would cost Haiku at batch prices.

    Raises ValueError for a log with no try, a try without both token counts, or counts that add up to 0 in or out: a
    cell priced from those would cost too little, at worst $0, and every test size would look affordable."""
    name = gen.RUNS["train"]["job"]
    record = store._read_manifest().get("v3_synthetic", {}).get(gen.RUNS["train"]["pool"], {})
    accepted = record.get("accepted_cells")
    if not accepted:
        raise ValueError(f"MANIFEST.json records no accepted cells for {gen.RUNS['train']['pool']}: freeze the training "
                         "chats first (./bin/paste v3-gen --split train --freeze)")
    entries = [entry for tries in api_run.read_log(jobs.jobs_root() / name / "log.jsonl").values() for entry in tries]
    counts = ("prompt_tokens", "completion_tokens")
    uncounted = [f"{entry['id']} try {entry['try']}" for entry in entries
                 if not all(isinstance((entry.get("usage") or {}).get(count), int) for count in counts)]
    if not entries or uncounted:
        what = "no try" if not entries else f"tries without both token counts ({gen._some(uncounted)})"
        raise ValueError(f"{name}'s log holds {what}, so line 1's tokens a cell are not known and a test cell cannot be "
                         "priced")
    totals = {count: sum(entry["usage"][count] for entry in entries) for count in counts}
    if not all(totals.values()):
        raise ValueError(f"{name}'s log counts {totals['prompt_tokens']:,} tokens in and {totals['completion_tokens']:,} "
                         "out, so a test cell would be priced at too little and every test size would look affordable")
    tokens = {"input": totals["prompt_tokens"] / accepted, "output": totals["completion_tokens"] / accepted}
    cost = anthropic_run.cost({"input_tokens": tokens["input"], "output_tokens": tokens["output"]}, HAIKU)
    return {"tokens_per_cell": tokens, "accepted_cells": accepted, "cost_per_cell": cost * CELL_COST_FACTOR}


def _pool_sizes() -> dict[str, int]:
    """The frozen pools' sizes as MANIFEST.json records them, so no test pool is read for its size."""
    recorded = store._read_manifest().get("pools", {})
    missing = [name for name in OTHER_POOLS if name not in recorded]
    if missing:
        raise ValueError(f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not frozen, so the full vote's "
                         "size is not known")
    return {name: recorded[name]["n"] for name in OTHER_POOLS}


# The report

def write(result: dict, folder: Path) -> Path:
    """Write pilot.md and pilot.json (pilot<K>.md and pilot<K>.json for round K from 2) into folder, and return the
    markdown's path. Both texts are made before either file is written, so a result json refuses writes nothing."""
    stem = "pilot" if result["round"] == 1 else f"pilot{result['round']}"
    texts = {f"{stem}.md": _markdown(result),
             f"{stem}.json": json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in texts.items():
        (folder / name).write_text(text, encoding="utf-8")
    return folder / f"{stem}.md"


def _markdown(result: dict) -> str:
    jobs_ = result["jobs"]
    sizing, rule, full = result["sizing"], result["wildchat_rule"], result["costs"]["at_full_size"]
    inputs, picked = sizing["inputs"], sizing["pick"] is not None
    lines = [f"# v3 pilot, round {result['round']}", "",
             f"Jobs: {', '.join(jobs_.values())}. Check 1: {_count(result['messages']['check1'], 'message')} from the "
             f"training pools, train and dev alike; the pilot set is {result['messages']['pilot']:,} of them. "
             "No message text is in this report.", "",
             *_table(["Labeller", "Job", "Asked", "Labelled", "Prompt sha256"],
                     [[labeller, name, f"{result['labelled'][labeller]['asked']:,}",
                       f"{result['labelled'][labeller]['labelled']:,}", result["prompts"][name][:12]]
                      for labeller, name in jobs_.items()]),
             "", "## Agreement between the voters (pilot set)", "",
             *_scores_table("Pair", result["between_voters"]),
             "", "## Agreement with Opus (check 1)", "",
             *_scores_table("Labels", result["against_opus"]),
             "", "## Voted main label against Opus (check 1)", "",
             "Rows: Opus's label. Columns: the voted label.", "",
             *_table(["Opus", *MAIN_LABELS], [[label, *map(str, row)]
                                             for label, row in zip(MAIN_LABELS, result["confusion"]["matrix"])]),
             "", "Most confused pairs, either way round:", "",
             *([f"- {pair['labels'][0]} and {pair['labels'][1]}: {_count(pair['count'], 'message')} "
                f"({_percent(pair['share'])} of the {pair['opus_items']:,} Opus gave either label)"
                for pair in result["most_confused"]] or ["- none"]),
             "", "## Splits (check 1)", "",
             "A split: deepseek and haiku differ on the main label or the flag, or one gave no vote, so Sonnet decides.", "",
             *_table(["Group", "Messages", "Splits", "Rate"],
                     [[group, f"{found['items']:,}", f"{found['splits']:,}", _percent(found["rate"])]
                      for group, found in [("all", result["splits"]["overall"]), *result["splits"]["by_group"].items()]]),
             "", "## Synthetic chats: voted label against the intended one (check 1)", "",
             *_table(["Scope", "Chats", "Got the intended label", "Share"],
                     [[scope, f"{found['items']:,}", f"{found['intended']:,}", _percent(found["share"])]
                      for scope, found in [("all", result["intended"]["overall"]),
                                           *result["intended"]["by_platform"].items(),
                                           *((f"intended {label}", found)
                                             for label, found in result["intended"]["by_kind"].items())]]),
             "", "## Cost", "",
             *_table(["Labeller", "Messages sent", "Spent", "Per message"],
                     [[labeller, f"{found['messages']:,}", _dollars(found["spent"]), _dollars(found["per_message"], 6)]
                      for labeller, found in result["costs"]["measured"].items()]),
             "", f"At full size, with the {full['cells']:,}-cell synthetic test"
                 f"{'' if picked else ', the smallest, though no size is affordable'}: {full['messages']:,} messages for "
                 f"each voter, {full['test_and_dev_messages']:,} of them test or dev.", "",
             *_table(["Line", "Projected", "Left"],
                     [["2 (deepseek, every message)", _dollars(full["lines"]["2"]["projected"]),
                       _dollars(full["lines"]["2"]["left"])],
                      ["5 (haiku, every message)", _dollars(full["lines"]["5"]["projected"]),
                       _dollars(full["lines"]["5"]["left"])],
                      ["6 (sonnet, every split)", _dollars(full["lines"]["6"]["every_split"]),
                       _dollars(full["lines"]["6"]["left"])],
                      ["6 (sonnet, test and dev splits only)", _dollars(full["lines"]["6"]["test_and_dev_splits"]),
                       _dollars(full["lines"]["6"]["left"])]]),
             "", "## Synthetic test size", "",
             f"Simulated with v1's unbiased model at d = {inputs['d']:.3f} (deepseek "
             f"{inputs['disagreement']['deepseek']:.3f}, haiku {inputs['disagreement']['haiku']:.3f} against the voted "
             f"main label), the synthetic check-1 chats' voted shares ({_shares_text(inputs['shares'])}), and "
             f"{_dollars(inputs['cost_per_cell'], 6)} a cell ({inputs['tokens_per_cell']['input']:,.0f} tokens in and "
             f"{inputs['tokens_per_cell']['output']:,.0f} out per accepted training cell at Haiku's batch prices, times "
             f"{CELL_COST_FACTOR}). A size is affordable when each line has {simulate.MARGIN - 1:.0%} more left than it "
             "needs.", "",
             *_table(["Cells", "Pass share", "Mean gap width", *(f"Line {line}" for line in SIZED_LINES), "Affordable"],
                     [[f"{row['cells']:,}", _percent(row["pass_share"]), _width(row["mean_width"]),
                       *(_dollars(row["needs"][str(line)]) for line in SIZED_LINES),
                       "yes" if row["affordable"] else "no"] for row in sizing["table"]]),
             "", f"Proposed: {sizing['pick']:,} cells. Why: {sizing['why']}." if picked else
                 f"No synthetic test size is affordable, so none is proposed: {sizing['error']}.", "",
             "## WildChat test pool, the bar's share-error rule", "",
             f"An unbiased model at d = {rule['d']:.3f}, on {rule['messages']:,} messages of two a user with the WildChat "
             f"check-1 messages' voted shares ({_shares_text(rule['shares'])}), passes in {_percent(rule['pass_share'])} "
             f"of runs; mean interval width {_width(rule['mean_width'])}."]
    return "\n".join(lines) + "\n"


def _scores_table(first: str, scores: dict) -> list[str]:
    return _table([first, "Messages", "Main kappa", "Main agreement", "Messages, flag", "Flag kappa", "Flag agreement"],
                  [[name, f"{found['main']['n']:,}", _kappa_text(found["main"]["kappa"]),
                    _percent(found["main"]["agreement"]), f"{found['commercial']['n']:,}",
                    _kappa_text(found["commercial"]["kappa"]), _percent(found["commercial"]["agreement"])]
                   for name, found in scores.items()])


def _dollars(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"${x:.{digits}f}"


def _shares_text(shares: list[float]) -> str:
    return ", ".join(f"{label} {share:.0%}" for label, share in zip(MAIN_LABELS, shares))
