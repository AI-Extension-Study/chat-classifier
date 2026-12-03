"""v3's labels, the reader for the voters' replies, and the vote consensus.

The five main labels and their order are the v3 design's (docs/superpowers/specs/2026-12-02-classifier-v3-design.md,
The labels); taxonomy/v3-label-prompt.txt gives them to the voters. DeepSeek and Haiku vote on every message and
Sonnet decides where they differ. Opus labels the check sets, to score the voters and the model; its labels are
never a vote.
"""

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

from chatcls.label_batches import _NUMBER, LabelReply, _row_number, read_rows

# The design's rule order: a message gets the label of the first rule that matches.
MAIN_LABELS = ("social_other", "make_change", "navigational", "fact_lookup", "explanation_advice")
COMMERCIAL = ("no", "yes")    # the order of the model's two Commercial outputs
LABEL_TEMPLATE = "v3-label-prompt.txt"
VOTERS = ("deepseek", "haiku", "sonnet")    # the two voters on every message, then the decider
JUDGE = "opus"

_ROW_FORM = "n,main,commercial"
_FIELDS = len(_ROW_FORM.split(","))
_PAIR = VOTERS[:2]
_DECIDER = VOTERS[2]
# read_rows' error for a valid row whose number came before, which parse_reply replaces with its own.
_KEPT_FIRST = re.compile(r"line [0-9]+: duplicate [0-9]+, the first row for it is kept: .*", re.S)


@dataclass(frozen=True)
class Row:
    n: int
    main: str           # one of MAIN_LABELS
    commercial: bool


@dataclass(frozen=True)
class Vote:
    item_id: str
    voter: str          # one of VOTERS for a vote; Opus's labels may come as a Vote by JUDGE, which never counts
    main: str
    commercial: bool


@dataclass(frozen=True)
class Consensus:
    main: str | None                  # None when deepseek and haiku split or one is missing, and sonnet has not voted
    commercial: bool | None           # the same rule, applied to the flag on its own
    main_shares: tuple[float, ...]    # each label's share of the item's votes, in MAIN_LABELS order
    commercial_share: float           # the share of the item's votes that say yes
    voters: tuple[str, ...]           # who voted, in VOTERS order


def parse_reply(text: str, expected_batch_id: str, n_items: int) -> LabelReply:
    """Read a voter's reply: BATCH,<id>, one n,main,commercial row per item, then END,<count>.

    This is v1's reader, label_batches.read_rows, with v3's rows: three fields, n ASCII digits, main one of
    MAIN_LABELS and commercial yes or no, each after trimming and lowercasing. Anything else is an error for
    its line, never coerced. The reply's rows hold Row.

    Two rules are added. A reply in which no line has three fields is in another format, and fatal. read_rows
    counts every line that starts with a number and a comma in its numbering checks, so without the rule a
    reply in v1's n,work,intent,topic form would come back as an error per line and no rows. The rule never
    drops a valid row, since a valid row has three fields.

    And an item number that starts two or more lines keeps none of their rows, valid or not (controller's ruling,
    2026-12-02). read_rows keeps the first valid row of a number, so in "1,2,3,5,5" item 4's row would sit on item 5.
    Those items get no row from the reply, as if it had left them out, so a paste's check counts them as missing and
    sends it again; read_rows' "the first row for it is kept" errors give way to one error per such number.
    """
    widths: list[int] = []     # the comma field count of each line read_rows hands to the row parser
    numbers: list[int] = []    # the item number each of those lines starts with, when it starts with one

    def parse_row(line: str) -> tuple[Row | None, str | None]:
        widths.append(len(line.split(",")))
        number = _row_number(line)    # read_rows' own test of a row-shaped line
        if number is not None:
            numbers.append(number)
        return _parse_row(line)

    reply = read_rows(text, expected_batch_id, n_items, parse_row, _ROW_FORM)
    if reply.fatal is None and widths and _FIELDS not in widths:
        return LabelReply(reply.batch_id, {}, [], f"no line has the three fields of {_ROW_FORM}, so the chatbot did "
                          f"not answer in the asked format; the first error is {reply.errors[0]}", reply.ended)
    lines_of = Counter(numbers)
    twice = sorted(n for n in reply.rows if lines_of[n] > 1)
    if reply.fatal is not None or not twice:
        return reply
    rows = {n: row for n, row in reply.rows.items() if n not in twice}
    errors = [error for error in reply.errors if not error.startswith("missing: ") and not _KEPT_FIRST.fullmatch(error)]
    errors += [f"item {n} is numbered on {lines_of[n]} lines, so none of its rows is kept: a number given twice may "
               "carry another item's label" for n in twice]
    errors.append("missing: " + ", ".join(str(n) for n in range(1, n_items + 1) if n not in rows))
    return LabelReply(reply.batch_id, rows, errors, None, reply.ended)


def _parse_row(line: str) -> tuple[Row | None, str | None]:
    fields = [field.strip() for field in line.split(",")]
    if len(fields) != _FIELDS:
        return None, f"expected {_ROW_FORM}"
    n, main, commercial = fields
    problems = []
    if not _NUMBER.fullmatch(n):    # read_rows' rule for a line's item number, so the two always agree
        problems.append(f"item number {n!r} is not a number")
    if main.lower() not in MAIN_LABELS:
        problems.append(f"unknown main label {main!r}")
    if commercial.lower() not in COMMERCIAL:
        problems.append(f"commercial {commercial!r} is not yes or no")
    if problems:
        return None, "; ".join(problems)
    return Row(int(n), main.lower(), commercial.lower() == "yes"), None


def needs_decider(votes: Sequence[Vote]) -> bool:
    """Whether the item needs sonnet's vote: deepseek's or haiku's is missing, or they differ on the main label
    or the flag. Sonnet's own vote does not change the answer. Raises ValueError as consensus does, except that
    an item with no votes needs the decider."""
    by_voter = _by_voter(votes)
    first, second = (by_voter.get(voter) for voter in _PAIR)
    return first is None or second is None or (first.main, first.commercial) != (second.main, second.commercial)


def consensus(votes: Sequence[Vote]) -> Consensus:
    """One item's voted main label and flag, and its vote shares.

    The main label and the flag are decided apart: where deepseek and haiku both voted and agree, their value;
    otherwise sonnet's, if it voted; otherwise None. The shares count every vote of the item, one to three.
    Raises ValueError for no votes, votes of two items, a voter outside VOTERS (an opus label is never a vote),
    two votes by one voter, or a value outside MAIN_LABELS and True or False.
    """
    if not votes:
        raise ValueError("no votes to count")
    by_voter = _by_voter(votes)
    n = len(votes)
    return Consensus(_decided(by_voter, "main"), _decided(by_voter, "commercial"),
                     tuple(sum(vote.main == label for vote in votes) / n for label in MAIN_LABELS),
                     sum(vote.commercial for vote in votes) / n,
                     tuple(voter for voter in VOTERS if voter in by_voter))


def _decided(by_voter: dict[str, Vote], field: str) -> Any:
    first, second = (by_voter.get(voter) for voter in _PAIR)
    if first is not None and second is not None and getattr(first, field) == getattr(second, field):
        return getattr(first, field)
    decider = by_voter.get(_DECIDER)
    return None if decider is None else getattr(decider, field)


def _by_voter(votes: Sequence[Vote]) -> dict[str, Vote]:
    """The votes by voter, once they are checked to be one item's, by voters in VOTERS, one each, with values
    from the label lists. An unknown label would otherwise drop out of the shares unseen."""
    items = sorted({vote.item_id for vote in votes})
    if len(items) > 1:
        raise ValueError(f"votes of {len(items)} items ({', '.join(items)}); a consensus is one item's")
    by_voter: dict[str, Vote] = {}
    for vote in votes:
        if vote.voter not in VOTERS:
            raise ValueError(f"item {vote.item_id}: {vote.voter!r} is not a voter (the voters are "
                             f"{', '.join(VOTERS)}; {JUDGE}'s labels are a check, never a vote)")
        if vote.voter in by_voter:
            raise ValueError(f"item {vote.item_id}: two votes by {vote.voter}")
        if vote.main not in MAIN_LABELS:
            raise ValueError(f"item {vote.item_id}: {vote.voter}'s main label {vote.main!r} is not one of "
                             f"{', '.join(MAIN_LABELS)}")
        if not isinstance(vote.commercial, bool):
            raise ValueError(f"item {vote.item_id}: {vote.voter}'s commercial flag {vote.commercial!r} is not "
                             "True or False")
        by_voter[vote.voter] = vote
    return by_voter
