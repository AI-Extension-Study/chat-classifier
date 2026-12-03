import re

import pytest

from chatcls import taxonomy as t
from chatcls.items import read_items
from chatcls.label_batches import build_label_batch, read_rows
from chatcls.v3.labels import (JUDGE, LABEL_TEMPLATE, MAIN_LABELS, VOTERS, Consensus, Row, Vote, _parse_row, consensus,
                               needs_decider, parse_reply)

FIX = t.REPO_ROOT / "train" / "tests" / "fixtures"
TAXONOMY = t.REPO_ROOT / "taxonomy"
DESIGN = t.REPO_ROOT / "docs" / "superpowers" / "specs" / "2026-12-02-classifier-v3-design.md"
PROMPT = t.load_prompt(LABEL_TEMPLATE)
BATCH = "v3-smoke-test-1"
SMOKE_ITEMS = read_items(FIX / "v3_smoke_items.jsonl")
SMOKE_REPLY = (TAXONOMY / "v3-label-smoke-test.reply.txt").read_text(encoding="utf-8")
# One business, three labels: the design's example (its Why section), which the prompt's first hard case gives.
CHASE = ("chase login", "chase customer service number", "how do I dispute a charge with chase")
# The hard cases pilot round 1 added (design doc, Labelling), after the cheap voters labelled thank-yous after a
# request as advice, list-type queries as fact_lookup and general searches for places as navigational.
PILOT_1_HARD_CASES = [
    '- A thank-you, a reaction or a goodbye that asks for nothing is social_other, even at the end of a conversation '
    'about something else: "thanks, that worked", "ok cool", "haha nice". The follow-up rule above applies only to '
    'follow-ups that ask for something; a yes to an offer in the chatbot\'s last turn ("sure", "yes please") asks for '
    'what was offered.',
    '- A request for information whose answer has to list several things (symptoms, breeds, steps, options, places) '
    'takes more than a line, so it is explanation_advice: "signs of dehydration in kids", "which fruits are high in '
    'potassium". fact_lookup is one name, number, date, price, yes/no or one-line definition. Rule 2 still comes first: '
    'a list of things to write, such as "10 names for my bakery", is make_change.',
    '- Looking for places or businesses in general is explanation_advice, since the answer is a list: "ramen near '
    'downtown seattle", "auto repair shops near me". navigational is one specific site, page, app or account: '
    '"audacity download", "costco login".',
]


def _quoted(text: str) -> list[str]:
    return re.findall(r'"([^"]+)"', text)


def test_the_prompt_holds_the_designs_rules_examples_and_order():
    assert t.load_prompt(LABEL_TEMPLATE).startswith(t.PROMPT_OPENINGS)
    labels = DESIGN.read_text(encoding="utf-8").split("\n## The labels\n")[1].split("\n## ")[0]
    rules = [line for line in PROMPT.splitlines() if re.match(r"[1-5]\. ", line)]
    design_rules = [line for line in labels.splitlines() if re.match(r"[1-5]\. ", line)]
    # The five rules in the design's order, each naming its label and giving that rule's examples.
    assert [rule[:3] for rule in rules] == ["1. ", "2. ", "3. ", "4. ", "5. "]
    assert tuple(rule[3:].split(":")[0] for rule in rules) == MAIN_LABELS
    assert [_quoted(rule) for rule in rules] == [_quoted(rule) for rule in design_rules]
    # Commercial's yes examples on its yes line, its no examples on its no line.
    yes, no = next(line for line in labels.splitlines() if line.startswith("**Commercial:**")).split("; no otherwise")
    lines = PROMPT.splitlines()
    assert _quoted(next(line for line in lines if line.startswith("Commercial is yes"))) == _quoted(yes)
    assert _quoted(next(line for line in lines if line.startswith("Commercial is no"))) == _quoted(no)
    # Every example in the section (23 in the rules, 6 for Commercial, 2 follow-ups), and the chase triple.
    examples = _quoted(labels)
    assert len(examples) == 31
    assert [example for example in examples + list(CHASE) if example not in PROMPT] == []


def test_the_hard_cases_are_the_designs_three_then_pilot_round_1s():
    hard = PROMPT.split("\nHard cases:\n")[1].split("\n\n")[0].split("\n")
    assert len(hard) == 6 and all(case.startswith("- ") for case in hard)
    assert hard[0].startswith("- One business, three labels:") and hard[2].startswith("- A follow-up takes its meaning")
    assert hard[3:] == PILOT_1_HARD_CASES


def test_the_design_doc_names_the_prompts_pin():
    # A re-pin needs a line in the design doc; its Labelling section names the prompt's current pin.
    assert (f"The prompt is `taxonomy/{LABEL_TEMPLATE}`, pinned in `train/chatcls/taxonomy.py` at sha256 "
            f"`{t.PINNED[LABEL_TEMPLATE]}`") in DESIGN.read_text(encoding="utf-8")


def test_the_smoke_paste_matches_its_file():
    text, ids = build_label_batch(BATCH, SMOKE_ITEMS, PROMPT)
    assert text.encode("utf-8") == (TAXONOMY / "v3-label-smoke-test.txt").read_bytes()
    assert ids == [f"v3smoke-{k}" for k in range(1, 6)]


def test_the_smoke_reply_parses():
    r = parse_reply(SMOKE_REPLY, BATCH, 5)
    assert r.fatal is None and r.errors == [] and r.ended and r.batch_id == BATCH and len(r.rows) == 5
    assert [r.rows[n] for n in range(1, 6)] == [
        Row(1, "navigational", True), Row(2, "fact_lookup", False), Row(3, "make_change", False),
        Row(4, "explanation_advice", True), Row(5, "social_other", False)]


def test_values_are_trimmed_and_lowercased_and_nothing_else_is_accepted():
    row = "2,fact_lookup,no"
    r = parse_reply(SMOKE_REPLY.replace(row, "2 , Fact_Lookup ,YES"), BATCH, 5)
    assert r.fatal is None and r.errors == [] and r.rows[2] == Row(2, "fact_lookup", True)
    for bad, problem in [
        ("2,fact,no", "unknown main label 'fact'"),
        ("2,4,no", "unknown main label '4'"),                       # rule 4's number, not its label
        ("2,fact_lookup,maybe", "commercial 'maybe' is not yes or no"),
        ("2,fact_lookup,1", "commercial '1' is not yes or no"),     # a 1/0 flag, as v1's work column was
        ("2,fact_lookup,no,1", "expected n,main,commercial"),       # a fourth field
        ("2,fact_lookup", "expected n,main,commercial"),
    ]:
        r = parse_reply(SMOKE_REPLY.replace(row, bad), BATCH, 5)
        assert r.fatal is None and sorted(r.rows) == [1, 3, 4, 5], bad
        assert r.errors == [f"line 3: {problem}: {bad}", "missing: 2"]


def test_a_shifted_numbering_is_fatal():
    labels = ["navigational,yes", "fact_lookup,no", "make_change,no", "explanation_advice,yes", "social_other,no"]
    from_0 = [f"{n},{label}" for n, label in enumerate(labels)]                    # rows 0 to 4
    twice = [f"{n},{label}" for n, label in enumerate(labels[:3] + labels[2:], 1)]  # item 3 twice, rows 1 to 6
    r = parse_reply("\n".join([f"BATCH,{BATCH}", *from_0, "END,5"]), BATCH, 5)
    assert r.rows == {} and r.errors == [] and r.fatal.startswith("line 2 is numbered 0, but the items start at 1")
    r = parse_reply("\n".join([f"BATCH,{BATCH}", *twice, "END,6"]), BATCH, 5)
    assert r.rows == {} and r.errors == [] and r.fatal.startswith("rows run past 5 (line 7 is numbered 6)")


def test_an_item_number_given_twice_keeps_none_of_its_rows():
    # "1,2,3,5,5": item 4's row numbered 5, then item 5's. v1's reader keeps the first row for a number, so item 4's
    # label would land on item 5. v3 keeps no row of a number given twice (controller's ruling, 2026-12-02): items 4
    # and 5 get no vote from this reply, and the paste counts them as missing.
    rows = ["1,navigational,yes", "2,fact_lookup,no", "3,make_change,no", "5,explanation_advice,yes", "5,social_other,no"]
    text = "\n".join([f"BATCH,{BATCH}", *rows, "END,5"])
    v1 = read_rows(text, BATCH, 5, _parse_row, "n,main,commercial")      # v1's reader is unchanged
    assert v1.rows[5] == Row(5, "explanation_advice", True)
    assert v1.errors == ["line 6: duplicate 5, the first row for it is kept: 5,social_other,no", "missing: 4"]
    r = parse_reply(text, BATCH, 5)
    assert r.fatal is None and r.ended and r.batch_id == BATCH
    assert r.rows == {1: Row(1, "navigational", True), 2: Row(2, "fact_lookup", False), 3: Row(3, "make_change", False)}
    assert r.errors == ["item 5 is numbered on 2 lines, so none of its rows is kept: a number given twice may carry "
                        "another item's label", "missing: 4, 5"]
    # The number counts on every line that starts with it, a row that is not valid included, wherever it comes.
    for lines in (["5,explanation_advice,yes", "5,social"], ["5,social", "5,explanation_advice,yes"],
                  ["5,explanation_advice,yes", "4,make_change,no", "5,explanation_advice,yes"]):
        r = parse_reply("\n".join([f"BATCH,{BATCH}", *rows[:3], *lines, "END,5"]), BATCH, 5)
        assert r.fatal is None and sorted(r.rows) == [1, 2, 3, 4][:3 + ("4,make_change,no" in lines)], lines
        assert "item 5 is numbered on 2 lines" in r.errors[-2] and r.errors[-1].endswith("5")
    # Three times is still none; two numbers given twice drop both; a reply with no number twice is v1's.
    r = parse_reply("\n".join([f"BATCH,{BATCH}", "1,make_change,no", "1,make_change,no", "1,make_change,no",
                               "2,fact_lookup,no", "2,fact_lookup,yes", rows[2], rows[4], "END,5"]), BATCH, 5)
    assert sorted(r.rows) == [3, 5] and r.errors == [
        "item 1 is numbered on 3 lines, so none of its rows is kept: a number given twice may carry another item's label",
        "item 2 is numbered on 2 lines, so none of its rows is kept: a number given twice may carry another item's label",
        "missing: 1, 2, 4"]
    assert parse_reply(SMOKE_REPLY, BATCH, 5).errors == []


def test_a_v1_reply_is_not_a_v3_reply():
    v1_reply = (TAXONOMY / "label-batch-smoke-test.reply.txt").read_text(encoding="utf-8")
    r = parse_reply(v1_reply, "smoke-test-1", 5)
    assert r.rows == {} and r.errors == [] and r.fatal == (
        "no line has the three fields of n,main,commercial, so the chatbot did not answer in the asked format; "
        "the first error is line 2: expected n,main,commercial: 1,0,doing,creative_ideation")
    # Rows with no number-and-comma start at all get v1's reader's message, naming v3's form.
    r = parse_reply(SMOKE_REPLY.replace(",", "\t").replace("BATCH\t", "BATCH,").replace("END\t", "END,"), BATCH, 5)
    assert r.rows == {} and r.fatal == (
        "no line is a row of the form n,main,commercial, so the chatbot did not answer in the asked format; the "
        "first line after the BATCH line is line 2: 1\tnavigational\tyes")
    # A reply in the asked form whose every value is wrong keeps an error per line, as v1's reader does.
    rows = [f"{n},fact_lookup,maybe" for n in range(1, 6)]
    r = parse_reply("\n".join([f"BATCH,{BATCH}", *rows, "END,5"]), BATCH, 5)
    assert r.fatal is None and r.rows == {} and len(r.errors) == 6 and r.errors[-1] == "missing: 1, 2, 3, 4, 5"


def _votes(*votes: tuple[str, str, bool], item: str = "w1") -> list[Vote]:
    return [Vote(item, voter, main, commercial) for voter, main, commercial in votes]


def test_consensus_takes_the_agreed_value_or_sonnets():
    agreed = _votes(("deepseek", "fact_lookup", True), ("haiku", "fact_lookup", True))
    assert consensus(agreed) == Consensus("fact_lookup", True, (0.0, 0.0, 0.0, 1.0, 0.0), 1.0, ("deepseek", "haiku"))
    assert not needs_decider(agreed)
    # Split on the main label: sonnet's stands, though neither voter gave it.
    split = _votes(("deepseek", "fact_lookup", False), ("haiku", "explanation_advice", False),
                   ("sonnet", "navigational", False))
    c = consensus(split)
    assert (c.main, c.commercial, c.commercial_share, c.voters) == ("navigational", False, 0.0, VOTERS)
    assert c.main_shares == pytest.approx((0, 0, 1 / 3, 1 / 3, 1 / 3))
    assert needs_decider(split) and consensus(split[::-1]) == c
    # Split on the flag only: the agreed main label, sonnet's flag.
    flag_split = _votes(("deepseek", "fact_lookup", True), ("haiku", "fact_lookup", False),
                        ("sonnet", "explanation_advice", False))
    c = consensus(flag_split)
    assert (c.main, c.commercial, c.voters) == ("fact_lookup", False, VOTERS)
    assert c.main_shares == pytest.approx((0, 0, 0, 2 / 3, 1 / 3)) and c.commercial_share == pytest.approx(1 / 3)
    assert needs_decider(flag_split)


def test_a_split_without_sonnet_has_no_voted_value_and_a_missing_vote_needs_the_decider():
    split = _votes(("deepseek", "fact_lookup", True), ("haiku", "explanation_advice", False))
    assert consensus(split) == Consensus(None, None, (0.0, 0.0, 0.0, 0.5, 0.5), 0.5, ("deepseek", "haiku"))
    assert needs_decider(split)
    # Agreed on the main label, split on the flag: only the flag has no value.
    flag_split = _votes(("deepseek", "make_change", True), ("haiku", "make_change", False))
    assert (consensus(flag_split).main, consensus(flag_split).commercial) == ("make_change", None)
    assert needs_decider(flag_split)
    # A missing deepseek or haiku vote needs the decider, and one voter alone gives no value.
    for alone in (_votes(("haiku", "navigational", True)), _votes(("deepseek", "navigational", True))):
        assert needs_decider(alone)
        assert consensus(alone) == Consensus(None, None, (0.0, 0.0, 1.0, 0.0, 0.0), 1.0, (alone[0].voter,))
    assert needs_decider([])    # an item no voter answered
    # Sonnet's vote in place of the missing one decides both.
    decided = _votes(("deepseek", "navigational", True), ("sonnet", "fact_lookup", True))
    assert needs_decider(decided)
    assert consensus(decided) == Consensus("fact_lookup", True, (0.0, 0.0, 0.5, 0.5, 0.0), 1.0, ("deepseek", "sonnet"))


def test_consensus_refuses_mixed_items_unknown_voters_and_repeats():
    vote = Vote("w1", "deepseek", "fact_lookup", True)
    with pytest.raises(ValueError, match="no votes"):
        consensus([])
    for votes, words in [
        ([vote, Vote("w2", "haiku", "fact_lookup", True)], "votes of 2 items"),
        ([vote, Vote("w1", JUDGE, "fact_lookup", True)], "'opus' is not a voter"),    # opus checks, never votes
        ([vote, Vote("w1", "gpt", "fact_lookup", True)], "'gpt' is not a voter"),
        ([vote, vote], "two votes by deepseek"),
        ([vote, Vote("w1", "deepseek", "make_change", False)], "two votes by deepseek"),
    ]:
        for count in (consensus, needs_decider):
            with pytest.raises(ValueError, match=words):
                count(votes)


def test_consensus_refuses_a_value_outside_the_label_lists():
    # Shares are counted over MAIN_LABELS, so an unknown label would drop out of them unseen.
    vote = Vote("w1", "deepseek", "fact_lookup", True)
    for other, words in [(Vote("w1", "haiku", "fact lookup", True), "main label 'fact lookup'"),
                         (Vote("w1", "haiku", "fact_lookup", "yes"), "commercial flag 'yes'")]:
        for count in (consensus, needs_decider):
            with pytest.raises(ValueError, match=words):
                count([vote, other])
