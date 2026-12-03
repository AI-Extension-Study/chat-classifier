# test_v3_cells.py: v3's synthetic cells, balanced over the five main labels and the Commercial flag; the two generator
# prompts; and the generator jobs (v3/gen.py): pastes, the check, collect, freeze, and the v3-cells and v3-gen commands.
# conftest.py points CHATCLS_DATA at a temporary folder. DeepSeek is a fake post; no test reaches the network or the
# Keychain.
import hashlib
import json
import platform as python_platform
import re
from collections import Counter
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from anthropic.types import MessageTokensCount
from anthropic.types.messages import MessageBatch, MessageBatchIndividualResponse

from chatcls import api_run, cli, store, taxonomy as t
from chatcls.gen_replies import GenChat, parse_gen_reply
from chatcls.items import Turn, render_item
from chatcls.label_batches import build_label_batch
from chatcls.v3 import anthropic_run, budget, gen, jobs, pools
from chatcls.v3.cells import (CELLS_PER_PASTE, STRATA_FILE, build_gen_paste, cell_from_dict, cell_to_dict, make_cells,
                              render_cell, slots)
from chatcls.v3.labels import LABEL_TEMPLATE, MAIN_LABELS
from helpers import FIX, V3_SMOKE_CELLS, load_lengths

CONFIG = t.REPO_ROOT / "train" / "config"
VALUES = json.loads((CONFIG / "cell_values.json").read_text(encoding="utf-8"))
LENGTHS = load_lengths()
STRATA = json.loads(STRATA_FILE.read_text(encoding="utf-8"))["strata"]
OFF_PEAK = datetime(2026, 12, 1, 15, 35, tzinfo=timezone.utc)    # test_v3_budget.py's: a Tuesday, 15:35 UTC
PEAK = datetime(2026, 12, 1, 7, 30, tzinfo=timezone.utc)
AT = "2026-12-01T15:35:00+00:00"

# Each 20 cells, by (main label, commercial): the brief's 20 slots, 4, 3, 1 and six 2s.
ROUND = {("social_other", False): 4, ("make_change", False): 3, ("make_change", True): 1,
         ("navigational", True): 2, ("navigational", False): 2, ("fact_lookup", True): 2, ("fact_lookup", False): 2,
         ("explanation_advice", True): 2, ("explanation_advice", False): 2}

# The brief's rendered cell: V3_SMOKE_CELLS[0], written by hand.
RENDERED = """CELL v3tr00001
person: 45-54, office manager at a small construction company, high school diploma, lives in the South, comfort with technology: medium
need: kind navigational; commercial yes; life area: travel
style: polite, full sentences, a few typos
messages: chatgpt 1 (about 6 words); gemini 2 (about 10 words each); claude 1 (about 8 words); ai_mode 1 (about 4 words)"""

# The two templates' need blocks, as the brief words them, and the KINDS section that replaces CATEGORIES in both.
NEED_TRAIN = """The need describes the person's LAST message in the conversation, which is the one that matters most:
- kind: what would satisfy the last message, one of the five kinds listed at the end;
- commercial: yes if the person is looking to buy, book, compare or visit a product, service, store or business, no otherwise;
- life area: what part of their life it touches, to keep the conversations varied.
Earlier messages can be about the same thing or lead up to it. The last message must clearly fit its kind and its commercial value. Never name the kind in the conversation, and do not reuse the examples listed with the kinds: write new messages.
"""
NEED_TEST = """The need is about the person's FINAL message, the one the conversation is really about:
- kind: what answer would fully satisfy that final message, one of the five kinds at the end of this prompt;
- commercial: yes when the person wants to buy, book, compare or go to a product, service, store or business, no for anything else;
- life area: which part of their life it comes from, so the conversations differ from one another.
The messages before the final one can stay on the same subject or build up to it. The final message has to be a clear case of its kind and its commercial value. Do not mention the kind's name anywhere, and do not copy the examples given with the kinds; make up your own.
"""
NAVIGATIONAL = ('- navigational: wants to reach a specific site, page, app or account; the answer is a link ("youtube", '
                '"chase login", "ups tracking").')
# What each kind's last message must be, spelled out after the need block in each template's own wording (fix round 2,
# 2026-12-03: the first training paste ended several cells on a message of another kind). Fix round 3 corrected it to
# the voters' rules: ideas and recommendations are explanation_advice and names stay make_change, pasted material makes
# any last message make_change, and a one-message version leaves out a style note that cannot fit it.
LAST_TRAIN = """Decide the last message first, then write the conversation that leads to it. What the last message must be, by kind:
- social_other: it asks for nothing. A thank-you, a greeting, a reaction, a joke, small talk, or a complaint about the last answer. Earlier messages can ask for things, so a social_other conversation is often a request, an answer, then the reaction.
- make_change: it asks the chatbot to make or change something: write, rewrite, edit, translate, summarize, come up with names, draft a message, write or fix code, make an image; or it pastes in material to work on. Asking how to do something yourself, or asking for ideas, suggestions or recommendations, is explanation_advice, not make_change.
- navigational: it asks to get to a specific website, web page, app or online account, such as a login page, a school or government portal, a company's site or an order-tracking page, so the answer is a link. Directions to a physical place are not navigational.
- fact_lookup: one short answer fully satisfies it.
- explanation_advice: it asks for information or advice that takes more than a line to answer.
A last message that pastes in material to work through is make_change, whatever it asks. The style notes say how the person types. When a style note cannot fit the last message's kind, for example pasted text in a last message that is not make_change, use it in an earlier message, or leave it out of a version with only one message, and keep the last message a clear case of its kind.
"""
LAST_TEST = """Work out the final message before anything else, then write the conversation that gets there. What the final message has to be for each kind:
- social_other: no request at all. Thanks, hello, a reaction, a joke, chit-chat, or grumbling about the previous answer. The messages before it may ask for things, so these conversations often go request, answer, reaction.
- make_change: the person wants the chatbot to create or alter something: write, rewrite, edit, translate, summarize, think up names, draft a message, write or debug code, generate an image; or they paste something in to be worked on. Asking how to do a thing themselves, or asking for ideas, suggestions or recommendations, is explanation_advice, not make_change.
- navigational: the person wants to get to one particular website, page, app or online account, like a sign-in page, a school or government portal, a company's homepage or a package-tracking page, so a link answers it. Getting directions to a physical location is not navigational.
- fact_lookup: a single short answer would be enough.
- explanation_advice: the person wants information or advice that needs more than a line.
A final message with something pasted in to be worked on is make_change, whatever it asks. The style notes describe how the person writes. If a note cannot work in a final message of that kind, such as pasted text in a final message that is not make_change, drop it into an earlier message instead, or leave it out of a version with only one message, and keep the final message a clear case of its kind.
"""

# A reply written by hand to the smoke paste: the two cells' eight conversations, at the lengths the cells ask for.
SMOKE_REPLY = """```
BATCH,v3-gen-smoke-test-1
<<<CHAT v3tr00001 chatgpt>>>
[user]: Can you link me to Southwests booking page?
<<<END v3tr00001 chatgpt>>>
<<<CHAT v3tr00001 gemini>>>
[user]: Hello, I am planning a trip to Nashville in March for work.
[assistant]: That sounds like a nice trip. Would you like help with flights, hotels or things to do while you are there?
[user]: Please just take me to the Marriott website so I can book my room.
<<<END v3tr00001 gemini>>>
<<<CHAT v3tr00001 claude>>>
[user]: I need the Amtrak website to buy train tickets please.
<<<END v3tr00001 claude>>>
<<<CHAT v3tr00001 ai_mode>>>
[user]: greyhound bus tickets website
<<<END v3tr00001 ai_mode>>>
<<<CHAT v3tr00002 chatgpt>>>
[user]: ok so i work night shifts at clinicals and cant sleep after
[assistant]: That is hard. Sleeping in the day after a night shift is common. Do you want tips for falling asleep, or for staying asleep longer?
[user]: both tbh. i fall asleep around 9am then wake up at like 1pm
[assistant]: A few things help: keep the room dark and cool, skip caffeine late in the shift, and keep the same sleep time on days off. (truncated)
[user]: how do i actually reset my sleep schedule before exams next wk without wrecking it
<<<END v3tr00002 chatgpt>>>
<<<CHAT v3tr00002 gemini>>>
[user]: why do i wake up tired even after 8 hrs of sleep
[assistant]: Waking up tired after a full night can come from poor sleep quality or an irregular schedule. Do you wake up at the same time every day?
[user]: no its diff every day bc of clinicals. how do i fix that
<<<END v3tr00002 gemini>>>
<<<CHAT v3tr00002 claude>>>
[user]: nursing student here, my sleep is a mess from rotating shifts. whats a realistic plan to get more deep sleep during the week when my hours keep changing
<<<END v3tr00002 claude>>>
<<<CHAT v3tr00002 ai_mode>>>
[user]: how to sleep after night shift
[assistant]: To sleep after a night shift, block out light, keep the room cool, and go to bed at the same time each morning. (truncated)
[user]: what about naps before a shift
<<<END v3tr00002 ai_mode>>>
END,8
```
"""


@pytest.fixture(autouse=True)
def _no_keychain_or_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the Keychain, the network or a real API client")

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(anthropic_run.subprocess, "run", refuse)
    monkeypatch.setattr(api_run.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(anthropic_run, "make_client", refuse)


@pytest.fixture
def fixture_lengths(monkeypatch):
    """gen reads the made-up platform_lengths.json of the tests, so no test depends on the real file's numbers."""
    monkeypatch.setattr(gen, "PLATFORM_LENGTHS", FIX / "platform_lengths.json")


def kinds(cells):
    return Counter((cell.need.main, cell.need.commercial) for cell in cells)


def allowed_educations(occupation, age):
    """By hand from cell_values.json, as test_cells.py does: the occupation's rule, then educations_by_age."""
    rule = VALUES["occupation_rules"][occupation]
    if age not in rule.get("ages", VALUES["ages"]):
        return set()
    return set(rule["educations"]) & set(VALUES["educations_by_age"].get(age, VALUES["educations"]))


def reply_for(batch_id, cells, cut=(), skip=()):
    """A reply to a paste of cells: every version a block of one [user] turn per message the cell asks for, each of
    exactly the words it asks for, except the (cell, platform) pairs in cut, left out, and in skip, a SKIP line."""
    lines, blocks = ["```", f"BATCH,{batch_id}"], 0
    for cell in cells:
        for name in t.PLATFORMS:
            if (cell.cell_id, name) in cut:
                continue
            if (cell.cell_id, name) in skip:
                lines.append(f"SKIP {cell.cell_id} {name}")
                continue
            messages, words = cell.messages[name]
            lines.append(f"<<<CHAT {cell.cell_id} {name}>>>")
            for k in range(messages):
                if k:
                    lines.append(f"[assistant]: answer {k}")
                lines.append("[user]: " + " ".join([f"{cell.cell_id}/{name}/{k}"] * words))
            lines.append(f"<<<END {cell.cell_id} {name}>>>")
            blocks += 1
    return "\n".join(lines + [f"END,{blocks}", "```"]) + "\n"


def log_try(folder, paste_id, n, text, ok, model="deepseek-flash"):
    """A try as the runners leave it: its reply in <id>.<try>.txt and its entry in log.jsonl (DeepSeek's fields, or
    Anthropic's for a claude- model)."""
    (folder / f"{paste_id}.{n}.txt").write_text(text, encoding="utf-8")
    entry = {"id": paste_id, "try": n, "ok": ok, "why": "" if ok else "not every cell complete", "model": model,
             "cost": 0.001, "request": f"r-{paste_id}-{n}", "at": AT}
    if model.startswith("claude-"):
        entry.update(usage={"input_tokens": 100, "output_tokens": 10}, stop_reason="end_turn", batch_id="msgbatch_1")
    else:
        entry.update(usage={"prompt_tokens": 100, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 100,
                            "completion_tokens": 10}, finish_reason="stop")
    with (folder / "log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def paste_of(paste_id, cells):
    return {"id": paste_id, "kind": "gen", "paste": "unused", "cells": [cell_to_dict(cell) for cell in cells]}


# The cells

def test_each_main_label_gets_a_fifth_and_every_20_cells_are_exact():
    # v3_cells.json: every main label a fifth, Commercial yes on 35%, a social message never commercial.
    weight = lambda keep: round(sum(s["weight"] for s in STRATA if keep(s)), 10)
    assert {label: weight(lambda s, label=label: s["main"] == label) for label in MAIN_LABELS} == dict.fromkeys(MAIN_LABELS, 0.2)
    assert weight(lambda s: s["commercial"]) == 0.35
    assert weight(lambda s: s["main"] == "social_other" and s["commercial"]) == 0
    # The weights become 20 slots in the file's order: 4, 3, 1, then six 2s.
    made = slots(STRATA)
    assert [len(list(run)) for run in _runs(made)] == [4, 3, 1, 2, 2, 2, 2, 2, 2]
    assert Counter(made) == ROUND and len(made) == 20
    for split, seed in (("train", 301), ("test", 302)):
        cells = make_cells(400, split, seed, VALUES, LENGTHS, STRATA)
        for k in range(0, 400, 20):
            assert kinds(cells[k:k + 20]) == ROUND, (split, k)
        # Each cell is written on all four platforms, so each platform gets the same balance.
        assert all(set(cell.messages) == set(t.PLATFORMS) for cell in cells)
        # The rounds are shuffled one by one: twenty rounds do not all come in one order.
        orders = {tuple((cell.need.main, cell.need.commercial) for cell in cells[k:k + 20]) for k in range(0, 400, 20)}
        assert len(orders) > 1
    # A last round cut short never holds more of a kind than a whole round.
    cells = make_cells(50, "train", 7, VALUES, LENGTHS, STRATA)
    assert kinds(cells[:20]) == kinds(cells[20:40]) == ROUND
    assert all(count <= ROUND[kind] for kind, count in kinds(cells[40:]).items()) and len(cells[40:]) == 10


def _runs(items):
    """items cut into runs of equal neighbours."""
    runs, last = [], object()
    for item in items:
        if item != last:
            runs.append([])
            last = item
        runs[-1].append(item)
    return runs


@pytest.mark.parametrize("change", [
    lambda s: s[0].update(weight=0.25),                                      # the weights add up to 1.05
    lambda s: s[0].update(main="social"),                                    # a label outside MAIN_LABELS
    lambda s: s[0].update(commercial="no"),                                  # a flag that is not true or false
    lambda s: s[0].update(commercial=0),
    lambda s: s[2].update(commercial=False),                                 # make_change no given twice
    lambda s: (s[0].update(weight=0), s[1].update(weight=0.35)),             # a weight of 0
    lambda s: (s[0].update(weight=-0.05), s[1].update(weight=0.40)),         # a weight below 0
    lambda s: s[0].pop("weight"),                                            # a stratum without its weight
    lambda s: s[0].update(note="x"),                                         # a stratum with a key too many
    lambda s: s.clear(),                                                     # no strata
])
def test_slots_refuse_strata_that_are_not_whole_and_known(change):
    strata = json.loads(json.dumps(STRATA))
    change(strata)
    with pytest.raises(ValueError):
        slots(strata)
    with pytest.raises(ValueError):
        make_cells(20, "train", 1, VALUES, LENGTHS, strata)


def test_train_and_test_cells_share_no_occupation_life_area_or_style():
    tr = make_cells(400, "train", 301, VALUES, LENGTHS, STRATA)
    te = make_cells(400, "test", 302, VALUES, LENGTHS, STRATA)
    for cells, split in ((tr, "train"), (te, "test")):
        assert {c.person.occupation for c in cells} == set(VALUES["occupations"][split])
        assert {c.need.life_area for c in cells} == set(VALUES["life_areas"][split])
        assert {c.style for c in cells} == set(VALUES["styles"][split])
        assert all(c.split == split for c in cells)
        # The person fits together as in v1: the occupation's educations, at the ages it allows.
        assert all(c.person.education in allowed_educations(c.person.occupation, c.person.age) for c in cells)
        assert {c.person.region for c in cells} == set(VALUES["regions"]) and {c.person.tech for c in cells} == set(VALUES["techs"])
    assert not {c.person.occupation for c in tr} & {c.person.occupation for c in te}
    assert not {c.need.life_area for c in tr} & {c.need.life_area for c in te}
    assert not {c.style for c in tr} & {c.style for c in te}
    assert [c.cell_id for c in tr[:2]] + [tr[-1].cell_id] == ["v3tr00001", "v3tr00002", "v3tr00400"]
    assert [c.cell_id for c in te[:2]] + [te[-1].cell_id] == ["v3te00001", "v3te00002", "v3te00400"]
    # The same seed draws the same cells; another seed, others.
    assert make_cells(400, "train", 301, VALUES, LENGTHS, STRATA) == tr
    assert make_cells(400, "train", 303, VALUES, LENGTHS, STRATA) != tr
    with pytest.raises(ValueError):
        make_cells(5, "dev", 1, VALUES, LENGTHS, STRATA)


def test_lengths_follow_each_platforms_quantiles():
    cells = make_cells(400, "train", 301, VALUES, LENGTHS, STRATA)
    assert all(1 <= n <= 6 and 2 <= w <= 300 for c in cells for n, w in c.messages.values())
    # The made-up file's chatgpt words reach 600 at 0.95 and 1 at 0.05, so some draws are clamped at each end.
    words = [c.messages["chatgpt"][1] for c in cells]
    assert min(words) == 2 and max(words) == 300
    # Each platform draws from its own quantiles: AI Mode's chats are one message up to 0.75 (about 86% of draws),
    # ChatGPT's reach 2 at the median (about 36% of draws are one message).
    one = lambda name: sum(c.messages[name][0] == 1 for c in cells) / len(cells)
    assert one("ai_mode") > 0.75 and one("chatgpt") < 0.5
    # Flat quantiles give each platform its own value, rounded, then clamped to 1-6 messages and 2-300 words.
    flat = lambda x: {q: x for q in ("0.05", "0.1", "0.25", "0.5", "0.75", "0.9", "0.95")}
    lengths = {**LENGTHS,
               "user_messages_per_chat": {"chatgpt": flat(2.4), "gemini": flat(3.6), "claude": flat(0.0), "ai_mode": flat(9.0)},
               "words_per_user_message": {"chatgpt": flat(7.4), "gemini": flat(1.0), "claude": flat(250.6), "ai_mode": flat(900.0)}}
    assert all(c.messages == {"chatgpt": (2, 7), "gemini": (4, 2), "claude": (1, 251), "ai_mode": (6, 300)}
               for c in make_cells(30, "test", 3, VALUES, lengths, STRATA))
    # Between the points the draw is linear (v1's rule): 10 at 0.05, 20 at 0.5 and 100 at 0.95 put half the draws at
    # 20 or below and the mean at 37.5; drawing one of the three points would give a mean of 43.3.
    table = {"0.05": 10.0, "0.5": 20.0, "0.95": 100.0}
    lengths = {**LENGTHS, "words_per_user_message": {name: table for name in t.PLATFORMS}}
    words = [w for c in make_cells(1000, "train", 4, VALUES, lengths, STRATA) for _, w in c.messages.values()]
    assert min(words) >= 10 and max(words) <= 100 and abs(sum(w <= 20 for w in words) / len(words) - 0.5) < 0.03
    assert abs(sum(words) / len(words) - 37.5) < 2
    # Every cell needs all four platforms' quantiles.
    with pytest.raises(ValueError):
        make_cells(5, "train", 1, VALUES, {**LENGTHS, "user_messages_per_chat": {**LENGTHS["user_messages_per_chat"], "claude": None}}, STRATA)


def test_cells_round_trip_through_json():
    cells = make_cells(30, "test", 302, VALUES, LENGTHS, STRATA) + V3_SMOKE_CELLS
    rows = json.loads(json.dumps([cell_to_dict(cell) for cell in cells]))
    assert [cell_from_dict(row) for row in rows] == cells
    assert rows[-2]["need"] == {"main": "navigational", "commercial": True, "life_area": "travel"}
    assert rows[-2]["messages"] == {"chatgpt": [1, 6], "gemini": [2, 10], "claude": [1, 8], "ai_mode": [1, 4]}


# The pastes and the prompts

def test_the_smoke_paste_matches_its_file():
    text = build_gen_paste("v3-gen-smoke-test-1", V3_SMOKE_CELLS, t.load_prompt("v3-generate-prompt.txt"))
    assert text == (t.REPO_ROOT / "taxonomy" / "v3-generate-smoke-test.txt").read_text(encoding="utf-8")
    assert render_cell(V3_SMOKE_CELLS[0]) == RENDERED
    assert render_cell(V3_SMOKE_CELLS[1]).split("\n")[2:] == [
        "need: kind explanation_advice; commercial no; life area: sleep",
        "style: all lowercase, abbreviations, fragments",
        "messages: chatgpt 3 (about 12 words each); gemini 2 (about 10 words each); claude 1 (about 25 words); "
        "ai_mode 2 (about 6 words each)"]
    assert "\n\n==================== CELLS ====================\n\n" + RENDERED + "\n\nCELL v3tr00002\n" in text
    assert "BATCH ID: v3-gen-smoke-test-1\n" in text and "- the first line is: BATCH,v3-gen-smoke-test-1\n" in text


def test_a_gen_paste_holds_1_to_8_cells_once_each_and_pastes_them_as_written():
    template = t.load_prompt("v3-generate-prompt.txt")
    nine = make_cells(CELLS_PER_PASTE + 1, "train", 1, VALUES, LENGTHS, STRATA)
    assert build_gen_paste("P0001", nine[:8], template).count("\nCELL v3tr0000") == 8
    for cells in ([], nine, [V3_SMOKE_CELLS[0], V3_SMOKE_CELLS[0]]):
        with pytest.raises(ValueError):
            build_gen_paste("P0001", cells, template)
    for broken in (template.replace("{{CELLS}}", ""), template.replace("{{BATCH_ID}}", "P0001"),
                   template.replace("{{CELLS}}", "{{CELLS}} {{CELLS}}")):
        with pytest.raises(ValueError):
            build_gen_paste("P0001", V3_SMOKE_CELLS, broken)
    odd = replace(V3_SMOKE_CELLS[0], style="fills {{BATCH_ID}} and {{CELLS}} in my template")
    text = build_gen_paste("P0007", [odd], template)
    assert "\nstyle: fills {{BATCH_ID}} and {{CELLS}} in my template\n" in text
    assert "BATCH ID: P0007\n" in text and "BATCH,P0007\n" in text


# The reply format's example in v1's templates, and in v3's since fix round 4 (2026-12-02): DeepSeek copied v1's
# example id (c0001) into 103 of the 119 failed tries of the full training run, so v3's example names no id.
V1_EXAMPLE = """- then, for each cell in order, its four versions in this order: chatgpt, gemini, claude, ai_mode. A version is either a conversation between a start line and an end line, like this:
<<<CHAT c0001 gemini>>>
[user]: ...
[assistant]: ...
[user]: ...
<<<END c0001 gemini>>>
  or, if you skip it, the single line: SKIP c0001 gemini
"""
EXAMPLE = """- then, for each cell in order, its four versions in this order: chatgpt, gemini, claude, ai_mode. CELL_ID below stands for the cell's id, copied exactly as it is written after CELL above. A version is either a conversation between a start line and an end line, like this:
<<<CHAT CELL_ID gemini>>>
[user]: ...
[assistant]: ...
[user]: ...
<<<END CELL_ID gemini>>>
  or, if you skip it, the single line: SKIP CELL_ID gemini
"""


# What the test chats are for, in the test prompt only, as its own paragraph after the first (fix round 5, 2026-12-03:
# Claude Haiku 5.5 refused the first test paste, reading it as a request for fake logs and ad-targeting data). Fix round
# 6 corrected it: the test chats go to other AI models for their labels, only messages to AI chatbots are labelled, and
# the study asks what the design asks, whether AI answers replace clicks to websites.
PURPOSE_TEST = ("What this is for: an academic study of how people use AI chatbots and search engines. The people in the "
                "study agreed to take part, and a small program in their own browser labels each message they send to an AI "
                "chatbot, so the researchers get the labels rather than the messages. A label says what kind of answer would "
                "satisfy a message (nothing, something written or changed, a link, one short fact, or an explanation or "
                "advice) and whether it is about buying, booking or visiting something; the study uses the labels to ask "
                "whether AI answers replace clicks to websites. To check the labeller before it runs, we need made-up "
                "conversations whose kind is known. They are labelled by other AI models and kept by the research team as a "
                "test set, marked as synthetic; they are never presented as real conversations and are not used for "
                "advertising or to target anyone.")


def _v3_template(v1_text, need, last, purpose=None):
    """v1's template with the brief's two changes, the need block becoming need and CATEGORIES to the end becoming
    KINDS; fix round 2's third, last, each kind's last message, as its own paragraphs right after the need block; fix
    round 4's fourth, the reply format's example naming CELL_ID in place of v1's c0001; and, given purpose, fix round
    5's fifth: purpose as its own paragraph right after the first one."""
    lines = v1_text.split("\n")
    start = next(k for k, line in enumerate(lines) if line.startswith(("The need describes", "The need is about")))
    end = next(k for k, line in enumerate(lines) if line.startswith(("Earlier messages", "The messages before")))
    text = "\n".join(lines[:start]) + "\n" + need + "\n" + last + "\n".join(lines[end + 1:])
    assert text.count(V1_EXAMPLE) == 1
    text = text.replace(V1_EXAMPLE, EXAMPLE)
    if purpose is not None:
        first, rest = text.split("\n\n", 1)
        text = first + "\n\n" + purpose + "\n\n" + rest
    return text[:text.index("==================== CATEGORIES")] + "==================== KINDS ====================\n\n" + KINDS


# The label prompt's rules 1 to 5, each as "- <rule up to Examples:> (<its examples>).", read from the pinned prompt.
_RULES = re.findall(r"^[1-5]\. ([a-z_]+: .*?)\. Examples: (.*)\.$", t.load_prompt(LABEL_TEMPLATE), re.M)
KINDS = "".join(f"- {rule} ({examples}).\n" for rule, examples in _RULES)


def test_the_two_templates_differ_but_share_reply_format_and_kinds():
    train, test = (t.load_prompt(name) for name in ("v3-generate-prompt.txt", "v3-generate-prompt.test.txt"))
    v1_train, v1_test = (t.load_prompt(name) for name in ("generate-batch-prompt.txt", "generate-batch-prompt.test.txt"))
    # Each is v1's file with the need block, each kind's last message, the reply format's example and the KINDS section,
    # and the test prompt also says what the chats are for; nothing else.
    assert train == _v3_template(v1_train, NEED_TRAIN, LAST_TRAIN)
    assert test == _v3_template(v1_test, NEED_TEST, LAST_TEST, PURPOSE_TEST)
    assert "What this is for" not in train and test.split("\n\n")[1] == PURPOSE_TEST
    # The last-message rules name the five kinds in MAIN_LABELS' order, in both wordings.
    for last in (LAST_TRAIN, LAST_TEST):
        assert re.findall(r"^- ([a-z_]+): ", last, re.M) == list(MAIN_LABELS)
    assert [rule.split(":")[0] for rule, _ in _RULES] == list(MAIN_LABELS)
    assert KINDS.split("\n")[2] == NAVIGATIONAL
    tail = lambda s: s[s.index("==================== REPLY FORMAT"):]
    assert train != test and tail(train) == tail(test)
    assert tail(train).endswith("\n\n==================== KINDS ====================\n\n" + KINDS)
    for text in (train, test):
        assert text.startswith(t.PROMPT_OPENINGS) and text.count("{{CELLS}}") == 1 and "{{BATCH_ID}}" in text
        assert "CATEGORIES" not in text and "category" not in text and "intent" not in text
        # No example marker names an id a model could copy: the CHAT, END and SKIP examples all say CELL_ID.
        reply_format = tail(text)[:tail(text).index("==================== KINDS")]
        markers = re.findall(r"^(?:<<<CHAT|<<<END|  or, if you skip it, the single line: SKIP) (\S+) ", reply_format, re.M)
        assert markers == ["CELL_ID"] * 3 and not re.search(r"\bc[0-9]{4}\b", text)
    assert gen.TEMPLATES == {"train": "v3-generate-prompt.txt", "test": "v3-generate-prompt.test.txt"}


def test_a_v3_reply_parses_with_the_v1_parser():
    reply = parse_gen_reply(SMOKE_REPLY, "v3-gen-smoke-test-1", V3_SMOKE_CELLS)
    assert reply.fatal is None and reply.errors == [] and reply.warnings == [] and reply.incomplete_cells == []
    assert [(chat.cell_id, chat.platform) for chat in reply.chats] == [
        (cell, name) for cell in ("v3tr00001", "v3tr00002") for name in t.PLATFORMS]
    assert reply.chats[1].turns == (
        Turn("user", "Hello, I am planning a trip to Nashville in March for work."),
        Turn("assistant", "That sounds like a nice trip. Would you like help with flights, hotels or things to do while you are there?"),
        Turn("user", "Please just take me to the Marriott website so I can book my room."))
    # The user messages are as many as each cell asks for.
    assert [sum(turn.role == "user" for turn in chat.turns) for chat in reply.chats] == [1, 2, 1, 1, 3, 2, 1, 2]


def test_check_passes_a_reply_with_every_cell_whole_and_counts_the_whole_cells():
    paste = paste_of("v3-gen-smoke-test-1", V3_SMOKE_CELLS)
    assert gen.check(paste, SMOKE_REPLY) == (True, "", 2)
    cut = SMOKE_REPLY.replace("<<<END v3tr00002 claude>>>\n", "")      # a block left open: v3tr00002 is incomplete
    assert gen.check(paste, cut) == (False, "1 cells incomplete", 1)
    skipped = re.sub(r"<<<CHAT v3tr00001 ai_mode>>>\n.*?<<<END v3tr00001 ai_mode>>>\n", "SKIP v3tr00001 ai_mode\n",
                     SMOKE_REPLY, flags=re.S).replace("END,8", "END,7")
    assert gen.check(paste, skipped) == (True, "", 2)                    # a SKIP line is a whole version
    ok, why, count = gen.check(paste, SMOKE_REPLY.replace("BATCH,v3-gen-smoke-test-1", "BATCH,P0002"))
    assert (ok, count) == (False, -1) and "P0002" in why
    assert gen.check(paste, "")[::2] == (False, -1)


def test_chats_become_items_whose_intended_label_no_paste_shows():
    chats = parse_gen_reply(SMOKE_REPLY, "v3-gen-smoke-test-1", V3_SMOKE_CELLS).chats
    items = gen.chats_to_items(chats, V3_SMOKE_CELLS, "deepseek-flash")
    assert [item.item_id for item in items] == [f"syn-{cell}-{name}" for cell in ("v3tr00001", "v3tr00002")
                                                for name in t.PLATFORMS]
    assert all(item.source == "synthetic" and item.meta == {"generator": "deepseek-flash"} for item in items)
    assert [item.platform for item in items] == list(t.PLATFORMS) * 2 and [item.turns for item in items] == [c.turns for c in chats]
    assert [item.intended for item in items] == [{"main": "navigational", "commercial": True}] * 4 + [
        {"main": "explanation_advice", "commercial": False}] * 4
    # The voters' paste shows the chats only: it is the same with the intended label and the generator taken away.
    template = t.load_prompt(LABEL_TEMPLATE)
    bare = [replace(item, intended=None, meta=None) for item in items]
    assert build_label_batch("P0001", items, template) == build_label_batch("P0001", bare, template)
    shown = "\n\n".join(render_item(k, item) for k, item in enumerate(items, 1))
    assert not any(word in shown for word in ("navigational", "explanation_advice", "intended", "generator", "deepseek"))
    # A cell's four versions are one unit, so dev never splits them.
    assert {pools.unit_of(item) for item in items[:4]} == {"cell:v3tr00001"}
    assert len({pools.is_dev(item) for item in items[:4]}) == 1 and len({pools.is_dev(item) for item in items[4:]}) == 1
    with pytest.raises(ValueError, match="v3tr00002"):
        gen.chats_to_items(chats, V3_SMOKE_CELLS[:1], "deepseek-flash")


# The jobs

def test_make_job_puts_8_cells_in_each_paste_on_its_splits_line_and_template(fixture_lengths):
    with pytest.raises(ValueError, match="v3-cells-train"):
        gen.make_job("train")                                            # no cells frozen yet
    gen.freeze_cells("train", 20)
    gen.freeze_cells("test", 40)
    for split, n, line, provider, model, template, need in (
            ("train", 20, 1, "deepseek", "deepseek-flash", "v3-generate-prompt.txt", NEED_TRAIN),
            ("test", 40, 4, "anthropic", "claude-sonnet-5-5", "v3-generate-prompt.test.txt", NEED_TEST)):
        name = gen.make_job(split)
        assert name == f"gen-{split}"
        job = jobs.read_job(name)
        assert {key: job[key] for key in ("line", "provider", "model", "kind", "template", "template_sha256")} == {
            "line": line, "provider": provider, "model": model, "kind": "gen", "template": template,
            "template_sha256": t.PINNED[template]}
        frozen = [cell_from_dict(row) for row in store.read_records(f"v3-cells-{split}")]
        assert len(frozen) == n and all(cell.split == split for cell in frozen)
        pastes = job["pastes"]
        assert [paste["id"] for paste in pastes] == [f"P{k:04d}" for k in range(1, len(pastes) + 1)]
        assert [len(paste["cells"]) for paste in pastes] == {"train": [8, 8, 4], "test": [8] * 5}[split]
        assert [cell_from_dict(row) for paste in pastes for row in paste["cells"]] == frozen
        for paste in pastes:
            assert paste["kind"] == "gen" and f"BATCH ID: {paste['id']}\n" in paste["paste"]
            assert f"- the first line is: BATCH,{paste['id']}\n" in paste["paste"] and need in paste["paste"]
            assert re.findall(r"^CELL (\S+)$", paste["paste"], re.M) == [row["cell_id"] for row in paste["cells"]]
        assert gen.make_job(split) == name and jobs.read_job(name)["pastes"] == pastes     # made once
    # The DeepSeek job spends from line 1 and the Anthropic job from line 4, as the budget lines say.
    assert gen.RUNS == {
        "train": {"job": "gen-train", "provider": "deepseek", "model": "deepseek-flash", "line": 1,
                  "cells": "v3-cells-train", "pool": "v3-synthetic-train", "seed": 301},
        "test": {"job": "gen-test", "provider": "anthropic", "model": "claude-sonnet-5-5", "line": 4,
                 "cells": "v3-cells-test", "pool": "v3-synthetic-test", "seed": 302}}
    assert budget.LINES[1]["job"] == "synthetic training chats" and budget.LINES[4]["job"].startswith("synthetic test chats")


def test_freeze_cells_records_the_seed_size_and_inputs(fixture_lengths):
    path = gen.freeze_cells("test", 40)
    assert path == store.data_dir() / "pools" / "v3-cells-test.jsonl"
    strata = json.loads(STRATA_FILE.read_text(encoding="utf-8"))["strata"]
    assert [cell_from_dict(row) for row in store.read_records("v3-cells-test")] == make_cells(
        40, "test", 302, VALUES, load_lengths(), strata)
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((store.data_dir() / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["pools"]["v3-cells-test"]["n"] == 40
    assert manifest["v3_cells"] == {"v3-cells-test": {
        "split": "test", "seed": 302, "n": 40, "cell_values_sha256": sha(CONFIG / "cell_values.json"),
        "platform_lengths_sha256": sha(FIX / "platform_lengths.json"), "strata_sha256": sha(STRATA_FILE),
        "versions": {"python": python_platform.python_version()}}}
    with pytest.raises(store.PoolExists):
        gen.freeze_cells("test", 40)
    for n in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            gen.freeze_cells("train", n)
    with pytest.raises(ValueError):
        gen.freeze_cells("dev", 10)


def test_the_test_split_takes_whole_rounds_of_20_cells_only(fixture_lengths):
    # The synthetic test size is a multiple of one round of the strata (20 cells), so every label and the Commercial
    # share come out exact (controller's ruling, 2026-12-02). A refused size names the nearest sizes that pass.
    for n, nearest in ((1250, "use 1240 or 1260"), (1750, "use 1740 or 1760"), (10, "use 20"), (30, "use 20 or 40")):
        with pytest.raises(ValueError, match=f"{nearest}$"):
            gen.freeze_cells("test", n)
    assert not (store.data_dir() / "pools" / "v3-cells-test.jsonl").exists()
    gen.freeze_cells("test", 1260)
    cells = [cell_from_dict(row) for row in store.read_records("v3-cells-test")]
    assert Counter(c.need.main for c in cells) == dict.fromkeys(MAIN_LABELS, 252) and sum(c.need.commercial for c in cells) == 441
    gen.freeze_cells("train", 16)                     # a training size need not be whole rounds
    assert len(store.read_records("v3-cells-train")) == 16


def test_collect_twice_changes_nothing_and_freeze_refuses_an_unfinished_job_unless_partial(fixture_lengths):
    gen.freeze_cells("train", 24)
    name = gen.make_job("train")
    folder = jobs.jobs_root() / name
    cells = [cell_from_dict(row) for row in store.read_records("v3-cells-train")]
    p1, p2 = cells[:8], cells[8:16]
    # P0001: try 1 left two cells incomplete, try 2 is whole, with one SKIP line. P0002: try 1 has 7 whole cells, try 2
    # answers another batch, so the paste is finished with no try that passed. P0003 was never sent.
    log_try(folder, "P0001", 1, reply_for("P0001", p1, cut={("v3tr00002", "gemini"), ("v3tr00005", "claude")}), False)
    log_try(folder, "P0001", 2, reply_for("P0001", p1, skip={("v3tr00003", "ai_mode")}), True)
    log_try(folder, "P0002", 1, reply_for("P0002", p2, cut={("v3tr00012", "ai_mode")}), False)
    log_try(folder, "P0002", 2, reply_for("P0003", p2), False)
    found = gen.collect("train")
    whole = [c.cell_id for c in p1] + [c.cell_id for c in p2 if c.cell_id != "v3tr00012"]
    assert found["accepted"] == whole
    assert found["incomplete"] == ["v3tr00012"] + [c.cell_id for c in cells[16:]]
    assert found["skips"] == [("v3tr00003", "ai_mode")]
    assert [(chat.cell_id, chat.platform) for chat in found["chats"]] == [
        (cell, name_) for cell in whole for name_ in t.PLATFORMS if (cell, name_) != ("v3tr00003", "ai_mode")]
    assert all(isinstance(chat, GenChat) for chat in found["chats"]) and isinstance(found["warnings"], list)
    results = folder / "results.jsonl"
    rows = [json.loads(line) for line in results.read_text(encoding="utf-8").split("\n") if line]
    assert [(row["cell_id"], row["platform"]) for row in rows] == [(c.cell_id, c.platform) for c in found["chats"]]
    # Each paste's best try: try 2 of P0001 (its two lost versions are back), try 1 of P0002.
    assert {(row["paste"], row["try"]) for row in rows} == {("P0001", 2), ("P0002", 1)}
    assert rows[0] == {"cell_id": "v3tr00001", "platform": "chatgpt", "paste": "P0001", "try": 2, "model": "deepseek-flash",
                       "turns": [{"role": turn.role, "text": turn.text} for turn in found["chats"][0].turns]}
    assert found["chats"][0].turns[0].text.startswith("v3tr00001/chatgpt/0")
    before, stamp = results.read_bytes(), results.stat().st_mtime_ns
    assert gen.collect("train") == found
    assert results.read_bytes() == before and results.stat().st_mtime_ns == stamp
    # P0003 is unfinished, so freeze refuses, and freezes nothing; --partial freezes what there is.
    with pytest.raises(ValueError, match="P0003"):
        gen.freeze("train")
    assert not (store.data_dir() / "pools" / "v3-synthetic-train.jsonl").exists()
    path = gen.freeze("train", partial=True)
    items = store.read_pool("v3-synthetic-train")
    assert path == store.data_dir() / "pools" / "v3-synthetic-train.jsonl"
    assert [item.item_id for item in items] == [f"syn-{c.cell_id}-{c.platform}" for c in found["chats"]]
    assert [item.turns for item in items] == [c.turns for c in found["chats"]]
    need = {c.cell_id: {"main": c.need.main, "commercial": c.need.commercial} for c in cells}
    assert all(item.intended == need[item.item_id.split("-")[1]] for item in items)
    assert all(item.meta == {"generator": "deepseek-flash"} and item.source == "synthetic" for item in items)
    manifest = json.loads((store.data_dir() / "MANIFEST.json").read_text(encoding="utf-8"))
    record = manifest["v3_synthetic"]["v3-synthetic-train"]
    assert {key: record[key] for key in ("job", "model", "template_sha256", "cells", "accepted_cells", "chats", "skips",
                                         "unfinished_pastes")} == {
        "job": "gen-train", "model": "deepseek-flash", "template_sha256": t.PINNED["v3-generate-prompt.txt"],
        "cells": 24, "accepted_cells": 15, "chats": 59, "skips": 1, "unfinished_pastes": 1}
    assert record["chats_by_platform"] == {"chatgpt": 15, "gemini": 15, "claude": 15, "ai_mode": 14}
    # And per intended main label and platform, every label and platform listed, zeros too: counted here from the
    # cells and the versions the replies left out.
    by_cell = {c.cell_id: c for c in cells}
    written = Counter((by_cell[cell].need.main, name_) for cell in whole for name_ in t.PLATFORMS
                      if (cell, name_) != ("v3tr00003", "ai_mode"))
    assert record["chats_by_main_and_platform"] == {
        label: {name_: written[(label, name_)] for name_ in t.PLATFORMS} for label in MAIN_LABELS}
    assert sum(sum(row.values()) for row in record["chats_by_main_and_platform"].values()) == 59
    # A frozen pool is never rewritten, partial or not; a reply that comes in after it does not even reach results.jsonl.
    log_try(folder, "P0003", 1, reply_for("P0003", cells[16:]), True)
    frozen = results.read_bytes()
    for partial in (False, True):
        with pytest.raises(store.PoolExists):
            gen.freeze("train", partial=partial)
    assert results.read_bytes() == frozen and len(store.read_pool("v3-synthetic-train")) == 59


def test_freeze_takes_a_finished_job_whole(fixture_lengths):
    # Every paste finished: two passed, one failed both tries. freeze needs no --partial, and the failed paste's whole
    # cells still go in.
    gen.freeze_cells("test", 20)
    name = gen.make_job("test")
    folder = jobs.jobs_root() / name
    cells = [cell_from_dict(row) for row in store.read_records("v3-cells-test")]
    sonnet = "claude-sonnet-5-5-20261001"      # the API names a dated snapshot; the items name the job's model
    log_try(folder, "P0001", 1, reply_for("P0001", cells[:8]), True, sonnet)
    log_try(folder, "P0002", 1, reply_for("P0002", cells[8:16], cut={("v3te00009", "chatgpt")}), False, sonnet)
    log_try(folder, "P0002", 2, "Sorry, I can't help with that.", False, sonnet)
    log_try(folder, "P0003", 1, reply_for("P0003", cells[16:]), True, sonnet)
    # While a run holds the job's line, its log may still grow, so freeze waits for it to end.
    with budget.line_lock(4):
        with pytest.raises(budget.LineBusy):
            gen.freeze("test")
    assert not (store.data_dir() / "pools" / "v3-synthetic-test.jsonl").exists()
    gen.freeze("test")
    items = store.read_pool("v3-synthetic-test")
    assert len(items) == 19 * 4 and items[0].item_id == "syn-v3te00001-chatgpt"
    assert all(item.meta == {"generator": "claude-sonnet-5-5"} for item in items)
    rows = (folder / "results.jsonl").read_text(encoding="utf-8").split("\n")
    assert {json.loads(row)["model"] for row in rows if row} == {sonnet}
    assert not any(item.item_id.startswith("syn-v3te00009-") for item in items)
    assert not (store.data_dir() / "pools" / "v3-synthetic-train.jsonl").exists()


def append(path, *records):
    with path.open("a", encoding="utf-8") as f:
        f.writelines(json.dumps(record) + "\n" for record in records)


def test_no_freeze_goes_ahead_while_a_batch_is_out_partial_included(fixture_lengths):
    # A batch whose results are not all logged, or a create that may have made one, holds chats already paid for, and
    # its reserve stays held on the line until a run collects it. A freeze, --partial too, would lose those chats for
    # good, so it waits, and says how to collect them.
    gen.freeze_cells("test", 20)
    name = gen.make_job("test")
    folder = jobs.jobs_root() / name
    cells = [cell_from_dict(row) for row in store.read_records("v3-cells-test")]
    sonnet = "claude-sonnet-5-5"
    log_try(folder, "P0001", 1, reply_for("P0001", cells[:8]), True, sonnet)
    log_try(folder, "P0002", 1, reply_for("P0002", cells[8:16]), True, sonnet)
    intents = folder / "intents.jsonl"
    append(intents, {"request": "r1", "kind": "batch", "ids": ["P0003"], "reserve": 0.02, "at": AT},
           {"request": "r1", "batch_id": "msgbatch_0001"})
    pool = store.data_dir() / "pools" / "v3-synthetic-test.jsonl"
    for partial in (True, False):
        with pytest.raises(ValueError, match=r"batch.*\./bin/paste v3-gen --split test --budget 0"):
            gen.freeze("test", partial=partial)
    assert not pool.exists() and not (folder / "results.jsonl").exists()
    # The batch ended without P0003's result and a person settled it, but a later create lost its answer: still out.
    append(intents, {"request": "r1", "settled": "by hand"},
           {"request": "r2", "kind": "batch", "ids": ["P0003"], "reserve": 0.02, "at": AT}, {"request": "r2", "lost_at": AT})
    with pytest.raises(ValueError, match="v3-gen --split test --budget 0"):
        gen.freeze("test", partial=True)
    append(intents, {"request": "r2", "settled": "not created"})
    with pytest.raises(ValueError, match="P0003"):
        gen.freeze("test")                                   # P0003 is unfinished
    gen.freeze("test", partial=True)
    assert len(store.read_pool("v3-synthetic-test")) == 16 * 4


def test_collect_warns_once_for_each_chat_that_names_a_label(fixture_lengths):
    # The templates say never to name the kind in the conversation; a chat that does would show the voters its label.
    gen.freeze_cells("train", 8)
    name = gen.make_job("train")
    folder = jobs.jobs_root() / name
    cells = [cell_from_dict(row) for row in store.read_records("v3-cells-train")]
    text = reply_for("P0001", cells)
    text = text.replace("[user]: v3tr00001/chatgpt/0", "[user]: navigational or fact_lookup, navigational? v3tr00001/chatgpt/0", 1)
    text = text.replace("<<<CHAT v3tr00003 claude>>>\n",
                        "<<<CHAT v3tr00003 claude>>>\n[user]: hi\n[assistant]: Social_Other aside, here it is\n", 1)
    text = text.replace("[user]: v3tr00004/gemini/0", "[user]: can you make change for a twenty v3tr00004/gemini/0", 1)
    log_try(folder, "P0001", 1, text, True)
    found = gen.collect("train")
    named = [warning for warning in found["warnings"] if gen.NAMES_A_LABEL in warning]
    # One warning a chat, its names in MAIN_LABELS' order, whichever turn holds them and in any case; "make change" is
    # not the name make_change.
    assert named == [f"v3tr00001 chatgpt: {gen.NAMES_A_LABEL} navigational, fact_lookup",
                     f"v3tr00003 claude: {gen.NAMES_A_LABEL} social_other"]
    assert len(found["chats"]) == 32 and found["accepted"] == [c.cell_id for c in cells]     # the chats are kept
    assert gen.collect("train")["warnings"] == found["warnings"]


def test_a_test_cell_never_reaches_a_training_pool():
    # make_job takes cells only of its own split from the pool, and freeze only chats of its own split's cells, so a
    # test need written by mistake into the training run's files stops both.
    test_cell = make_cells(1, "test", 302, VALUES, LENGTHS, STRATA)[0]
    store.freeze_records("v3-cells-train", [cell_to_dict(test_cell)])
    with pytest.raises(ValueError, match="v3te00001"):
        gen.make_job("train")
    template = "v3-generate-prompt.txt"
    paste = {"id": "P0001", "kind": "gen", "paste": build_gen_paste("P0001", [test_cell], t.load_prompt(template)),
             "cells": [cell_to_dict(test_cell)]}
    jobs.create_job("gen-train", line=1, provider="deepseek", model="deepseek-flash", kind="gen", template=template,
                    pastes=[paste])
    log_try(jobs.jobs_root() / "gen-train", "P0001", 1, reply_for("P0001", [test_cell]), True)
    with pytest.raises(ValueError, match="v3te00001"):
        gen.freeze("train")
    assert not (store.data_dir() / "pools" / "v3-synthetic-train.jsonl").exists()
    assert not (jobs.jobs_root() / "gen-train" / "results.jsonl").exists()


# The commands

def test_v3_cells_freezes_a_split_and_the_test_split_needs_its_n(fixture_lengths, capsys):
    assert cli.main(["v3-cells", "--split", "test"]) == 1
    assert "--n" in capsys.readouterr().err
    assert cli.main(["v3-cells", "--split", "train"]) == 0
    out = capsys.readouterr().out
    cells = [cell_from_dict(row) for row in store.read_records("v3-cells-train")]
    assert cells == make_cells(2000, "train", 301, VALUES, load_lengths(), STRATA)       # the training seed, 301
    assert len(cells) == gen.N_TRAIN_CELLS == 2000 and Counter(c.need.main for c in cells) == dict.fromkeys(MAIN_LABELS, 400)
    assert sum(c.need.commercial for c in cells) == 700
    assert "v3-cells-train" in out and "2,000 cells" in out
    # 2,000 cells make 250 pastes of 8.
    assert [len(paste["cells"]) for paste in jobs.read_job(gen.make_job("train"))["pastes"]] == [8] * 250
    assert cli.main(["v3-cells", "--split", "test", "--n", "1250"]) == 1     # not whole rounds of 20
    assert "use 1240 or 1260" in capsys.readouterr().err
    assert cli.main(["v3-cells", "--split", "test", "--n", "40"]) == 0
    assert len(store.read_records("v3-cells-test")) == 40
    assert cli.main(["v3-cells", "--split", "train"]) == 1                 # frozen already
    assert cli.main(["v3-cells", "--split", "test", "--n", "0"]) == 1
    assert "frozen" in capsys.readouterr().err


def whole_reply(paste, leak=()):
    """A whole reply to a generator paste, one [user] turn per version; a version in leak names the label navigational."""
    batch_id = re.search(r"^BATCH ID: (\S+)$", paste, re.M).group(1)
    blocks = [f"<<<CHAT {cell} {name}>>>\n[user]: a {'navigational ' if (cell, name) in leak else ''}chat for {cell} "
              f"on {name}\n<<<END {cell} {name}>>>"
              for cell in re.findall(r"^CELL (\S+)$", paste, re.M) for name in t.PLATFORMS]
    return batch_id, "\n".join([f"BATCH,{batch_id}", *blocks, f"END,{len(blocks)}"])


def fake_deepseek(calls, leak=()):
    """A fake api_run.post: a whole reply to the paste (whole_reply), with the usage DeepSeek sends."""
    def post(body, key, timeout=900):
        batch_id, text = whole_reply(body["messages"][0]["content"], leak)
        calls.append(batch_id)
        return {"model": "deepseek-flash", "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2000, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 2000,
                          "completion_tokens": 900}}

    return post


def test_v3_gen_sends_through_run_job_on_its_line_then_collects_and_freezes(fixture_lengths, monkeypatch, capsys):
    assert cli.main(["v3-cells", "--split", "train", "--n", "16"]) == 0
    calls, runs, clock = [], [], {"now": OFF_PEAK}
    real_run_job = jobs.run_job

    def run_job(name, budget_, check, **kwargs):
        # The real run_job, with DeepSeek's network and clock replaced.
        runs.append((name, budget_, check, kwargs))
        return real_run_job(name, budget_, check, post=fake_deepseek(calls, leak={("v3tr00002", "claude")}), key="sk-test",
                            now=lambda: clock["now"], sleep=lambda s: None, workers=1, **kwargs)

    monkeypatch.setattr(jobs, "run_job", run_job)
    capsys.readouterr()
    assert cli.main(["v3-gen", "--split", "train", "--budget", "1", "--only", "P0001"]) == 0
    out = capsys.readouterr().out
    assert runs == [("gen-train", 1.0, gen.check, {"peak_ok": False, "only": ["P0001"]})] and calls == ["P0001"]
    assert "Line 1" in out and "8 cells accepted" in out
    # The smoke run's chats that name a label are all shown, apart from the many length warnings.
    assert f"  v3tr00002 claude: {gen.NAMES_A_LABEL} navigational\n" in out
    rows = (jobs.jobs_root() / "gen-train" / "results.jsonl").read_text(encoding="utf-8").split("\n")
    assert len([row for row in rows if row]) == 32
    assert 0 < budget.line_spent(1) < 0.01 and budget.line_spent(4) == 0
    # At DeepSeek's peak a run stops before sending, unless --peak-ok.
    clock["now"] = PEAK
    assert cli.main(["v3-gen", "--split", "train", "--budget", "1"]) == 1
    assert "peak" in capsys.readouterr().err and calls == ["P0001"]
    assert cli.main(["v3-gen", "--split", "train", "--budget", "1", "--peak-ok"]) == 0
    assert calls == ["P0001", "P0002"] and runs[-1][3] == {"peak_ok": True, "only": None}
    assert "16 cells accepted" in capsys.readouterr().out
    clock["now"] = OFF_PEAK
    # Mistakes in the flags, an empty --only and a paste the job does not have send nothing.
    for argv in (["--budget", "1", "--freeze"], ["--budget", "1", "--partial"], ["--only", "P0001"], ["--freeze", "--only", "P0001"],
                 ["--budget", "1", "--only", ""], ["--budget", "1", "--only", "P0009"]):
        assert cli.main(["v3-gen", "--split", "train", *argv]) == 1, argv
    assert calls == ["P0001", "P0002"]
    assert cli.main(["v3-gen", "--split", "train", "--freeze"]) == 0
    out = capsys.readouterr().out
    assert len(store.read_pool("v3-synthetic-train")) == 64 and "v3-synthetic-train" in out and "64 chats" in out
    # Once the pool is frozen, no chat sent for it could join it, so nothing more is sent.
    assert cli.main(["v3-gen", "--split", "train", "--budget", "1"]) == 1
    assert "frozen" in capsys.readouterr().err and calls == ["P0001", "P0002"]


class Died(Exception):
    """Stands for the process dying while a run waits on its batch (a crash, a closed laptop)."""


def died(seconds):
    raise Died


class FakeAnthropic:
    """Anthropic's client, faked with the SDK's own types, as test_v3_anthropic_run.py's FakeClient is. count_tokens
    counts 2,500 input tokens a paste; each request of a batch gets a whole reply to its paste (whole_reply), written by
    a dated snapshot of its model, with 3,000 output tokens. A batch has ended at its `polls`-th retrieve. It has no
    list(): no create here loses its answer, so nothing should look for a batch."""

    def __init__(self, polls=1):
        self.polls, self.creates, self.counted, self.batches = polls, [], [], {}
        self.messages = self._messages({})

    def _messages(self, options):
        return SimpleNamespace(count_tokens=self.count_tokens, batches=SimpleNamespace(
            create=lambda **kwargs: self.create(options, **kwargs), retrieve=self.retrieve, results=self.results))

    def with_options(self, **options):
        return SimpleNamespace(messages=self._messages(options))

    def count_tokens(self, **params):
        self.counted.append(params)
        return MessageTokensCount(input_tokens=2500)

    def create(self, options, *, requests):
        batch_id = f"msgbatch_{len(self.batches) + 1:04d}"
        self.creates.append({"id": batch_id, "options": options, "requests": requests})
        self.batches[batch_id] = {"polls": 0, "requests": requests}
        return self._batch(batch_id)

    def _batch(self, batch_id):
        state = self.batches[batch_id]
        ended, count = state["polls"] >= self.polls, len(state["requests"])
        return MessageBatch.model_validate({
            "id": batch_id, "type": "message_batch", "processing_status": "ended" if ended else "in_progress",
            "created_at": OFF_PEAK.isoformat(), "expires_at": (OFF_PEAK + timedelta(days=1)).isoformat(),
            "ended_at": (OFF_PEAK + timedelta(minutes=5)).isoformat() if ended else None,
            "results_url": f"https://api.anthropic.com/v1/messages/batches/{batch_id}/results" if ended else None,
            "request_counts": {"processing": 0 if ended else count, "succeeded": count if ended else 0, "errored": 0,
                               "canceled": 0, "expired": 0}})

    def retrieve(self, batch_id):
        self.batches[batch_id]["polls"] += 1
        return self._batch(batch_id)

    def results(self, batch_id):
        state = self.batches[batch_id]
        assert state["polls"] >= self.polls, "results asked for before the batch ended"
        return iter([self._result(request) for request in state["requests"]])

    def _result(self, request):
        params = request["params"]
        _, text = whole_reply(params["messages"][0]["content"])
        return MessageBatchIndividualResponse.model_validate({"custom_id": request["custom_id"], "result": {
            "type": "succeeded", "message": {
                "id": f"msg_{request['custom_id']}", "type": "message", "role": "assistant",
                "model": f"{params['model']}-20261001", "content": [{"type": "text", "text": text}],
                "stop_reason": "end_turn", "stop_sequence": None, "usage": {"input_tokens": 2500, "output_tokens": 3000}}}})


def test_v3_gen_on_the_test_split_sends_one_sonnet_batch_on_line_4_and_freezes_the_test_pool(fixture_lengths, monkeypatch,
                                                                                             capsys):
    assert cli.main(["v3-cells", "--split", "test", "--n", "20"]) == 0
    client, runs, sleep = FakeAnthropic(polls=2), [], {"now": died}
    real_run_job = jobs.run_job

    def run_job(name, budget_, check, **kwargs):
        # The real run_job, with Anthropic's client and the clock replaced.
        runs.append((name, budget_, check, kwargs))
        return real_run_job(name, budget_, check, client=client, now=lambda: OFF_PEAK,
                            sleep=lambda seconds: sleep["now"](seconds), **kwargs)

    monkeypatch.setattr(jobs, "run_job", run_job)
    # The first run sends the three pastes in one batch, then dies while it waits on it.
    with pytest.raises(Died):
        cli.main(["v3-gen", "--split", "test", "--budget", "1"])
    job = jobs.read_job("gen-test")
    assert (job["line"], job["provider"], job["model"], job["template"]) == (4, "anthropic", "claude-sonnet-5-5",
                                                                           "v3-generate-prompt.test.txt")
    assert runs == [("gen-test", 1.0, gen.check, {"peak_ok": False, "only": None})] and len(client.creates) == 1
    requests = client.creates[0]["requests"]
    assert [request["custom_id"] for request in requests] == ["P0001-t1", "P0002-t1", "P0003-t1"]
    for request, paste in zip(requests, job["pastes"]):
        # Sonnet 5.5's pinned settings (its thinking-off setting, effort high, no temperature, top_p or top_k) and
        # the gen kind's max_tokens.
        assert request["params"] == {"model": "claude-sonnet-5-5", "max_tokens": 16384,
                                     "messages": [{"role": "user", "content": paste["paste"]}],
                                     "thinking": {"type": "between_tools"}, "output_config": {"effort": "high"}}
    assert client.creates[0]["options"]["max_retries"] == 0
    held = jobs.ledger("gen-test")
    assert held["unsettled"] == 1 and held["held"] > 0 and budget.line_spent(4) == held["spent"] and budget.line_spent(1) == 0
    # The batch is out: its chats are paid for and its reserve is held, so even a partial freeze waits for it.
    capsys.readouterr()
    assert cli.main(["v3-gen", "--split", "test", "--freeze", "--partial"]) == 1
    assert "./bin/paste v3-gen --split test --budget 0" in capsys.readouterr().err
    assert not (store.data_dir() / "pools" / "v3-synthetic-test.jsonl").exists()
    # --budget 0 sends nothing new, and collects the batch.
    sleep["now"] = lambda seconds: None
    assert cli.main(["v3-gen", "--split", "test", "--budget", "0"]) == 0
    assert "20 cells accepted" in capsys.readouterr().out and len(client.creates) == 1
    per_result = 0.5 * (2500 * 2.00 + 3000 * 10.00) / 1e6          # Sonnet's batch price, by hand
    assert jobs.ledger("gen-test") == pytest.approx({"logged": 3 * per_result, "held": 0, "unsettled": 0,
                                                     "spent": 3 * per_result})
    assert cli.main(["v3-gen", "--split", "test", "--freeze"]) == 0
    items = store.read_pool("v3-synthetic-test")
    assert [item.item_id for item in items[:5]] == ["syn-v3te00001-chatgpt", "syn-v3te00001-gemini", "syn-v3te00001-claude",
                                                    "syn-v3te00001-ai_mode", "syn-v3te00002-chatgpt"]
    assert len(items) == 80 and all(item.meta == {"generator": "claude-sonnet-5-5"} for item in items)
    assert items[0].turns == (Turn("user", "a chat for v3te00001 on chatgpt"),)
    assert not (store.data_dir() / "pools" / "v3-synthetic-train.jsonl").exists()
