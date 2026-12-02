import pytest
from chatcls import taxonomy as t
from chatcls.gen_replies import GenChat, chats_to_items, parse_gen_reply
from chatcls.items import Turn
from helpers import SMOKE_CELLS, SMOKE_GEN_REPLY, cut_block

REPLY = SMOKE_GEN_REPLY
BATCH = "gen-smoke-test-1"

def test_parses_smoke_reply():
    r = parse_gen_reply(REPLY, "gen-smoke-test-1", SMOKE_CELLS)
    assert r.fatal is None and r.errors == [] and r.warnings == [] and r.incomplete_cells == []
    assert len(r.chats) == 8 and r.chats[0].turns[-1] == Turn("user", "Can you make it a little firmer and say they are due by noon every Friday? Please keep it respectful becuase we work with these guys regularly.")

def test_skip_line():
    text = cut_block(REPLY, "c0001", "ai_mode").replace("END,8", "SKIP c0001 ai_mode\nEND,7")
    r = parse_gen_reply(text, "gen-smoke-test-1", SMOKE_CELLS)
    assert r.skips == [("c0001", "ai_mode")] and len(r.chats) == 7

def test_incomplete_cell_dropped():
    r = parse_gen_reply(cut_block(REPLY, "c0002", "claude"), "gen-smoke-test-1", SMOKE_CELLS)
    assert r.incomplete_cells == ["c0002"] and {c.cell_id for c in r.chats} == {"c0001"}

def test_platform_must_be_known():
    bad = REPLY.replace("<<<CHAT c0001 gemini>>>", "<<<CHAT c0001 bard>>>")
    r = parse_gen_reply(bad, "gen-smoke-test-1", SMOKE_CELLS)
    assert r.incomplete_cells == ["c0001"] and len(r.errors) >= 1

def test_a_closing_assistant_turn_is_dropped_with_a_warning_and_the_cell_kept():
    # A conversation must end with the user's last message (the one labelled). A chatbot that answers it anyway
    # (DeepSeek often does) loses that answer; the user's messages stay as written.
    marker = "<<<END c0002 ai_mode>>>"
    r = parse_gen_reply(REPLY.replace(marker, "[assistant]: here is a closing answer\n" + marker, 1), "gen-smoke-test-1", SMOKE_CELLS)
    assert r.incomplete_cells == [] and len(r.chats) == 8
    chat = next(c for c in r.chats if (c.cell_id, c.platform) == ("c0002", "ai_mode"))
    plain = next(c for c in parse_gen_reply(REPLY, "gen-smoke-test-1", SMOKE_CELLS).chats if (c.cell_id, c.platform) == ("c0002", "ai_mode"))
    assert chat.turns == plain.turns and chat.turns[-1].role == "user"
    assert "c0002 ai_mode: its closing [assistant] turn was dropped, since a conversation ends with the user's last message" in r.warnings

def test_an_empty_closing_assistant_turn_is_dropped_too():
    # DeepSeek sometimes leaves "[assistant]:" with nothing after it at the end of every chat of a reply.
    marker = "<<<END c0002 ai_mode>>>"
    r = parse_gen_reply(REPLY.replace(marker, "[assistant]:\n" + marker, 1), "gen-smoke-test-1", SMOKE_CELLS)
    assert r.incomplete_cells == [] and len(r.chats) == 8
    assert "c0002 ai_mode: its closing [assistant] turn was dropped, since a conversation ends with the user's last message" in r.warnings

def test_an_empty_turn_before_the_end_still_makes_the_version_invalid():
    marker = "<<<END c0002 ai_mode>>>"
    r = parse_gen_reply(REPLY.replace(marker, "[assistant]:\n[user]: and one more thing\n" + marker, 1), "gen-smoke-test-1", SMOKE_CELLS)
    assert r.incomplete_cells == ["c0002"]


def test_a_version_that_starts_with_an_assistant_turn_is_still_invalid():
    marker = "<<<CHAT c0002 ai_mode>>>\n"
    r = parse_gen_reply(REPLY.replace(marker, marker + "[assistant]: hello first\n", 1), "gen-smoke-test-1", SMOKE_CELLS)
    assert r.incomplete_cells == ["c0002"]

def test_gen_tolerates_noise():
    noisy = "Sure!\n```\n" + REPLY.replace("\n", "\r\n") + "```\n"
    assert len(parse_gen_reply(noisy, "gen-smoke-test-1", SMOKE_CELLS).chats) == 8

def test_gen_rejects_wrong_batch_and_prompt():
    assert parse_gen_reply(REPLY, "G0009", SMOKE_CELLS).fatal
    assert (parse_gen_reply("I need realistic example conversations ...", "G0009", SMOKE_CELLS).fatal
            == "the clipboard holds the prompt, not the chatbot's reply")

def test_chats_to_items():
    its = chats_to_items(parse_gen_reply(REPLY, "gen-smoke-test-1", SMOKE_CELLS).chats, SMOKE_CELLS)
    assert its[0].item_id == "syn-c0001-chatgpt" and its[0].intended == {"purpose": "work", "intent": "doing", "category": "personal_writing_or_communication"}

# Below: rules that the tests above leave unchecked.

def test_noise_and_capitals_change_nothing():
    noisy = ("Here you go:\r\n```\r\n" + REPLY.replace("[user]:", "[User]:").replace("c0001 claude", "c0001 Claude")
             .replace("\n", "\r\n") + "```\r\nWant more?")
    assert parse_gen_reply(noisy, BATCH, SMOKE_CELLS) == parse_gen_reply(REPLY, BATCH, SMOKE_CELLS)

@pytest.mark.parametrize("text", ["", " \n", "no batch line\n<<<CHAT c0001 chatgpt>>>\n[user]: hi\n<<<END c0001 chatgpt>>>"])
def test_fatal_replies_return_nothing(text):
    r = parse_gen_reply(text, BATCH, SMOKE_CELLS)
    assert r.fatal and (r.chats, r.skips, r.incomplete_cells, r.errors, r.warnings) == ([], [], [], [], [])

def test_wrong_batch_names_both_ids():
    r = parse_gen_reply(REPLY, "G0009", SMOKE_CELLS)
    assert r.batch_id == BATCH and BATCH in r.fatal and "G0009" in r.fatal and r.chats == []

def test_turn_text_is_stripped_at_its_ends_and_keeps_inner_lines():
    chats = parse_gen_reply(REPLY, BATCH, SMOKE_CELLS).chats
    assert chats[0].turns[1] == Turn("assistant", "I can help with that. Here's a professional but friendly draft:\n\n"
        "Subject: Reminder: Weekly Timesheet Submission\n\nGood morning,\n\nThis is a reminder that all subcontractor "
        "timesheets need to be submitted by the weekly deadline. Late submissions can delay payroll processing and "
        "create extra work for our office.\n\nWe appreciate your cooperation in getting these turned in on time.\n\n"
        "Thank you,\nOffice Management")
    code = REPLY.replace("[user]: professional subcontractor email reminder timesheets due Friday noon sample wording\n",
                         "[user]:   fix this  \n    for x in xs:\n        print(x)\n\n")
    assert parse_gen_reply(code, BATCH, SMOKE_CELLS).chats[3].turns == (Turn("user", "fix this  \n    for x in xs:\n        print(x)"),)

def test_end_count_is_an_error_and_a_cut_off_reply_keeps_its_whole_cells():
    r = parse_gen_reply(REPLY.replace("END,8", "END,9"), BATCH, SMOKE_CELLS)
    assert r.fatal is None and len(r.chats) == 8 and len(r.errors) == 1 and "END,9" in r.errors[0]
    r = parse_gen_reply(REPLY[:REPLY.index("[user]: im in nursing school")], BATCH, SMOKE_CELLS)
    assert r.fatal is None and [c.cell_id for c in r.chats] == ["c0001"] * 4 and r.incomplete_cells == ["c0002"]
    assert "no END, line after the BATCH, line, so the reply may have been cut off" in r.errors

@pytest.mark.parametrize("old, new, error", [
    ("<<<END c0002 claude>>>", "<<<END c0002 gemini>>>", "line 49: c0002 claude: it is closed by <<<END c0002 gemini>>>"),
    ("<<<END c0002 claude>>>", "<<<END c0001 claude>>>", "line 49: c0002 claude: it is closed by <<<END c0001 claude>>>"),
    ("<<<END c0002 chatgpt>>>\n", "", "line 31: c0002 chatgpt: no <<<END c0002 chatgpt>>> line closes it"),
    ("<<<END c0002 ai_mode>>>\n", "", "line 52: c0002 ai_mode: no <<<END c0002 ai_mode>>> line closes it"),
    ("<<<CHAT c0002 claude>>>\n", "<<<CHAT c0002 claude>>>\nhere is the chat:\n",
     "line 49: c0002 claude: text before its first turn: here is the chat:"),
    ("[user]: waking up 3am every night causes", "[assistant]: waking up 3am every night causes",
     "line 52: c0002 ai_mode: it starts with an [assistant] turn, not a [user] turn"),
    ("[user]: hey why am i waking up randomly at like 3am", "[user]:", "line 42: c0002 gemini: turn 1 has no text"),
])
def test_an_invalid_version_drops_its_cell_with_one_error(old, new, error):
    r = parse_gen_reply(REPLY.replace(old, new), BATCH, SMOKE_CELLS)
    assert r.incomplete_cells == ["c0002"] and {c.cell_id for c in r.chats} == {"c0001"} and r.errors == [error]

def test_a_skip_line_inside_a_block_ends_it():
    text = cut_block(REPLY, "c0002", "ai_mode").replace("<<<END c0002 claude>>>\n", "SKIP c0002 ai_mode\n")
    r = parse_gen_reply(text.replace("END,8", "END,7"), BATCH, SMOKE_CELLS)
    assert r.incomplete_cells == ["c0002"] and r.errors == ["line 49: c0002 claude: no <<<END c0002 claude>>> line closes it"]

def test_a_version_given_twice_drops_its_cell():
    block = REPLY[REPLY.index("<<<CHAT c0001 ai_mode>>>"):REPLY.index("<<<CHAT c0002 chatgpt>>>")]
    r = parse_gen_reply(REPLY.replace("END,8", block + "END,9"), BATCH, SMOKE_CELLS)
    assert r.incomplete_cells == ["c0001"] and {c.cell_id for c in r.chats} == {"c0002"} and len(r.errors) == 1
    r = parse_gen_reply(REPLY.replace("END,8", "SKIP c0002 gemini\nEND,8"), BATCH, SMOKE_CELLS)
    assert r.incomplete_cells == ["c0002"] and r.skips == [] and len(r.errors) == 1

@pytest.mark.parametrize("old, new", [
    ("END,8", "SKIP c0003 gemini\nEND,8"),                            # a cell outside the batch
    ("END,8", "<<<CHAT c0003 gemini>>>\n[user]: hi\n<<<END c0003 gemini>>>\nEND,9"),   # a whole chat for one
    ("END,8", "SKIP c0001 bard\nEND,8"),                              # a platform outside PLATFORMS
    ("<<<CHAT c0002 chatgpt>>>", "Cell 2:\n<<<CHAT c0002 chatgpt>>>"),                       # text between blocks
    ("<<<END c0001 claude>>>", "<<<END c0001 claude>>>\n<<<END c0001 claude>>>"),           # an end marker with no block
])
def test_stray_lines_are_errors_that_drop_nothing(old, new):
    r = parse_gen_reply(REPLY.replace(old, new), BATCH, SMOKE_CELLS)
    assert len(r.chats) == 8 and r.incomplete_cells == [] and r.skips == [] and len(r.errors) == 1

CLAUDE_REST = REPLY[REPLY.index("[assistant]: I can help you put together"):
                    REPLY.index("<<<END c0001 claude>>>\n") + len("<<<END c0001 claude>>>\n")]

@pytest.mark.parametrize("old, new, cell, error", [
    # ChatGPT closes c0001 claude after its first user turn and writes the rest of it outside the block.
    ("\n[assistant]: I can help you put together", "\n<<<END c0001 claude>>>\n[assistant]: I can help you put together",
     "c0001", "line 21: c0001 claude: a turn outside any block follows it on line 24"),
    # The same with no second END marker, so only the turn outside the block can show it: one user turn
    # alone would be a valid chat.
    (CLAUDE_REST, "<<<END c0001 claude>>>\n" + CLAUDE_REST.removesuffix("<<<END c0001 claude>>>\n"),
     "c0001", "line 21: c0001 claude: a turn outside any block follows it on line 24"),
    # A SKIP line, then the chat it skipped anyway.
    ("<<<CHAT c0001 ai_mode>>>\n", "SKIP c0001 ai_mode\n", "c0001",
     "line 28: c0001 ai_mode: a turn outside any block follows it on line 29"),
    # c0002 claude closed in the middle of its only user turn, the rest of it as plain text, then its end marker again.
    ("[user]: im in nursing school and my sleep has been so bad lately. i wake up",
     "[user]: im in nursing school and my sleep has been so bad lately.\n<<<END c0002 claude>>>\ni wake up", "c0002",
     "line 49: c0002 claude: <<<END c0002 claude>>> comes again on line 53, after lines outside any block"),
])
def test_a_chat_that_goes_on_after_its_end_marker_drops_its_cell(old, new, cell, error):
    r = parse_gen_reply(REPLY.replace(old, new), BATCH, SMOKE_CELLS)
    assert r.incomplete_cells == [cell] and cell not in {c.cell_id for c in r.chats} and len(r.chats) == 4
    assert error in r.errors

def test_skips_and_chats_come_in_cell_then_platform_order():
    # The reply gives c0001 chatgpt last and the two SKIP lines first, c0002's before c0001's.
    moved = REPLY[REPLY.index("<<<CHAT c0001 chatgpt>>>"):REPLY.index("<<<CHAT c0001 gemini>>>")]
    text = cut_block(cut_block(cut_block(REPLY, "c0001", "chatgpt"), "c0001", "claude"), "c0002", "gemini")
    text = text.replace("BATCH,gen-smoke-test-1\n", "BATCH,gen-smoke-test-1\nSKIP c0002 gemini\nSKIP c0001 claude\n")
    r = parse_gen_reply(text.replace("END,8", moved + "END,6"), BATCH, SMOKE_CELLS)
    assert r.errors == [] and r.skips == [("c0001", "claude"), ("c0002", "gemini")]
    assert [(c.cell_id, c.platform) for c in r.chats] == [("c0001", "chatgpt"), ("c0001", "gemini"), ("c0001", "ai_mode"),
                                                          ("c0002", "chatgpt"), ("c0002", "claude"), ("c0002", "ai_mode")]

def test_warnings_never_reject():
    # c0001 gemini asks for 1 message of about 30 words: 2 messages averaging 16 words warn about the count only.
    # c0001 ai_mode asks for about 10 words: 3 words is under half.
    text = (REPLY.replace("We need it firm but not rude.\n", "We need it firm but not rude.\n[assistant]: Here is a draft.\n[user]: thanks a lot\n")
                 .replace("professional subcontractor email reminder timesheets due Friday noon sample wording", "timesheet email template"))
    r = parse_gen_reply(text, BATCH, SMOKE_CELLS)
    assert r.errors == [] and r.incomplete_cells == [] and len(r.chats) == 8
    assert len(r.warnings) == 2 and "c0001 gemini" in r.warnings[0] and "c0001 ai_mode" in r.warnings[1]

def test_chats_to_items_keep_the_taxonomy_purpose_and_refuse_unknown_cells():
    chats = parse_gen_reply(REPLY, BATCH, SMOKE_CELLS).chats
    its = chats_to_items(chats, SMOKE_CELLS)
    assert [i.item_id for i in its] == [f"syn-{c}-{p}" for c in ("c0001", "c0002") for p in t.PLATFORMS]
    assert its[4].intended == {"purpose": "non_work", "intent": "asking", "category": "health_fitness_beauty_or_self_care"}
    assert all(i.source == "synthetic" and i.platform == c.platform and i.turns == c.turns for i, c in zip(its, chats))
    with pytest.raises(ValueError):
        chats_to_items([GenChat("c0009", "claude", (Turn("user", "hi"),))], SMOKE_CELLS)

def test_cell_id_of_reads_the_cell_from_a_synthetic_items_id():
    from chatcls.gen_replies import cell_id_of
    from chatcls.items import Item
    its = chats_to_items(parse_gen_reply(REPLY, BATCH, SMOKE_CELLS).chats, SMOKE_CELLS)
    assert [cell_id_of(i) for i in its] == ["c0001"] * 4 + ["c0002"] * 4
    chat = (Turn("user", "hi"),)
    for other in (Item("wc-ab12-0", "wildchat", "chatgpt", chat),           # a real item
                  Item("syn-c0001-gemini", "synthetic", "claude", chat),    # the platform does not match
                  Item("syn--claude", "synthetic", "claude", chat),         # no cell
                  Item("syn-c0001-claude", "wildchat", "claude", chat)):    # not synthetic
        assert cell_id_of(other) is None

FIRMER = "[user]: Can you make it a little firmer"    # the last user turn of c0001 chatgpt

@pytest.mark.parametrize("line", [
    "END,2024-01-31,shipped",         # a pasted CSV line
    "END,",
    "SKIP that part",                 # a user's sentence
    "SKIP c0003 gemini",              # a cell outside the batch
    "SKIP c0001 bard",                # a platform outside PLATFORMS
    "<<<CHAT c0003 gemini>>>",
    "<<<CHAT c0002 bard>>>",
])
def test_a_line_inside_a_chat_that_names_no_version_of_the_batch_stays_in_the_chat(line):
    text = REPLY.replace(FIRMER, "[user]: here is the log\n" + line + "\n" + FIRMER[len("[user]: "):], 1)
    r = parse_gen_reply(text, BATCH, SMOKE_CELLS)
    assert r.errors == [] and r.incomplete_cells == [] and len(r.chats) == 8 and r.ended
    assert r.chats[0].turns[-1].text.startswith(f"here is the log\n{line}\nCan you make it a little firmer")

@pytest.mark.parametrize("line, error", [
    ("END,8", "line 2: c0001 chatgpt: no <<<END c0001 chatgpt>>> line closes it"),
    ("SKIP c0001 claude", "line 2: c0001 chatgpt: no <<<END c0001 chatgpt>>> line closes it"),
    ("<<<CHAT c0002 claude>>>", "line 2: c0001 chatgpt: no <<<END c0001 chatgpt>>> line closes it"),
])
def test_a_line_inside_a_chat_that_names_a_version_of_the_batch_still_ends_it(line, error):
    text = REPLY.replace(FIRMER, "[user]: here is the log\n" + line + "\n" + FIRMER[len("[user]: "):], 1)
    r = parse_gen_reply(text, BATCH, SMOKE_CELLS)
    assert "c0001" in r.incomplete_cells and error in r.errors

def test_an_end_line_without_a_number_is_an_error_and_still_ends_the_reply():
    r = parse_gen_reply(REPLY.replace("END,8", "END,eight\n<<<CHAT c0003 claude>>>"), BATCH, SMOKE_CELLS)
    assert r.ended and len(r.chats) == 8 and r.errors == ["line 59: the END line has no conversation count: END,eight"]
