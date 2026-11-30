import dataclasses
import pytest
from chatcls import taxonomy as t
from chatcls.items import Item, Turn, read_items
from chatcls.label_batches import LabelRow, build_label_batch, find_batch_id, parse_label_reply

FIX = t.REPO_ROOT / "train" / "tests" / "fixtures"
SMOKE_REPLY = (t.REPO_ROOT / "taxonomy" / "label-batch-smoke-test.reply.txt").read_text()
SMOKE_PASTE = (t.REPO_ROOT / "taxonomy" / "label-batch-smoke-test.txt").read_text(encoding="utf-8")
TEMPLATE = t.load_prompt("label-batch-prompt.txt")

def test_smoke_batch_matches_file():
    text, ids = build_label_batch("smoke-test-1", read_items(FIX / "smoke_items.jsonl"), t.load_prompt("label-batch-prompt.txt"))
    assert text == (t.REPO_ROOT / "taxonomy" / "label-batch-smoke-test.txt").read_text()
    assert ids == [f"smoke-{i}" for i in range(1, 6)]

def test_batch_caps():
    items = read_items(FIX / "smoke_items.jsonl") * 10      # 50 items
    _, ids = build_label_batch("b", items, t.load_prompt("label-batch-prompt.txt"))
    assert len(ids) == 40

def test_batch_never_shows_intended():
    it = dataclasses.replace(read_items(FIX / "smoke_items.jsonl")[0],
                             intended={"purpose": "work", "intent": "doing", "category": "zz_secret_category"})
    text, _ = build_label_batch("b", [it], t.load_prompt("label-batch-prompt.txt"))
    assert "zz_secret_category" not in text

def test_oversized_item_goes_alone():
    items = read_items(FIX / "smoke_items.jsonl")
    _, ids = build_label_batch("b", items, t.load_prompt("label-batch-prompt.txt"), max_chars=100)
    assert ids == ["smoke-1"]

def test_parses_smoke_reply():
    r = parse_label_reply(SMOKE_REPLY, "smoke-test-1", 5)
    assert r.fatal is None and r.errors == [] and len(r.rows) == 5
    assert r.rows[1] == LabelRow(1, "non_work", "doing", "creative_ideation")
    assert r.rows[4].work == "work"

def test_tolerates_fences_prose_crlf_case():
    noisy = "Here you go:\r\n```\r\n" + SMOKE_REPLY.replace("asking", "Asking ").replace("\n", "\r\n") + "```\r\nAnything else?"
    assert parse_label_reply(noisy, "smoke-test-1", 5).rows == parse_label_reply(SMOKE_REPLY, "smoke-test-1", 5).rows

def test_rejects_wrong_batch():
    r = parse_label_reply(SMOKE_REPLY, "smoke-test-2", 5)
    assert r.rows == {} and "smoke-test-1" in r.fatal and "smoke-test-2" in r.fatal

def test_missing_and_bad_rows():
    lines = SMOKE_REPLY.splitlines()
    lines[3] = "3,0,asking,cooking"                        # unknown topic on row 3
    lines.insert(6, "5,0,asking,specific_info")             # duplicate row 5
    lines.insert(6, "9,0,asking,specific_info")             # out of range
    del lines[2]                                            # row 2 missing
    r = parse_label_reply("\n".join(lines), "smoke-test-1", 5)
    assert sorted(r.rows) == [1, 4, 5] and r.rows[5].intent == "expressing"
    joined = " | ".join(r.errors)
    assert "cooking" in joined and "duplicate 5" in joined and "9" in joined and "missing: 2, 3" in joined

def test_end_count_mismatch_is_an_error_not_fatal():
    r = parse_label_reply(SMOKE_REPLY.replace("END,5", "END,4"), "smoke-test-1", 5)
    assert r.fatal is None and len(r.rows) == 5 and any("END" in e for e in r.errors)

@pytest.mark.parametrize("text", ["", "   \n", "I need you to label a batch of chatbot conversations ..."])
def test_prompt_instead_of_reply(text):
    assert parse_label_reply(text, "smoke-test-1", 5).fatal

# Below: rules that the tests above leave unchecked.

def test_placeholder_text_in_a_chat_is_pasted_as_written():
    it = Item("p", "wildchat", "chatgpt", (Turn("user", "fill {{BATCH_ID}} and {{ITEMS}} in my template"),))
    text, _ = build_label_batch("L0007", [it], TEMPLATE)
    assert "[user]: fill {{BATCH_ID}} and {{ITEMS}} in my template\n" in text
    assert "BATCH ID: L0007\n" in text and "BATCH,L0007\n" in text

def test_char_cap_covers_the_whole_paste_and_stops_at_the_first_misfit():
    items = read_items(FIX / "smoke_items.jsonl")
    items = items + [items[2]]          # a short sixth item, which would fit where the fifth does not
    _, ids = build_label_batch("smoke-test-1", items, TEMPLATE, max_chars=len(SMOKE_PASTE))
    assert ids == [f"smoke-{i}" for i in range(1, 6)]
    _, ids = build_label_batch("smoke-test-1", items, TEMPLATE, max_chars=len(SMOKE_PASTE) - 1)
    assert ids == [f"smoke-{i}" for i in range(1, 5)]

def test_empty_batch_refused():
    with pytest.raises(ValueError):
        build_label_batch("b", [], TEMPLATE)

def test_template_without_its_placeholders_refused():
    items = read_items(FIX / "smoke_items.jsonl")
    # The generator template has no {{ITEMS}}; the second has no {{BATCH_ID}}.
    for template in (t.load_prompt("generate-batch-prompt.txt"), TEMPLATE.replace("{{BATCH_ID}}", "x")):
        with pytest.raises(ValueError):
            build_label_batch("b", items, template)

@pytest.mark.parametrize("bad", [
    "1,0,doing",                            # three fields
    "1,0,doing,creative_ideation,extra",    # five fields
    "1.,0,doing,creative_ideation",         # n is not a number
    "1,non_work,doing,creative_ideation",   # work as a word: never coerced
    "1,2,doing,creative_ideation",          # work is not 1 or 0
    "1,0,helping,creative_ideation",        # unknown intent
    "1,0,doing,creative ideation",          # topic not written as listed
])
def test_bad_row_rejected_not_coerced(bad):
    r = parse_label_reply(SMOKE_REPLY.replace("1,0,doing,creative_ideation", bad), "smoke-test-1", 5)
    assert r.fatal is None and sorted(r.rows) == [2, 3, 4, 5]
    assert len(r.errors) == 2 and "missing: 1" in r.errors

def test_reply_without_batch_line_is_fatal():
    r = parse_label_reply(SMOKE_REPLY.replace("BATCH,smoke-test-1\n", ""), "smoke-test-1", 5)
    assert r.fatal and r.rows == {} and r.batch_id is None

def test_reads_only_from_batch_to_end():
    rows = SMOKE_REPLY.splitlines()[1:6]
    text = "\n".join(["1,1,doing,write_fiction",                      # before BATCH: not read
                      "BATCH,smoke-test-1", "```", rows[0], "", "  ", *rows[1:], "````", "END,5",
                      "1,1,doing,write_fiction", "Anything else?"])   # after END: not read
    r = parse_label_reply(text, "smoke-test-1", 5)
    assert r.errors == [] and r.batch_id == "smoke-test-1" and len(r.rows) == 5
    assert r.rows[1].topic == "creative_ideation"

def test_reply_cut_before_end_keeps_its_rows():
    r = parse_label_reply(SMOKE_REPLY.replace("END,5\n", ""), "smoke-test-1", 5)
    assert r.fatal is None and len(r.rows) == 5 and any("END" in e for e in r.errors)

def test_rows_that_stop_short_are_fatal():
    # Rows 1 to 4 of 5 look the same whether ChatGPT left out row 5 or skipped an item and renumbered.
    short = SMOKE_REPLY.replace("5,0,expressing,greetings_and_chitchat\n", "").replace("END,5", "END,4")
    r = parse_label_reply(short, "smoke-test-1", 5)
    assert r.rows == {} and "4 of 5" in r.fatal
    r = parse_label_reply(short.replace("END,4", "9,0,asking,specific_info\nEND,4"), "smoke-test-1", 5)
    assert r.rows == {} and "4 of 5" in r.fatal      # a number past the last item does not count

def test_gap_in_the_middle_keeps_the_other_rows():
    r = parse_label_reply(SMOKE_REPLY.replace("3,0,asking,purchasable_products\n", ""), "smoke-test-1", 5)
    assert r.fatal is None and sorted(r.rows) == [1, 2, 4, 5] and "missing: 3" in r.errors

def test_invalid_last_row_still_keeps_the_numbering():
    text = SMOKE_REPLY.replace("5,0,expressing,greetings_and_chitchat", "5,0,expressing,small_talk")
    r = parse_label_reply(text, "smoke-test-1", 5)
    assert r.fatal is None and sorted(r.rows) == [1, 2, 3, 4]
    assert any("small_talk" in e for e in r.errors) and "missing: 5" in r.errors

def test_rows_that_run_past_the_end_are_fatal():
    r = parse_label_reply(SMOKE_REPLY.replace("END,5", "6,0,asking,specific_info\nEND,5"), "smoke-test-1", 5)
    assert r.rows == {} and "run past 5" in r.fatal
    r = parse_label_reply(SMOKE_REPLY.replace("END,5", "6,0,asking,cooking\nEND,5"), "smoke-test-1", 5)
    assert r.rows == {} and "run past 5" in r.fatal      # an invalid row still carries its number

def test_item_labelled_twice_and_renumbered_is_fatal():
    rows = SMOKE_REPLY.splitlines()[:4]                  # BATCH, then rows 1 to 3
    rows += ["4,0,asking,purchasable_products",          # item 3 labelled a second time
             "5,1,asking,computer_programming",          # item 4
             "6,0,expressing,greetings_and_chitchat",    # item 5
             "END,6"]
    r = parse_label_reply("\n".join(rows), "smoke-test-1", 5)
    assert r.rows == {} and "run past 5" in r.fatal

def test_whole_paste_refused_as_the_prompt():
    # The paste's reply-format example has a BATCH,example line, so it would otherwise read as a
    # reply to a batch named "example".
    r = parse_label_reply("\n " + SMOKE_PASTE, "smoke-test-1", 5)
    assert r.rows == {} and "prompt" in r.fatal

def test_find_batch_id():
    reply = "Sure:\r\n```\r\nBATCH,L0007 \r\n1,0,asking,specific_info\r\nEND,1\r\n```"
    assert find_batch_id(reply) == "L0007"
    assert find_batch_id("1,0,asking,specific_info\nEND,1") is None
