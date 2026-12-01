# test_round_run.py: run.sh, the file work of a round run (train/config/round-run.sh, copied into each round
# folder by export). pbcopy and pbpaste are faked by a file; the shell is the system's /bin/bash 3.2.
import shutil
import pytest
from helpers import RUN_SH, Runner

MODEL = "chatgpt.com GPT-5.2 Instant"
LABEL_1 = ("I need you to label a batch of chatbot conversations.\n\nBATCH ID: L0001\n\n"
           "<<<ITEM 1>>>\n[user]: café au lait 😀\n<<<END 1>>>\n\n"
           "<<<ITEM 2>>>\n[user]: hi there\n<<<END 2>>>\n\n"
           "Reply with a single code block.\n- the first line is: BATCH,L0001\n\n"
           "For example, a batch of two items would get:\nBATCH,example\n1,0,asking,how_to_advice\n"
           "2,1,doing,edit_or_critique_provided_text\nEND,2\n")
LABEL_2 = LABEL_1.replace("L0001", "L0002").replace(
    "<<<END 2>>>\n", "<<<END 2>>>\n\n<<<ITEM 3>>>\n[user]: " + "a much longer question " * 40 + "\n<<<END 3>>>\n")
GEN_1 = ("Write example conversations.\n\nBATCH ID: G0001\n\nCELL c0001\nperson: a nurse\n\nCELL c0002\nperson: a cook\n\n"
         "Reply with a single code block.\n- the first line is: BATCH,G0001\n"
         "- other: If the capability requested doesn't fit any of the above categories.\n")
PLATFORMS = ("chatgpt", "gemini", "claude", "ai_mode")


def label_reply(batch_id, rows, end=None):
    lines = [f"BATCH,{batch_id}", *[f"{k},0,asking,specific_info" for k in range(1, rows + 1)], f"END,{end or rows}"]
    return "\n".join(lines) + "\n"


def gen_reply(skip=(), cells=("c0001", "c0002")):
    lines, chats = ["BATCH,G0001"], 0
    for cell in cells:
        for p in PLATFORMS:
            if (cell, p) in skip:
                lines.append(f"SKIP {cell} {p}")
            else:
                lines += [f"<<<CHAT {cell} {p}>>>", f"[user]: hello from {cell} on {p}", "[assistant]: hi", f"<<<END {cell} {p}>>>"]
                chats += 1
    return "\n".join(lines + [f"END,{chats}"]) + "\n"


@pytest.fixture
def folder(tmp_path):
    """A round folder as export writes it: batches/ with two label batches and a generator batch, and run.sh."""
    f = tmp_path / "round-1"
    (f / "batches").mkdir(parents=True)
    for batch_id, text in (("L0001", LABEL_1), ("L0002", LABEL_2), ("G0001", GEN_1)):
        (f / "batches" / f"{batch_id}.txt").write_bytes(text.encode("utf-8"))
    shutil.copyfile(RUN_SH, f / "run.sh")
    (f / "run.sh").chmod(0o755)
    return f


@pytest.fixture
def run(folder, tmp_path):
    return Runner(folder, tmp_path)


def replies(folder):
    return (folder / "replies.md").read_text(encoding="utf-8")


def start(run, *ids):
    """Set the model and copy each batch, as a run that sent them would have."""
    assert run("model", MODEL).returncode == 0
    for batch_id in ids:
        assert run("copy", batch_id).returncode == 0


# model, next, copy

def test_the_model_line_starts_the_file_and_a_second_model_is_refused(run, folder):
    r = run("model", MODEL)
    assert r.returncode == 0 and replies(folder) == f"MODEL: {MODEL}\n\n"
    assert run("model", MODEL).returncode == 0                  # resuming with the same model
    r = run("model", "chatgpt.com GPT-5.2 Thinking")
    assert r.returncode == 3 and r.stderr.startswith("MODEL_CHANGED:") and replies(folder) == f"MODEL: {MODEL}\n\n"
    assert run("model").returncode == 2


def test_copy_puts_the_exact_batch_on_the_clipboard_and_says_what_the_box_should_hold(run, folder):
    start(run)
    r = run("copy", "L0001")
    assert r.returncode == 0 and r.stdout.startswith("COPIED L0001:")
    assert run.held() == (folder / "batches" / "L0001.txt").read_bytes()
    # JavaScript counts the emoji as two characters, and the message box keeps no newlines in its textContent.
    units = len(LABEL_1.replace("\n", "").encode("utf-16-le")) // 2
    assert f"hold {units} characters" in r.stdout and r.stdout.rstrip().endswith("end with: END,2")
    assert (folder / ".run" / "inflight" / "L0001").exists()


def test_copy_needs_the_model_line_a_known_batch_and_a_clipboard_that_takes_it(run, folder, tmp_path):
    r = run("copy", "L0001")
    assert r.returncode == 2 and r.stderr.startswith("NO_MODEL:")
    start(run)
    for bad in ("L9999", "../L0001", ""):
        r = run("copy", bad)
        assert r.returncode == 2 and r.stderr.startswith("UNKNOWN:"), bad
    (tmp_path / "broken").mkdir()
    r = Runner(folder, tmp_path / "broken", broken_copy=True)("copy", "L0001")
    assert r.returncode == 4 and r.stderr.startswith("CLIPBOARD:")
    assert not (folder / ".run" / "inflight" / "L0001").exists() and "\tL0001\t" not in (folder / "run-log.tsv").read_text()


def test_next_hands_out_batches_in_order_and_skips_those_in_flight_or_done(run, folder):
    start(run)
    assert run("next").stdout == "G0001\n"
    run("copy", "G0001")
    assert run("next").stdout == "L0001\n"
    run("copy", "L0001")
    run("copy", "L0002")
    assert run("next").stdout.startswith("WAIT: G0001 L0001 L0002 ")
    run.put(label_reply("L0001", 2))
    assert run("save", "L0001").returncode == 0
    assert run("refused", "L0002").returncode == 0
    run.put(gen_reply())
    assert run("save", "G0001").returncode == 0
    assert run("next").stdout == "DONE\n"


# save

def test_save_stores_a_reply_copied_with_fences_and_crlf_and_the_batch_is_done(run, folder):
    start(run, "L0001")
    run.put("```text\r\nBATCH,L0001\r\n1,0,asking,how_to_advice\r\n2,1,doing,edit_or_critique_provided_text\r\nEND,2\r\n```\r\n")
    r = run("save", "L0001")
    assert r.returncode == 0 and r.stdout.startswith("STORED L0001: rows 2 of 2, END,2.")
    assert replies(folder) == (f"MODEL: {MODEL}\n\n"
                               "BATCH,L0001\n1,0,asking,how_to_advice\n2,1,doing,edit_or_critique_provided_text\nEND,2\n\n")
    assert not (folder / ".run" / "inflight" / "L0001").exists()
    r = run("copy", "L0001")
    assert r.returncode == 2 and r.stderr.startswith("DONE_ALREADY:")


@pytest.mark.parametrize("clipboard, code, word", [
    ("", 5, "EMPTY"),
    (None, 5, "STILL_PROMPT"),                                    # the copy button did nothing
    ("other batch", 5, "STILL_PROMPT"),                           # it still holds the batch copied for another tab
    (label_reply("L0002", 3), 6, "WRONG_BATCH"),
    ("I can't help with labelling these conversations.", 5, "NO_BATCH_LINE"),
    ("BATCH,example\n1,0,asking,how_to_advice\nEND,2\n", 5, "NO_BATCH_LINE"),   # the prompt's example names no batch
])
def test_save_stores_nothing_when_the_clipboard_holds_the_wrong_thing(run, folder, clipboard, code, word):
    start(run, "L0001")
    if clipboard == "other batch":
        run("copy", "L0002")
    elif clipboard is not None:
        run.put(clipboard)
    r = run("save", "L0001")
    assert r.returncode == code and r.stderr.startswith(f"{word}:")
    assert replies(folder) == f"MODEL: {MODEL}\n\n" and (folder / ".run" / "inflight" / "L0001").exists()


def test_save_needs_the_batch_in_flight(run):
    start(run)
    run.put(label_reply("L0001", 2))
    r = run("save", "L0001")
    assert r.returncode == 2 and r.stderr.startswith("NOT_SENT:")


def test_a_reply_in_parts_is_joined_without_its_repeated_batch_line(run, folder):
    start(run, "L0002")
    run.put("BATCH,L0002\n1,0,asking,specific_info\n2,0,asking,specific_info\n")
    r = run("save", "L0002")
    assert r.returncode == 7 and r.stdout.startswith("PARTIAL L0002:")
    r = run("save", "L0002")                                      # the copy of the next part missed
    assert r.returncode == 5 and r.stderr.startswith("DUPLICATE:")
    run.put("```\nBATCH,L0002\n3,1,doing,specific_info\nEND,3\n```\n")
    r = run("save", "L0002")
    assert r.returncode == 0 and r.stdout.startswith("STORED L0002: rows 3 of 3, END,3.")
    assert replies(folder) == (f"MODEL: {MODEL}\n\nBATCH,L0002\n1,0,asking,specific_info\n2,0,asking,specific_info\n"
                               "3,1,doing,specific_info\nEND,3\n\n")


def test_a_generator_reply_is_counted_against_four_versions_a_cell(run, folder):
    start(run, "G0001")
    run.put(gen_reply(skip={("c0002", "ai_mode")}))
    r = run("save", "G0001")
    assert r.returncode == 0 and r.stdout.startswith("STORED G0001: 7 chats and 1 skipped of 8 versions, END,7.")
    assert replies(folder).endswith("SKIP c0002 ai_mode\nEND,7\n\n")


def test_a_generator_reply_without_a_cell_goes_back_in_the_queue_though_its_end_line_agrees(run, folder):
    start(run, "G0001")
    run.put(gen_reply(cells=("c0001",)))
    r = run("save", "G0001")
    assert r.returncode == 0 and r.stdout.startswith("STORED G0001: 4 chats and 0 skipped of 8 versions, END,4.")
    assert "back in the queue" in r.stdout and run("next").stdout == "G0001\n"


def test_counts_that_do_not_match_send_the_batch_once_more_and_both_copies_are_kept(run, folder):
    start(run, "L0002")
    run.put(label_reply("L0002", 2))
    r = run("save", "L0002")
    assert r.returncode == 0 and r.stdout.startswith("STORED L0002: rows 2 of 3, END,2.") and "back in the queue" in r.stdout
    run("copy", "G0001")
    run("copy", "L0001")
    assert run("next").stdout == "L0002\n"                       # not in flight and not done
    assert run("copy", "L0002").returncode == 0
    run.put(label_reply("L0002", 3, end=2))
    r = run("save", "L0002")
    assert r.returncode == 0 and "last try" in r.stdout
    assert replies(folder).count("BATCH,L0002\n") == 2
    assert run("copy", "L0002").stderr.startswith("DONE_ALREADY:")


# refused, drop, release

def test_refused_records_the_line_with_the_number_chatgpt_named(run, folder):
    start(run, "L0001")
    r = run("refused", "L0001", "2")
    assert r.returncode == 0 and replies(folder).endswith("\n\nREFUSED,L0001,2\n\n")
    r = run("refused", "L0002", "two")
    assert r.returncode == 2 and r.stderr.startswith("USAGE:")
    assert run("refused", "L0002").returncode == 0 and replies(folder).endswith("REFUSED,L0001,2\n\nREFUSED,L0002\n\n")
    assert run("refused", "L0002").stderr.startswith("DONE_ALREADY:")
    assert not (folder / ".run" / "inflight" / "L0001").exists()


def test_drop_sends_a_batch_back_once_then_records_it_refused(run, folder):
    start(run, "L0001")
    r = run("drop", "L0001")
    assert r.returncode == 0 and r.stdout.startswith("DROPPED L0001:") and "back in the queue" in r.stdout
    assert replies(folder) == f"MODEL: {MODEL}\n\n"
    assert run("copy", "L0001").returncode == 0
    run.put("BATCH,L0001\n1,0,asking,specific_info\n")              # cut off, then dropped
    assert run("save", "L0001").returncode == 7
    r = run("drop", "L0001")
    assert r.returncode == 0 and replies(folder) == f"MODEL: {MODEL}\n\nREFUSED,L0001\n\n"
    assert run("copy", "L0001").stderr.startswith("DONE_ALREADY:")
    assert run("drop", "L0002").stderr.startswith("NOT_SENT:")


def test_a_drop_at_the_last_try_keeps_an_earlier_copy_instead_of_refusing(run, folder):
    start(run, "L0002")
    run.put(label_reply("L0002", 2))
    run("save", "L0002")                                         # counts off: one more try
    run("copy", "L0002")
    r = run("drop", "L0002")
    assert r.returncode == 0 and "REFUSED" not in replies(folder) and replies(folder).count("BATCH,L0002\n") == 1
    assert run("copy", "L0002").stderr.startswith("DONE_ALREADY:")


def test_release_frees_a_batch_without_using_up_a_try(run, folder):
    start(run, "L0002")
    for _ in range(2):
        assert run("release", "L0002").returncode == 0 and not (folder / ".run" / "inflight" / "L0002").exists()
        assert run("copy", "L0002").returncode == 0
    run.put(label_reply("L0002", 2))
    assert "back in the queue" in run("save", "L0002").stdout     # still its first try
    run("copy", "G0001")
    run("copy", "L0001")
    assert run("release", "--all").returncode == 0
    assert not list((folder / ".run" / "inflight").iterdir())
    assert run("release", "L0001").stderr.startswith("NOT_SENT:")


# status, largest, the self-test, --file

def test_status_counts_the_batches(run, folder):
    start(run, "L0001", "G0001")
    run.put(label_reply("L0001", 2))
    run("save", "L0001")
    run("refused", "L0002")
    lines = run("status").stdout.splitlines()
    assert lines[:3] == [f"MODEL: {MODEL}", "batches: 3 (1 generator, 2 label)",
                         "stored 1, refused 1, in flight 1 (G0001), left 0"]
    assert any(line.startswith("sent twice: 0") for line in lines) and any(line.startswith("time: ") for line in lines)


def test_largest_names_the_biggest_label_batch(run):
    r = run("largest")
    assert r.returncode == 0 and r.stdout == "L0002\n"


def test_the_self_test_checks_the_clipboard_both_ways(run, tmp_path):
    r = run("selftest-copy")
    assert r.returncode == 0 and run.held() == b"Reply with only the number you get from 4417 times 2, and nothing else."
    r = run("selftest-save")
    assert r.returncode == 5 and r.stderr.startswith("STILL_PROMPT:")
    for answer in ("8834", "**8834**\n"):
        run.put(answer)
        assert run("selftest-save").stdout.startswith("OK:"), answer
    run.put("Sure! What would you like me to multiply?")
    assert run("selftest-save").stderr.startswith("UNEXPECTED:")
    (tmp_path / "answer.txt").write_text("8834\n")
    assert run("selftest-save", "--file", str(tmp_path / "answer.txt")).stdout.startswith("OK:")


def test_save_reads_a_downloaded_reply_from_a_file(run, folder, tmp_path):
    start(run, "L0001")
    path = tmp_path / "reply-L0001.txt"
    path.write_text(label_reply("L0001", 2))
    r = run("save", "L0001", "--file", str(path))
    assert r.returncode == 0 and r.stdout.startswith("STORED L0001:")
    r = run("save", "L0002", "--file", str(tmp_path / "missing.txt"))
    assert r.returncode == 2 and r.stderr.startswith("NO_FILE:")


def test_help_lists_the_commands(run):
    r = run("help")
    assert r.returncode == 0 and all(word in r.stdout for word in
                                     ("model", "next", "copy", "save", "refused", "drop", "release", "status", "largest",
                                      "selftest-copy", "selftest-save"))
    assert run("no-such-command").returncode == 2
