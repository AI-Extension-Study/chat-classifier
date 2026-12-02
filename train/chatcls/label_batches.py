"""Label batches: the paste for the chatbot, and a strict reader for its reply.

taxonomy/label-batch-prompt.txt asks for a reply of the form BATCH,<id>, then one
n,work,intent,topic line per item, then END,<count>. read_rows is the reader with the row parser left
open, so that v3's n,main,commercial rows (chatcls.v3.labels) get the same BATCH, END and numbering
checks.
"""

import re
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from chatcls.items import Item, render_item
from chatcls.taxonomy import INTENTS, PROMPT_OPENINGS, TOPIC_CATEGORIES, WORK_CODES

# build_label_batch's default caps; the paste loop passes max_label_items and max_paste_chars from
# batching.json instead. The design doc first said about 40,000 characters. Raised so that a WildChat
# paste holds about 20 items; the dry run checks that the chatbot takes a paste this long whole.
MAX_LABEL_ITEMS = 40
MAX_PASTE_CHARS = 60_000

_NUMBER = re.compile("[0-9]+")    # not int() alone, which also takes "+1", "1_0" and non-ASCII digits
_BACKTICKS = re.compile("`+")
_ROW_FORM = "n,work,intent,topic"


def build_label_batch(batch_id: str, items: Sequence[Item], template: str, max_items: int = MAX_LABEL_ITEMS,
                      max_chars: int = MAX_PASTE_CHARS) -> tuple[str, list[str]]:
    """Return the paste and the ids of the items in it, in order.

    The first item always goes in, even when it alone is over max_chars, so one long chat cannot
    stall the queue. Then items go in, in order, while the whole paste stays within max_items and
    max_chars; the first item that does not fit ends the batch.
    """
    if not items:
        raise ValueError("a label batch needs at least one item")
    if "{{BATCH_ID}}" not in template or template.count("{{ITEMS}}") != 1:
        raise ValueError("the template needs {{BATCH_ID}} and exactly one {{ITEMS}}")
    # The batch id goes in first and the items last, so a chat that quotes a placeholder is pasted
    # as written. taxonomy/label-batch-smoke-test.txt was made the same way.
    head, tail = template.replace("{{BATCH_ID}}", batch_id).split("{{ITEMS}}")
    blocks = [render_item(1, items[0])]
    size = len(head) + len(blocks[0]) + len(tail)
    for item in items[1:]:
        if len(blocks) >= max_items:
            break
        block = render_item(len(blocks) + 1, item)
        if size + 2 + len(block) > max_chars:    # 2 for the blank line between items
            break
        blocks.append(block)
        size += 2 + len(block)
    return head + "\n\n".join(blocks) + tail, [item.item_id for item in items[:len(blocks)]]


@dataclass(frozen=True)
class LabelRow:
    n: int
    work: str      # "work" or "non_work"
    intent: str
    topic: str     # one of the 24 categories; taxonomy.GROUP_OF gives its group


@dataclass(frozen=True)
class LabelReply:
    batch_id: str | None
    rows: dict[int, Any]    # item number -> its row: a LabelRow here, a chatcls.v3.labels.Row in v3
    errors: list[str]
    fatal: str | None    # when set, rows is empty and nothing from the reply may be stored
    ended: bool = False  # an END, line came after the BATCH, line


def _lines(text: str) -> list[str]:
    # splitlines() takes CRLF and CR line ends; strip() drops the spaces around each line.
    return [line.strip() for line in text.splitlines()]


def _batch_line(lines: list[str]) -> int | None:
    return next((k for k, line in enumerate(lines) if line.startswith("BATCH,")), None)


def find_batch_id(text: str) -> str | None:
    """The id on the first BATCH,<id> line, or None if no line starts with BATCH,."""
    lines = _lines(text)
    k = _batch_line(lines)
    return None if k is None else lines[k][len("BATCH,"):].strip()


def parse_label_reply(text: str, expected_batch_id: str, n_items: int) -> LabelReply:
    """Read a reply of n,work,intent,topic rows with read_rows.

    Values match after trimming and lowercasing; anything else is an error for its line, never
    coerced.
    """
    return read_rows(text, expected_batch_id, n_items, _parse_row, _ROW_FORM)


def read_rows(text: str, expected_batch_id: str, n_items: int,
              parse_row: Callable[[str], tuple[Any | None, str | None]], row_form: str) -> LabelReply:
    """Read the rows between the first BATCH, line and the first END, line after it.

    parse_row(line) gives (row, None) for a valid row, whose .n is its item number, or (None, problem);
    row_form names the asked row in messages, as "n,work,intent,topic". The first valid row for an
    item wins. A fatal problem returns no rows at all: empty text, the prompt itself, no BATCH, line,
    another batch's reply, no row-shaped line at all, or numbering that cannot be trusted (a row
    numbered 0, rows that stop before the last item or run one past it). A line is row-shaped when it
    starts with a number and a comma, whether or not parse_row takes it, so a bad row still counts
    in the numbering checks.
    """
    if not text.strip():
        return LabelReply(None, {}, [], "the reply is empty")
    if text.lstrip().startswith(PROMPT_OPENINGS):
        return LabelReply(None, {}, [], "the clipboard holds the prompt, not the chatbot's reply")
    lines = _lines(text)
    start = _batch_line(lines)
    if start is None:
        return LabelReply(None, {}, [], "the reply has no line starting with BATCH,")
    batch_id = lines[start][len("BATCH,"):].strip()
    if batch_id != expected_batch_id:
        return LabelReply(batch_id, {}, [], f"the reply is for batch {batch_id}, not {expected_batch_id}")

    rows: dict[int, Any] = {}
    errors: list[str] = []
    numbered: dict[int, int] = {}            # item number of each row-shaped line, valid or not -> its first line
    other: tuple[int, str] | None = None     # the first line that is not row-shaped
    ended = False
    # line_no is the line's 1-based number in the text, so the user can find it in the reply.
    for line_no, line in enumerate(lines[start + 1:], start + 2):
        if line.startswith("END,"):
            ended = True
            count = line[len("END,"):].strip()
            if not _NUMBER.fullmatch(count):
                errors.append(f"line {line_no}: the END line has no item count: {line}")
            elif int(count) != n_items:
                errors.append(f"line {line_no}: {line}, but the batch has {n_items} items")
            break
        if not line or _BACKTICKS.fullmatch(line):
            continue
        item_no = _row_number(line)
        if item_no is None:
            other = other or (line_no, line)
        else:
            numbered.setdefault(item_no, line_no)
        row, problem = parse_row(line)
        if problem:
            errors.append(f"line {line_no}: {problem}: {line}")
        elif not 1 <= row.n <= n_items:
            errors.append(f"line {line_no}: item {row.n} is not in 1 to {n_items}: {line}")
        elif row.n in rows:
            errors.append(f"line {line_no}: duplicate {row.n}, the first row for it is kept: {line}")
        else:
            rows[row.n] = row
    if not ended:
        errors.append("no END, line after the BATCH, line, so the reply may have been cut off")

    fatal = _numbering_problem(numbered, other, ended, n_items, row_form)
    if fatal:
        return LabelReply(batch_id, {}, [], fatal, ended)
    missing = [n for n in range(1, n_items + 1) if n not in rows]
    if missing:
        errors.append("missing: " + ", ".join(str(n) for n in missing))
    return LabelReply(batch_id, rows, errors, None, ended)


def _numbering_problem(numbered: dict[int, int], other: tuple[int, str] | None, ended: bool,
                       n_items: int, row_form: str) -> str | None:
    """Why the rows' numbering cannot be trusted, or None.

    A shifted numbering puts each label after the shift on the wrong item, and the rows cannot show
    where the shift began. A row numbered 0 suggests numbering from 0; a row one past the end, an item
    labelled twice. Rows that stop before the last item suggest a skipped item, unless the reply has
    no END line: then it was more likely cut off, or split over several code blocks of which only the
    first was copied. A gap in the middle keeps the numbering (its items are reported missing), and a
    stray number further out is an error for its own line.
    """
    if 0 in numbered:
        return (f"line {numbered[0]} is numbered 0, but the items start at 1: the chatbot may have numbered them "
                "from 0, so a label may sit on the wrong item and no row can be trusted")
    if n_items + 1 in numbered:
        return (f"rows run past {n_items} (line {numbered[n_items + 1]} is numbered {n_items + 1}): the chatbot may "
                "have labelled an item twice and renumbered the rest, so no row can be trusted")
    if not numbered and other is not None:
        return (f"no line is a row of the form {row_form}, so the chatbot did not answer in the asked "
                f"format; the first line after the BATCH line is line {other[0]}: {other[1]}")
    if not numbered and ended:
        return "the reply has no rows between its BATCH and END lines"
    last = max((k for k in numbered if 1 <= k <= n_items), default=0)
    if last < n_items and not ended:
        return (f"rows stop at {last} of {n_items} and there is no END line, so the reply looks cut off or split "
                "over several code blocks; if it has several code blocks, copy the whole reply and ingest that")
    if last < n_items:
        return (f"rows stop at {last} of {n_items}: the chatbot may have skipped an item and renumbered the rest, "
                "so no row can be trusted")
    return None


def _row_number(line: str) -> int | None:
    """The item number of a row-shaped line ("<digits>,..."), whether or not the rest of it is valid."""
    first, comma, _ = line.partition(",")
    return int(first.strip()) if comma and _NUMBER.fullmatch(first.strip()) else None


def _parse_row(line: str) -> tuple[LabelRow | None, str | None]:
    fields = [field.strip() for field in line.split(",")]
    if len(fields) != 4:
        return None, f"expected {_ROW_FORM}"
    n, work, intent, topic = fields
    problems = []
    if not _NUMBER.fullmatch(n):
        problems.append(f"item number {n!r} is not a number")
    if work not in WORK_CODES:
        problems.append(f"work {work!r} is not 1 or 0")
    if intent.lower() not in INTENTS:
        problems.append(f"unknown intent {intent!r}")
    if topic.lower() not in TOPIC_CATEGORIES:
        problems.append(f"unknown topic {topic!r}")
    if problems:
        return None, "; ".join(problems)
    return LabelRow(int(n), WORK_CODES[work], intent.lower(), topic.lower()), None
