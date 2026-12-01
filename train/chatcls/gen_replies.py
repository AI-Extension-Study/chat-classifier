"""Generator replies: the chats the chatbot wrote for a generator batch, read strictly, and the items
they become.

The generator templates ask for BATCH,<id>; then, for each cell and platform, a block from
<<<CHAT <cell> <platform>>>> to <<<END <cell> <platform>>>> of [user]: and [assistant]: turns, or a
line SKIP <cell> <platform>; then END,<number of CHAT blocks>.
"""

import re
from dataclasses import dataclass, replace
from typing import Sequence

from chatcls.cells import Cell
from chatcls.items import Item, Turn
from chatcls.label_batches import find_batch_id
from chatcls.taxonomy import PLATFORMS, PROMPT_OPENINGS

# A cell id or platform in a marker. Both are lowercased before use, as label values are.
_NAME = r"([^\s<>]+)"
_CHAT = re.compile(rf"<<<CHAT\s+{_NAME}\s+{_NAME}\s*>>>")
_END = re.compile(rf"<<<END\s+{_NAME}\s+{_NAME}\s*>>>")
_SKIP = re.compile(rf"SKIP\s+{_NAME}\s+{_NAME}")
# A turn starts at a line start with [user]: or [assistant]:, then a space or the end of the line.
_TURN = re.compile(r"\[(user|assistant)\]:(?=\s|$)", re.IGNORECASE)
_NUMBER = re.compile("[0-9]+")    # not int() alone, which also takes "+1", "1_0" and non-ASCII digits
_BACKTICKS = re.compile("`+")
_NO_END = "no END, line after the BATCH, line, so the reply may have been cut off"
CLOSING_DROPPED = "its closing [assistant] turn was dropped, since a conversation ends with the user's last message"


@dataclass(frozen=True)
class GenChat:
    cell_id: str
    platform: str
    turns: tuple[Turn, ...]


@dataclass(frozen=True)
class GenReply:
    batch_id: str | None
    chats: list[GenChat]            # the accepted cells' chats: cells in batch order, each in PLATFORMS order
    skips: list[tuple[str, str]]    # (cell_id, platform) of the accepted cells' SKIP lines, in the same order
    incomplete_cells: list[str]     # the cells not accepted, in batch order; none of their chats is in chats
    errors: list[str]
    warnings: list[str]             # lengths off the cell's; they never reject anything
    fatal: str | None               # when set, everything else is empty and nothing may be stored
    ended: bool = False             # an END, line came after the BATCH, line


@dataclass(frozen=True)
class _Version:
    line_no: int                # the CHAT or SKIP line's 1-based number in the text
    cell_id: str
    platform: str
    chat: GenChat | None        # None for a SKIP line and for an invalid block
    problem: str | None         # why the block is not a valid version
    note: str | None = None     # a warning about a valid version, such as a dropped closing [assistant] turn


def parse_gen_reply(text: str, expected_batch_id: str, cells: Sequence[Cell]) -> GenReply:
    """Read the versions between the first BATCH, line and the first END, line after it.

    A cell is accepted only when each of the four platforms has exactly one version, a valid CHAT
    block or a SKIP line; otherwise it is listed in incomplete_cells and none of its chats is
    returned. Order is not enforced, since every block names its cell and platform. A block is valid
    when its END marker names its own cell and platform, nothing but blank lines comes before its
    first turn, every turn has text, and it starts with a [user] turn. It must end with the user's last
    message: closing [assistant] turns are dropped, with a warning, and the version is kept. Inside a block, only
    END,<digits> or a CHAT or SKIP line naming a cell of the batch and a known platform ends it early;
    other lines are chat text. A turn outside any block, or the most recent version's END marker
    coming again after lines outside any block, makes that version invalid, since its block may have
    been closed early. A wrong END count, a missing END line, other stray text and a version naming a
    cell outside the batch or an unknown platform are errors, not fatal: the complete cells of a
    cut-off reply are good data. A fatal problem (empty text, the prompt itself, no BATCH, line,
    another batch's reply) returns nothing.
    """
    if not text.strip():
        return _fatal(None, "the reply is empty")
    if text.lstrip().startswith(PROMPT_OPENINGS):
        return _fatal(None, "the clipboard holds the prompt, not the chatbot's reply")
    batch_id = find_batch_id(text)
    if batch_id is None:
        return _fatal(None, "the reply has no line starting with BATCH,")
    if batch_id != expected_batch_id:
        return _fatal(batch_id, f"the reply is for batch {batch_id}, not {expected_batch_id}")
    ids = [cell.cell_id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a cell appears twice among the batch's cells: {', '.join(ids)}")

    known = set(ids)
    lines = text.splitlines()
    # The line find_batch_id read the id from: the first one that starts with BATCH, once stripped.
    start = next(k for k, line in enumerate(lines) if line.strip().startswith("BATCH,"))
    versions, line_errors, ended = _read(lines, start, known)

    found: dict[tuple[str, str], list[_Version]] = {}
    for version in versions:
        where, name = version.line_no, f"{version.cell_id} {version.platform}"
        if version.cell_id not in known:
            line_errors.append((where, f"{name}: {version.cell_id} is not a cell of this batch"))
        elif version.platform not in PLATFORMS:
            line_errors.append((where, f"{name}: {version.platform} is not one of {', '.join(PLATFORMS)}"))
        else:
            if version.problem:
                line_errors.append((where, f"{name}: {version.problem}"))
            found.setdefault((version.cell_id, version.platform), []).append(version)
    errors = [f"line {line_no}: {message}" for line_no, message in sorted(line_errors, key=lambda e: e[0])]
    if not ended:
        errors.append(_NO_END)

    chats, skips, incomplete, warnings = [], [], [], []
    for cell in cells:
        own = {platform: found.get((cell.cell_id, platform), []) for platform in PLATFORMS}
        missing = [platform for platform, given in own.items() if not given]
        if missing:
            errors.append(f"{cell.cell_id}: no version for {', '.join(missing)}")
        for platform, given in own.items():
            if len(given) > 1:
                lines_given = ", ".join(str(version.line_no) for version in given)
                errors.append(f"{cell.cell_id} {platform}: given {len(given)} times, on lines {lines_given}")
        if not all(len(given) == 1 and given[0].problem is None for given in own.values()):
            incomplete.append(cell.cell_id)
            continue
        for platform, (version,) in own.items():
            if version.chat is None:
                skips.append((cell.cell_id, platform))
            else:
                chats.append(version.chat)
                if version.note:
                    warnings.append(f"{cell.cell_id} {platform}: {version.note}")
                warnings += _length_warnings(version.chat, cell.messages[platform])
    return GenReply(batch_id, chats, skips, incomplete, errors, warnings, None, ended)


def _fatal(batch_id: str | None, why: str) -> GenReply:
    return GenReply(batch_id, [], [], [], [], [], why)


def _read(lines: list[str], start: int, cells: set[str]) -> tuple[list[_Version], list[tuple[int, str]], bool]:
    """The versions after lines[start], up to the first END, line; the errors of lines that belong
    to no version, as (line number, message); and whether an END, line was found. cells holds the
    batch's cell ids.

    Inside a block, three kinds of line end it early, as a block without its closing marker:
    END,<digits>, which also ends the reply, and a CHAT or SKIP line that names a cell of the batch
    and a known platform. Any other line is chat text, so a pasted "END,2024-01-31,shipped" or a
    user's "SKIP that part" stays in its turn.

    Outside a block, blank lines and lines of backticks are passed over, and an END marker that closes
    no block is an error. Any other line that is not a CHAT, SKIP or END, line is a loose line, also
    an error. If a loose line is a turn, or if the most recent version's own END marker comes again
    after loose lines, that version is invalid too: its block may have been closed early, with the
    rest of it outside. Prose such as "Cell 2:", and an END marker repeated right after its block,
    invalidate nothing.
    """
    versions: list[_Version] = []
    errors: list[tuple[int, str]] = []
    n_blocks = 0
    block: tuple[int, str, str, list[str]] | None = None    # the open block: line_no, cell, platform, its lines
    # len(versions) when the last loose line was read (blank and backtick-only lines and END markers
    # that close no block are not loose): while it still equals len(versions), a loose line has come
    # since the most recent version.
    loose_at = -1

    def unclosed(block: tuple[int, str, str, list[str]]) -> _Version:
        line_no, cell, platform, _ = block
        return _Version(line_no, cell, platform, None, f"no <<<END {cell} {platform}>>> line closes it")

    def spoil(why: str) -> None:
        """Make the most recent version invalid, unless it already is."""
        if versions and versions[-1].problem is None:
            versions[-1] = replace(versions[-1], chat=None, problem=why)

    # line_no is the line's 1-based number in the text, so the user can find it in the reply.
    for line_no, line in enumerate(lines[start + 1:], start + 2):
        stripped = line.strip()
        chat, end, skip = _CHAT.fullmatch(stripped), _END.fullmatch(stripped), _SKIP.fullmatch(stripped)
        last = stripped.startswith("END,")
        if block is not None:
            # Inside a chat, only a line that cannot be chat text ends it; the rest is read as text below.
            last = last and bool(_NUMBER.fullmatch(stripped[len("END,"):].strip()))
            chat = chat if _names_a_version(chat, cells) else None
            skip = skip if _names_a_version(skip, cells) else None
        if block is not None and (chat or skip or last):
            versions.append(unclosed(block))
            block = None
        if last:
            count = stripped[len("END,"):].strip()
            if not _NUMBER.fullmatch(count):
                errors.append((line_no, f"the END line has no conversation count: {stripped}"))
            elif int(count) != n_blocks:
                errors.append((line_no, f"{stripped}, but the reply has {n_blocks} conversations"))
            return versions, errors, True
        if chat:
            n_blocks += 1
            block = (line_no, chat.group(1).lower(), chat.group(2).lower(), [])
        elif end:
            closes = (end.group(1).lower(), end.group(2).lower())
            if block is None:
                if loose_at == len(versions) and versions and closes == (versions[-1].cell_id, versions[-1].platform):
                    spoil(f"{stripped} comes again on line {line_no}, after lines outside any block")
                errors.append((line_no, f"{stripped} closes no conversation"))
                continue
            opened, cell, platform, body = block
            block = None
            if closes != (cell, platform):
                versions.append(_Version(opened, cell, platform, None, f"it is closed by {stripped}"))
                continue
            turns, problem, dropped = _turns(body)
            chat_found = None if problem else GenChat(cell, platform, turns)
            versions.append(_Version(opened, cell, platform, chat_found, problem, CLOSING_DROPPED if dropped and not problem else None))
        elif skip:
            versions.append(_Version(line_no, skip.group(1).lower(), skip.group(2).lower(), None, None))
        elif block is not None:
            block[3].append(line)
        elif stripped and not _BACKTICKS.fullmatch(stripped):
            errors.append((line_no, f"text outside a conversation: {stripped}"))
            if _TURN.match(stripped):
                spoil(f"a turn outside any block follows it on line {line_no}")
            loose_at = len(versions)
    if block is not None:
        versions.append(unclosed(block))
    return versions, errors, False


def _names_a_version(marker: re.Match | None, cells: set[str]) -> bool:
    """Whether a CHAT or SKIP line names a cell of the batch and a known platform."""
    return marker is not None and marker.group(1).lower() in cells and marker.group(2).lower() in PLATFORMS


def _turns(lines: list[str]) -> tuple[tuple[Turn, ...], str | None, bool]:
    """A block's turns, what makes it an invalid version, if anything, and whether closing [assistant] turns were
    dropped. A conversation ends with the user's last message, the one a label is for; a chatbot that answers it
    anyway (DeepSeek often does) loses that answer, and the user's messages stay as written.

    A turn runs from its [user]: or [assistant]: line to the next one. Its text keeps its inner lines
    as written, so pasted code keeps its indentation, and is stripped at both ends.
    """
    roles: list[str] = []
    texts: list[list[str]] = []
    for line in lines:
        marker = _TURN.match(line.lstrip())
        if marker:
            roles.append(marker.group(1).lower())
            texts.append([line.lstrip()[marker.end():]])
        elif texts:
            texts[-1].append(line)
        elif line.strip():
            return (), f"text before its first turn: {line.strip()}", False
    turns = tuple(Turn(role, "\n".join(text).strip()) for role, text in zip(roles, texts))
    if not turns:
        return (), "it has no turns", False
    if turns[0].role != "user":
        return turns, "it starts with an [assistant] turn, not a [user] turn", False
    # Closing [assistant] turns go first, empty ones too: some replies end every chat with a bare "[assistant]:".
    dropped = False
    while turns[-1].role != "user":     # ends, since the first turn is a [user] turn
        turns, dropped = turns[:-1], True
    empty = [k for k, turn in enumerate(turns, 1) if not turn.text]
    if empty:
        return turns, f"turn {empty[0]} has no text", False
    return turns, None, dropped


def _length_warnings(chat: GenChat, wanted: tuple[int, int]) -> list[str]:
    n_wanted, words_wanted = wanted
    users = [turn.text for turn in chat.turns if turn.role == "user"]
    found = []
    if len(users) != n_wanted:
        found.append(f"{chat.cell_id} {chat.platform}: {len(users)} user messages, the cell asks for {n_wanted}")
    mean = sum(len(text.split()) for text in users) / len(users)
    if not words_wanted / 2 <= mean <= 2 * words_wanted:
        found.append(f"{chat.cell_id} {chat.platform}: user messages average {mean:.1f} words, "
                     f"the cell asks for about {words_wanted}")
    return found


def chats_to_items(chats: Sequence[GenChat], cells: Sequence[Cell]) -> list[Item]:
    """One item per chat: id syn-<cell_id>-<platform>, source synthetic, and the cell's purpose, intent
    and category as intended, never shown to the labeller. Raises ValueError for a chat whose cell is
    not among cells."""
    by_id = {cell.cell_id: cell for cell in cells}
    items = []
    for chat in chats:
        if chat.cell_id not in by_id:
            raise ValueError(f"chat {chat.cell_id} {chat.platform}: {chat.cell_id} is not among the cells given")
        need = by_id[chat.cell_id].need
        items.append(Item(f"syn-{chat.cell_id}-{chat.platform}", "synthetic", chat.platform, chat.turns,
                          {"purpose": need.purpose, "intent": need.intent, "category": need.category}))
    return items


def cell_id_of(item: Item) -> str | None:
    """The cell a synthetic item was written for, read back from the id chats_to_items gives it,
    syn-<cell_id>-<platform>; None for any other item."""
    prefix, suffix = "syn-", f"-{item.platform}"
    if item.source != "synthetic" or not (item.item_id.startswith(prefix) and item.item_id.endswith(suffix)):
        return None
    return item.item_id[len(prefix):-len(suffix)] or None
