"""Items to label, their JSONL files, and how a batch shows them to the labeller.

An item is a chat that ends on the user message to label (the target); the turns before it are
context. render_item writes the format of taxonomy/label-batch-smoke-test.txt.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

MAX_CONTEXT_TURNS = 10
# The paper cuts every turn at 5,000 characters. Assistant turns are cut at 1,500 so that a paste
# holds more items (design doc, Labeller).
USER_CUT = 5000
ASSISTANT_CUT = 1500

# Any run of three or more "<" in a chat, so that no chat text can open or close an item.
_MARKER_RUN = re.compile("<{3,}")


@dataclass(frozen=True)
class Turn:
    role: str    # "user" or "assistant"
    text: str


@dataclass(frozen=True)
class Item:
    item_id: str
    source: str
    platform: str
    turns: tuple[Turn, ...]
    intended: dict | None = None    # the need a synthetic chat was written for; never shown to the labeller
    meta: dict | None = None


def item_to_dict(item: Item) -> dict:
    return {"item_id": item.item_id, "source": item.source, "platform": item.platform,
            "turns": [{"role": turn.role, "text": turn.text} for turn in item.turns],
            "intended": item.intended, "meta": item.meta}


def item_from_dict(d: dict) -> Item:
    return Item(d["item_id"], d["source"], d["platform"],
                tuple(Turn(turn["role"], turn["text"]) for turn in d["turns"]),
                d.get("intended"), d.get("meta"))


def write_items(path: Path, items: Iterable[Item]) -> None:
    """Write one JSON object per line, UTF-8. json.dumps escapes newlines, so an item never spans lines."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for item in items:
            f.write(json.dumps(item_to_dict(item), ensure_ascii=False) + "\n")


def read_items(path: Path) -> list[Item]:
    return items_from_text(Path(path).read_text(encoding="utf-8"))


def items_from_text(text: str) -> list[Item]:
    """The items of a JSONL text as write_items writes it."""
    # Split on "\n" only: str.splitlines() also splits on U+2028, U+0085 and other characters that
    # ensure_ascii=False leaves unescaped inside a chat's text.
    return [item_from_dict(json.loads(line)) for line in text.split("\n") if line]


def render_item(n: int, item: Item) -> str:
    """The item as <<<ITEM n>>>, one "[role]: text" line per turn, then <<<END n>>>, with no final newline.

    Shows the target and at most MAX_CONTEXT_TURNS turns before it. Raises ValueError unless the last
    turn is a user turn, since the labeller is told to classify the last user message.
    """
    if not item.turns or item.turns[-1].role != "user":
        raise ValueError(f"item {item.item_id}: the last turn must be the user message to label")
    lines = [f"<<<ITEM {n}>>>"]
    lines += [f"[{turn.role}]: {_shown_text(turn)}" for turn in item.turns[-(MAX_CONTEXT_TURNS + 1):]]
    lines.append(f"<<<END {n}>>>")
    return "\n".join(lines)


def _shown_text(turn: Turn) -> str:
    cut = USER_CUT if turn.role == "user" else ASSISTANT_CUT
    text = turn.text if len(turn.text) <= cut else turn.text[:cut] + " (truncated)"
    # Collapse whole runs: a single replace("<<<", "<<") turns "<<<<END 1>>>" into a working "<<<END 1>>>".
    return _MARKER_RUN.sub("<<", text)
