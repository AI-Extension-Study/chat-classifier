"""v3's model input: what the three candidates read of an item, at most MAX_TOKENS tokens (design: Models and the
bake-off).

An item gives three segments (segments): T, the target, its last turn, which must be a user turn; U, the last user
turn before it, or ""; A, the turn right before the target when that is an assistant turn, or "". Each is the text the
voters saw (items._shown_text) and is tokenized without special tokens. Then, with lengths in tokens:

    T' = T                          when len(T) <= TARGET_HEAD + TARGET_TAIL (108)
       = T[:72] + T[-36:]           otherwise
    r  = 156 - len(T')              160 less [CLS] and three [SEP]
    a0 = min(len(A), r // 2);  u = min(len(U), r - a0);  a = min(len(A), r - u)
    U' = U[:u], its start;  A' = A[len(A) - a:], its end

    input_ids       [CLS] T' [SEP] U' [SEP] A' [SEP]
    token_type_ids  0 through the first [SEP], 1 after
    attention_mask  1 for every id; a batch pads with [PAD] under 0

So the context gets what the target leaves, split evenly between U and A, and either one's unused share goes to the
other. Encoded.cut says that a segment lost tokens to this rule. The turns before U are not read at all, and do not
count as cut; neither do the characters _shown_text cut before tokenizing, since the voters never saw them either.

Port notes, each a way a port can look right and read other ids:

- The special ids are the vocabulary's own [CLS], [SEP] and [PAD] (Encoder.special, also in the file's header), not a
  post-processor's: potion-base-8M's post-processor writes [CLS] and [SEP] as 101 and 102, while its own are 2 and 3.
- Segments are tokenized with special tokens off, and with any truncation or padding that tokenizer.json switches on
  turned off, since either would cut or pad each segment on its own before the rule above. Added tokens a user types
  ("[SEP]") still match, as in v1 (features.py).
- _shown_text cuts by code points, appends " (truncated)" to a cut turn, and collapses a run of three or more "<" to
  "<<". The tail of A is the end of the 1,500 characters the voters saw, " (truncated)" included.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from tokenizers import Tokenizer

from chatcls.items import Item, _shown_text

MAX_TOKENS = 160
TARGET_HEAD = 72
TARGET_TAIL = 36
# The special tokens the input uses, by their names in the header's "special".
_SPECIAL_TOKENS = {"cls": "[CLS]", "sep": "[SEP]", "pad": "[PAD]"}
_FRAME = 4          # [CLS] and three [SEP]


@dataclass(frozen=True)
class Segments:
    target: str
    previous_user: str
    assistant_tail: str     # the whole reply as the voters saw it; the encoder keeps its end


@dataclass(frozen=True)
class Encoded:
    input_ids: tuple[int, ...]
    token_type_ids: tuple[int, ...]
    attention_mask: tuple[int, ...]
    cut: bool               # a segment lost tokens to the 160-token rule


def segments(item: Item) -> Segments:
    """T, U and A of item, each as items._shown_text shows it. Raises ValueError unless the last turn is a user turn,
    the message classified."""
    turns = item.turns
    if not turns or turns[-1].role != "user":
        raise ValueError(f"item {item.item_id}: the last turn must be the user message to classify")
    previous_user = next((_shown_text(turn) for turn in reversed(turns[:-1]) if turn.role == "user"), "")
    reply = _shown_text(turns[-2]) if len(turns) > 1 and turns[-2].role == "assistant" else ""
    return Segments(_shown_text(turns[-1]), previous_user, reply)


class Encoder:
    """An item as model input, with a base's tokenizer (tokenizer.json's text). .special holds the ids of [CLS], [SEP]
    and [PAD] in its vocabulary."""

    def __init__(self, tokenizer_json: str):
        self._tokenizer = Tokenizer.from_str(tokenizer_json)
        self._tokenizer.no_truncation()
        self._tokenizer.no_padding()
        self.special = {}
        for name, token in _SPECIAL_TOKENS.items():
            token_id = self._tokenizer.token_to_id(token)
            if token_id is None:
                raise ValueError(f"the tokenizer has no {token} token, which the model input needs")
            self.special[name] = token_id

    def _ids(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def encode(self, item: Item) -> Encoded:
        """item's ids, token types and mask, by the rule in the module's docstring: at most MAX_TOKENS ids."""
        parts = segments(item)
        target, user, reply = (self._ids(text) for text in (parts.target, parts.previous_user, parts.assistant_tail))
        kept = target if len(target) <= TARGET_HEAD + TARGET_TAIL else target[:TARGET_HEAD] + target[-TARGET_TAIL:]
        room = MAX_TOKENS - _FRAME - len(kept)
        a0 = min(len(reply), room // 2)
        u = min(len(user), room - a0)
        a = min(len(reply), room - u)
        cls, sep = self.special["cls"], self.special["sep"]
        first = [cls, *kept, sep]
        rest = [*user[:u], sep, *reply[len(reply) - a:], sep]
        return Encoded(tuple(first + rest), (0,) * len(first) + (1,) * len(rest), (1,) * (len(first) + len(rest)),
                       len(kept) < len(target) or u < len(user) or a < len(reply))

    def batch(self, items: Sequence[Item], pad_to: int | None = None) -> dict[str, np.ndarray]:
        """The items' inputs as int64 arrays [len(items), width], by the model's input names: input_ids,
        attention_mask, token_type_ids. Each row is encode's, then [PAD] with mask 0 and token type 0 up to width:
        the longest row's length, or pad_to, which must hold every row."""
        encoded = [self.encode(item) for item in items]
        longest = max((len(row.input_ids) for row in encoded), default=0)
        if pad_to is not None and (type(pad_to) is not int or pad_to < longest):
            raise ValueError(f"pad_to {pad_to!r}: the batch's longest input is {longest} tokens")
        width = longest if pad_to is None else pad_to
        out = {"input_ids": np.full((len(encoded), width), self.special["pad"], dtype=np.int64),
               "attention_mask": np.zeros((len(encoded), width), dtype=np.int64),
               "token_type_ids": np.zeros((len(encoded), width), dtype=np.int64)}
        for row, values in enumerate(encoded):
            n = len(values.input_ids)
            out["input_ids"][row, :n] = values.input_ids
            out["attention_mask"][row, :n] = values.attention_mask
            out["token_type_ids"][row, :n] = values.token_type_ids
        return out
