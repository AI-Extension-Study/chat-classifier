"""An item as one feature vector, from a base's 8-bit vectors.

The features are the pooled target message (d values), the pooled context (d values), then the
scalars in SCALARS order. raw_features reads only what the labeller saw (items.render_item): the
target and the up to MAX_CONTEXT_TURNS turns before it, each cut by _shown_text. The scalars are not
standardized here; the model file does that with the training rows' means and deviations.

This is the reference the TypeScript port must match. The vectors are int8 with one float32 scale per
row, and everything after them is float64: an int8 times a float32 is exact in a float64, and
JavaScript's numbers are float64.

Port notes, each a way a port can look right and compute other features:

- Never add special tokens. The potion bases' post-processor adds [CLS] and [SEP] to every text as ids
  101 and 102, which are the rows of "×" and "ß" in their vocab.
- [UNK] rows are pooled like any other row (Embedder.pool).
- Added tokens that a user types are matched even with special tokens off: in potion-base-8M, "a [CLS] b"
  is ids 43, 2, 44, where 2 is [CLS]'s own row.
- The tokenizer is BERT-style WordPiece, but embed.load_base_dir checks only model.type, so the port
  takes the normalizer, the pre-tokenizer and the rest from tokenizer.json, not from BERT's defaults.
- items._shown_text cuts a turn by code points, not UTF-16 units (JavaScript's string length), appends
  " (truncated)" to a cut turn, and collapses any run of three or more "<" to "<<". The cut is common:
  in real-train, 453 of 3,000 items have a cut context turn and 84 targets are over 5,000 characters.
- log_position counts the user turns before the target inside the MAX_CONTEXT_TURNS window, not in the
  whole chat (raw_features).
"""

import numpy as np
from tokenizers import Tokenizer

from chatcls.items import MAX_CONTEXT_TURNS, Item, _shown_text

SCALARS = ("log_words", "log_position")


def quantize(vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """vectors [V, d] as int8 q [V, d] and float32 scales [V]. Per row, scale = max|row| / 127 and
    q = round(row / scale), clipped to +-127. A zero row gets scale 1."""
    scale = (np.abs(vectors).max(axis=1).astype(np.float64) / 127).astype(np.float32)
    scale[scale == 0] = 1
    # Divide by the float32 scale that is kept, in float64, so q * scale is within half a step of the row.
    q = np.rint(vectors.astype(np.float64) / scale.astype(np.float64)[:, None])
    return np.clip(q, -127, 127).astype(np.int8), scale


def dequantize(q: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """The float64 rows q * scale, for int8 q [n, d] and float32 scales [n]."""
    return q.astype(np.float64) * scale.astype(np.float64)[:, None]


class Embedder:
    """Pools texts into one vector with a base's tokenizer and its quantized vectors. Token id i reads
    row i."""

    def __init__(self, tokenizer_json: str, q: np.ndarray, scale: np.ndarray):
        if q.dtype != np.int8 or q.ndim != 2 or scale.dtype != np.float32 or scale.shape != (len(q),):
            raise ValueError(f"the vectors are {q.dtype} {q.shape} with {scale.dtype} {scale.shape} scales, "
                             "not int8 [vocab, dims] with float32 [vocab]")
        self._tokenizer = Tokenizer.from_str(tokenizer_json)
        # Token ids are row numbers: with any other ids, a pool would read a wrong row and raise nothing.
        ids = sorted(self._tokenizer.get_vocab(with_added_tokens=True).values())
        if ids != list(range(len(q))):
            raise ValueError(f"the tokenizer's {len(ids)} token ids are not the rows 0 to {len(q) - 1} of the vectors")
        self.q, self.scale = q, scale

    def ids(self, text: str) -> list[int]:
        # No special tokens: see the port notes above.
        return self._tokenizer.encode(text, add_special_tokens=False).ids

    def pool(self, texts: list[str]) -> np.ndarray:
        """The mean of the rows of every token of every text, L2-normalized: float64 [d]. The zero vector
        when there are no tokens, or when their rows sum to zero. An unknown word's [UNK] row counts like
        any other: potion-base-8M's is not zero (norm 16.3, against a median row norm of 97.3)."""
        ids = [i for text in texts for i in self.ids(text)]
        if not ids:
            return np.zeros(self.q.shape[1])
        mean = dequantize(self.q[ids], self.scale[ids]).mean(axis=0)
        norm = np.linalg.norm(mean)
        return mean / norm if norm > 0 else np.zeros_like(mean)


def raw_features(item: Item, embedder: Embedder) -> np.ndarray:
    """item's features, [2d + 2]: the pooled target, the pooled context, log1p of the target's word
    count and log1p of the number of user turns before it.

    Words and user turns are counted as the labeller saw them too: words on the cut target, and user
    turns in the context window. WildChat items hold at most MAX_CONTEXT_TURNS turns before the target
    (wildchat.sample_items), so a count over a longer chat would fall outside the training range.

    Raises ValueError unless the last turn is a user turn, which is the message classified.
    """
    if not item.turns or item.turns[-1].role != "user":
        raise ValueError(f"item {item.item_id}: the last turn must be the user message to classify")
    window = item.turns[-(MAX_CONTEXT_TURNS + 1):]
    target = _shown_text(window[-1])
    context = [_shown_text(turn) for turn in window[:-1]]
    # str.split() splits on Python's whitespace, which is not JavaScript's \s: \x1c to \x1f and \x85
    # split here, U+FEFF does not.
    words = len(target.split())
    users_before = sum(turn.role == "user" for turn in window[:-1])
    return np.concatenate([embedder.pool([target]), embedder.pool(context), np.log1p([words, users_before])])


def featurize(items: list[Item], embedder: Embedder) -> np.ndarray:
    """raw_features of each item, one row per item: [n, 2d + 2]."""
    return np.stack([raw_features(item, embedder) for item in items])
