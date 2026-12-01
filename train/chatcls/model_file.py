"""The model file, format 1: the base's tokenizer and 8-bit vectors, the scalars' standardization and one
multinomial logistic regression per classifier, in one binary file.

Training writes it (write_model), evaluation reads it (read_model), and the TypeScript package will read the
same bytes, so this module is the reference for both:

    bytes 0 to 7     MAGIC
    bytes 8 to 11    n, the header's length in bytes with its padding, uint32 little-endian
    the next n       the header: UTF-8 JSON, then 0 to 7 spaces, so that the payload starts at a multiple of 8
    then             the payload:
                       int8 vectors [vocab_size, dims], row-major, row i for token id i
                       float32 scales [vocab_size]
                       per classifier, in header order: float32 W [k, 2 dims + 2], row-major, then float32 b [k]
    the last 32      the trailer: the SHA-256 digest of every byte before it

Every float32 is little-endian. The float32 sections start at multiples of 4 when vocab_size * dims is a
multiple of 4, as it is for the potion bases (vocab_size 29,528), so a reader can view them in place. The reader
checks the trailer before it reads the header, so a change to any byte of the header or the payload is refused.

The header's keys: format (1), classifier_version, base (the base's name), dims, vocab_size, scalars (their
order at the end of the features), scalar_mean, scalar_std, context (max_turns, user_cut and assistant_cut, the
window and cuts raw_features uses), classifiers (each one's name and labels, in payload order; labels[i] is
row i of W) and tokenizer (tokenizer.json's text, as one string).

Row i of the int8 vectors q dequantizes as q[i] * scale[i] in float64, with scale the float32 scales
(features.dequantize). features.Embedder.pool averages those rows into the pooled target and context;
features.py's port notes list what a port must match there.

An item's features x are raw_features with each scalar standardized as (x - mean) / std. The header's
scalar_std is the training std with 1 where that is 0, so a reader divides by it as stored. A classifier's
probabilities are softmax(W @ x + b), and its label is the most probable, the first one on a tie. Everything
after the stored values runs in float64, which holds every int8 and float32 exactly.
"""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from chatcls.features import SCALARS, Embedder, raw_features
from chatcls.items import ASSISTANT_CUT, MAX_CONTEXT_TURNS, USER_CUT, Item
from chatcls.taxonomy import INTENTS, TOPIC_GROUPS

MAGIC = b"CHATCLS\x01"
FORMAT = 1
# The classifiers a format 1 file holds, in file order, each with its labels in the order of W's rows.
CLASSIFIERS = {"intent": INTENTS, "topic_group": TOPIC_GROUPS}
# The context raw_features reads. A file trained on another context would get other features from this code.
CONTEXT = {"max_turns": MAX_CONTEXT_TURNS, "user_cut": USER_CUT, "assistant_cut": ASSISTANT_CUT}
_KEYS = {"format", "classifier_version", "base", "dims", "vocab_size", "scalars", "scalar_mean", "scalar_std",
         "context", "classifiers", "tokenizer"}
_HEADER_START = len(MAGIC) + 4
_ALIGN = 8              # the payload's offset from the file's start is a multiple of this
_TRAILER = 32           # a SHA-256 digest
_F32 = np.dtype("<f4")


class ModelFile:
    """A model file as read: its header, the sha256 and size of the bytes read, an item's features, and each
    classifier's prediction."""

    def __init__(self, header: dict, embedder: Embedder, mean: np.ndarray, std: np.ndarray, heads: dict, sha256: str,
                 size: int):
        self.header, self.sha256, self.size = header, sha256, size
        self._embedder, self._mean, self._std, self._heads = embedder, mean, std, heads

    def features(self, item: Item) -> np.ndarray:
        """raw_features of item with the scalars standardized: float64 [2d + 2]."""
        x = raw_features(item, self._embedder)
        x[-len(SCALARS):] = (x[-len(SCALARS):] - self._mean) / self._std
        return x

    def predict(self, item: Item) -> dict[str, tuple[str, np.ndarray]]:
        """Each classifier's label and softmax probabilities [k] for item, in header order."""
        x = self.features(item)
        out = {}
        for name, (labels, W, b) in self._heads.items():
            z = W @ x + b
            p = np.exp(z - z.max())
            p /= p.sum()
            out[name] = (labels[int(np.argmax(p))], p)
        return out

    def predict_many(self, items: list[Item]) -> dict[str, list[str]]:
        """Each classifier's labels for items, in order. Item by item, so each label is predict's."""
        out = {name: [] for name in self._heads}
        for item in items:
            for name, (label, _) in self.predict(item).items():
                out[name].append(label)
        return out


def write_model(path: Path, *, version: int, base_name: str, tokenizer_json: str, q: np.ndarray, scale: np.ndarray,
                scalar_mean: np.ndarray, scalar_std: np.ndarray,
                heads: dict[str, tuple[list[str], np.ndarray, np.ndarray]]) -> Path:
    """Write the model file to path, creating its folder, and return path.

    heads maps each classifier to its labels, W [k, 2d + 2] and b [k], with W's rows in the labels' order;
    the file stores W and b as float32. heads must be the classifiers of CLASSIFIERS with their labels in that
    order; the file lists them in that order whatever the dict's. scalar_mean and scalar_std are the training
    rows' mean and std of each scalar.

    Raises ValueError, before writing anything, when the vectors do not fit the tokenizer, or for what would
    give wrong or NaN predictions without an error: other classifiers or label orders, a shape off, a value
    that is not finite, a scale at or below zero, a std below zero.
    """
    path = Path(path)
    Embedder(tokenizer_json, q, scale)           # refuses vectors whose rows are not the tokenizer's ids
    if set(heads) != set(CLASSIFIERS):
        raise ValueError(f"{path}: the classifiers are {', '.join(heads)}; a format 1 file holds "
                         f"{', '.join(CLASSIFIERS)}")
    ordered = {name: (list(heads[name][0]), np.asarray(heads[name][1], _F32), np.asarray(heads[name][2], _F32))
               for name in CLASSIFIERS}
    mean, std = np.asarray(scalar_mean, np.float64), np.asarray(scalar_std, np.float64)
    std = np.where(std == 0, 1.0, std)          # a scalar constant in training is only centred
    _check(path, scale, mean, std, ordered, 2 * q.shape[1] + len(SCALARS))
    payload = b"".join([q.tobytes(), scale.astype(_F32).tobytes()]
                       + [a.tobytes() for _, W, b in ordered.values() for a in (W, b)])
    header = {"format": FORMAT, "classifier_version": version, "base": base_name, "dims": q.shape[1],
              "vocab_size": q.shape[0], "scalars": list(SCALARS), "scalar_mean": mean.tolist(),
              "scalar_std": std.tolist(), "context": CONTEXT,
              "classifiers": [{"name": name, "labels": labels} for name, (labels, _, _) in ordered.items()],
              "tokenizer": tokenizer_json}
    blob = json.dumps(header, ensure_ascii=False, allow_nan=False).encode("utf-8")
    blob += b" " * (-(_HEADER_START + len(blob)) % _ALIGN)
    body = MAGIC + struct.pack("<I", len(blob)) + blob + payload
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body + hashlib.sha256(body).digest())
    return path


def read_model(path: Path) -> ModelFile:
    """The model file at path, read once: its sha256 and size are those of the bytes checked here.

    Raises ValueError for another magic, a file too short for a trailer, a trailer that is not the sha256 of the
    bytes before it, another format, and a header that does not fit the payload, the features raw_features
    computes, or CLASSIFIERS.
    """
    path = Path(path)
    data = path.read_bytes()
    if data[:len(MAGIC)] != MAGIC:
        raise ValueError(f"{path}: starts {data[:len(MAGIC)]!r}, not with the magic {MAGIC!r}; not a chat "
                         "classifier model file")
    if len(data) < _HEADER_START + _TRAILER:
        raise ValueError(f"{path}: {len(data)} bytes, too short for the magic, the header's length and the "
                         "sha256 trailer")
    body, trailer = data[:-_TRAILER], data[-_TRAILER:]
    digest = hashlib.sha256(body).digest()
    if digest != trailer:
        raise ValueError(f"{path}: the sha256 of the bytes before the trailer is {digest.hex()}, but the trailer "
                         f"holds {trailer.hex()}; the file changed after it was written")
    (n,) = struct.unpack_from("<I", body, len(MAGIC))
    header = json.loads(body[_HEADER_START:_HEADER_START + n].decode("utf-8"))
    if header.get("format") != FORMAT:
        raise ValueError(f"{path}: format {header.get('format')!r}; this reader reads format {FORMAT}")
    payload = body[_HEADER_START + n:]
    if set(header) != _KEYS:
        raise ValueError(f"{path}: the header's keys are {sorted(header)}, not format 1's {sorted(_KEYS)}")
    if header["scalars"] != list(SCALARS) or header["context"] != CONTEXT:
        raise ValueError(f"{path}: made with scalars {header['scalars']} and context {header['context']}, but "
                         f"raw_features computes {list(SCALARS)} and {CONTEXT}")
    expected = [{"name": name, "labels": list(labels)} for name, labels in CLASSIFIERS.items()]
    if header["classifiers"] != expected:
        raise ValueError(f"{path}: the classifiers are {header['classifiers']}, not {expected}")
    dims, vocab = header["dims"], header["vocab_size"]
    width = 2 * dims + len(SCALARS)
    # After the int8 vectors everything is float32: the scales, then each classifier's W and b.
    sizes = [vocab] + [size for labels in CLASSIFIERS.values() for size in (len(labels) * width, len(labels))]
    if len(payload) != vocab * dims + 4 * sum(sizes):
        raise ValueError(f"{path}: the payload is {len(payload)} bytes, but the header's shapes take "
                         f"{vocab * dims + 4 * sum(sizes)}")
    q = np.frombuffer(payload, np.int8, vocab * dims).reshape(vocab, dims)
    scale, *parts = np.split(np.frombuffer(payload, _F32, offset=vocab * dims), np.cumsum(sizes)[:-1])
    heads = {name: (labels, W.reshape(len(labels), width).astype(np.float64), b.astype(np.float64))
             for (name, labels), W, b in zip(CLASSIFIERS.items(), parts[0::2], parts[1::2])}
    scale = scale.astype(np.float32)
    mean, std = np.asarray(header["scalar_mean"], np.float64), np.asarray(header["scalar_std"], np.float64)
    _check(path, scale, mean, std, heads, width)
    return ModelFile(header, Embedder(header["tokenizer"], q, scale), mean, std, heads, hashlib.sha256(data).hexdigest(),
                     len(data))


def _check(path: Path, scale: np.ndarray, mean: np.ndarray, std: np.ndarray, heads: dict, width: int) -> None:
    """Refuse what would predict wrong, or NaN, without an error. Shared by write_model and read_model, so the
    reader takes what the writer writes."""
    for name, (labels, W, b) in heads.items():
        if list(labels) != list(CLASSIFIERS[name]):
            raise ValueError(f"{path}: {name}'s labels are {', '.join(labels)}, not "
                             f"{', '.join(CLASSIFIERS[name])} in that order")
        if W.shape != (len(labels), width) or b.shape != (len(labels),):
            raise ValueError(f"{path}: {name} has W {W.shape} and b {b.shape}, not ({len(labels)}, {width}) "
                             f"and ({len(labels)},)")
    if mean.shape != (len(SCALARS),) or std.shape != (len(SCALARS),):
        raise ValueError(f"{path}: {mean.shape} means and {std.shape} stds for the {len(SCALARS)} scalars "
                         f"{', '.join(SCALARS)}")
    arrays = {"the scales": scale, "scalar_mean": mean, "scalar_std": std}
    arrays |= {f"{name}'s {what}": a for name, (_, W, b) in heads.items() for what, a in (("W", W), ("b", b))}
    for what, a in arrays.items():
        if not np.isfinite(a).all():
            raise ValueError(f"{path}: {what} holds values that are not finite")
    if (scale <= 0).any() or (std <= 0).any():
        raise ValueError(f"{path}: a scale or a scalar_std is not positive")
