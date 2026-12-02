"""The model file: its bytes, reading it back, and predicting from it. Every test writes a model over the
toy base (helpers.py) into tmp_path; none downloads."""

import hashlib
import json
import struct

import numpy as np
import pytest

from chatcls import features, model_file, taxonomy
from chatcls.items import Item, Turn
from helpers import VECTORS, toy_tokenizer

TOKENIZER_JSON = toy_tokenizer().to_str()
Q, SCALE = features.quantize(VECTORS)
WIDTH = 2 * VECTORS.shape[1] + 2
# The seven groups in the plan's Global Constraints order, written out so that a reordered tuple in
# taxonomy.py fails here.
GROUPS = ["writing", "practical_guidance", "technical_help", "multimedia", "seeking_information", "self_expression",
          "other_unknown"]
# log_position's training std is 0, so the file divides it by 1.
MEAN, STD = np.array([1.25, 0.5]), np.array([0.75, 0.0])
ITEMS = [
    Item("a", "wildchat", "chatgpt", (Turn("user", "the cat sat on a mat"),)),
    Item("b", "synthetic", "claude", (Turn("user", "a dog"), Turn("assistant", "the dogs sat on a mat"),
                                      Turn("user", "cats"), Turn("assistant", "a cat sat"),
                                      Turn("user", "hello, the dog sat"))),
    Item("c", "wildchat", "gemini", (Turn("user", "dog"), Turn("assistant", "a mat"), Turn("user", ""))),
]


def toy_heads(seed: int = 20261201) -> dict:
    """float64 weights for the two classifiers, as scikit-learn gives them, with labels in taxonomy order."""
    rng = np.random.default_rng(seed)
    return {name: (labels, rng.standard_normal((len(labels), WIDTH)), rng.standard_normal(len(labels)))
            for name, labels in (("intent", list(taxonomy.INTENTS)), ("topic_group", GROUPS))}


def write(path, **changes):
    """The toy model, with changes to write_model's arguments, written to path."""
    args = {"version": 1, "base_name": "toy", "tokenizer_json": TOKENIZER_JSON, "q": Q, "scale": SCALE,
            "scalar_mean": MEAN, "scalar_std": STD, "heads": toy_heads()}
    return model_file.write_model(path, **(args | changes))


def seal(body: bytes) -> bytes:
    """body with its trailer, the sha256 of body."""
    return body + hashlib.sha256(body).digest()


def with_header(data: bytes, drop=(), **changes) -> bytes:
    """data with keys of its header set or dropped, then padded and sealed again as write_model does, so that the
    change is all that differs."""
    n = struct.unpack_from("<I", data, 8)[0]
    header = {key: value for key, value in json.loads(data[12:12 + n]).items() if key not in drop} | changes
    blob = json.dumps(header).encode("utf-8")
    blob += b" " * (-(12 + len(blob)) % 8)
    return seal(data[:8] + struct.pack("<I", len(blob)) + blob + data[12 + n:-32])


def changed(a: np.ndarray, value, at: int) -> np.ndarray:
    """A copy of a with value at flat index at."""
    a = np.array(a)
    a.flat[at] = value
    return a


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


def test_a_written_model_reads_back_and_predicts_as_computed_in_memory(tmp_path):
    heads = toy_heads()
    path = write(tmp_path / "m.bin", heads=heads)
    model = model_file.read_model(path)
    # The sha256 and size of the bytes read, which evaluation reports.
    assert (model.sha256, model.size) == (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_size)
    embedder = features.Embedder(TOKENIZER_JSON, Q, SCALE)
    for item in ITEMS:
        x = features.raw_features(item, embedder)
        x[-2:] = (x[-2:] - MEAN) / [0.75, 1.0]
        np.testing.assert_allclose(model.features(item), x, rtol=0, atol=1e-12)
        predicted = model.predict(item)
        assert list(predicted) == ["intent", "topic_group"]
        for name, (labels, W, b) in heads.items():
            label, p = predicted[name]
            # The file stores W and b as float32, which moves the probabilities by under 1e-7.
            np.testing.assert_allclose(p, softmax(W @ x + b), rtol=0, atol=1e-6)
            # In float64 from the stored values they agree far closer than float32 arithmetic would.
            W32, b32 = W.astype(np.float32).astype(np.float64), b.astype(np.float32).astype(np.float64)
            np.testing.assert_allclose(p, softmax(W32 @ x + b32), rtol=0, atol=1e-12)
            assert label == labels[np.argmax(p)]
    many = model.predict_many(ITEMS)
    assert many == {name: [model.predict(item)[name][0] for item in ITEMS] for name in heads}
    assert len(set(many["topic_group"])) > 1      # the items do not all get one label


def test_a_changed_byte_is_refused(tmp_path):
    path = write(tmp_path / "m.bin")
    data = path.read_bytes()
    before = model_file.read_model(path).predict(ITEMS[0])["topic_group"][1]
    # Two header edits that keep the JSON valid: a digit of scalar_mean, and a token of the tokenizer text. Sealed
    # again, each reads as a model that predicts otherwise, so only the trailer stops them.
    edits = []
    for old, new in [(b'"scalar_mean": [1.25', b'"scalar_mean": [1.35'), (b'\\"cat\\"', b'\\"cot\\"')]:
        assert data.count(old) == 1
        edits.append(data.replace(old, new))
        path.write_bytes(seal(edits[-1][:-32]))
        assert not np.allclose(model_file.read_model(path).predict(ITEMS[0])["topic_group"][1], before)
    # Every byte after the magic, one at a time (the header's length, the header with its padding, the payload,
    # the trailer), the two edits as they are, a byte cut and a byte added.
    flips = [data[:i] + bytes([data[i] ^ 1]) + data[i + 1:] for i in range(8, len(data))]
    for case in flips + edits + [data[:-1], data + b"\0"]:
        path.write_bytes(case)
        with pytest.raises(ValueError, match="sha256"):
            model_file.read_model(path)


@pytest.mark.parametrize("change, match", [
    (lambda data: seal(b"CHATCLS\x02" + data[8:-32]), "magic"),
    (lambda data: b"", "magic"),
    (lambda data: data[:43], "too short"),
    (lambda data: with_header(data, format=2), "format"),
    (lambda data: with_header(data, format="1"), "format"),
], ids=["magic of another version", "an empty file", "one byte short of a trailer", "format 2", "format as text"])
def test_a_wrong_magic_or_format_is_refused(tmp_path, change, match):
    path = write(tmp_path / "m.bin")
    path.write_bytes(change(path.read_bytes()))
    with pytest.raises(ValueError, match=match):
        model_file.read_model(path)


def test_the_header_holds_the_labels_in_taxonomy_order(tmp_path):
    heads = toy_heads()
    path = write(tmp_path / "m.bin", heads=heads)
    assert model_file.read_model(path).header["classifiers"] == [
        {"name": "intent", "labels": list(taxonomy.INTENTS)}, {"name": "topic_group", "labels": GROUPS}]
    # Given topic group first, the file is the same byte for byte: intent first, in the header and the payload.
    assert write(tmp_path / "reversed.bin", heads=dict(reversed(heads.items()))).read_bytes() == path.read_bytes()
    # scikit-learn's classes_ come sorted, which is not taxonomy order. Such labels are refused, not written.
    labels, W, b = heads["topic_group"]
    with pytest.raises(ValueError, match="topic_group"):
        write(tmp_path / "sorted.bin", heads=heads | {"topic_group": (sorted(labels), W, b)})
    assert not (tmp_path / "sorted.bin").exists()


def test_the_bytes_are_laid_out_as_format_1(tmp_path):
    heads = toy_heads()
    path = write(tmp_path / "m.bin", heads=heads)
    data = path.read_bytes()
    assert (model_file.MAGIC, model_file.FORMAT) == (b"CHATCLS\x01", 1)
    assert data[:8] == b"CHATCLS\x01"
    n = int.from_bytes(data[8:12], "little")
    text = data[12:12 + n].decode("utf-8")
    # The JSON, then spaces up to the payload, which starts at a multiple of 8; the last 32 bytes are the trailer.
    assert text.rstrip(" ").endswith("}") and (12 + n) % 8 == 0
    header, payload, trailer = json.loads(text), data[12 + n:-32], data[-32:]
    assert header == {
        "format": 1, "classifier_version": 1, "base": "toy", "dims": 4, "vocab_size": 12,
        "scalars": ["log_words", "log_position"], "scalar_mean": [1.25, 0.5], "scalar_std": [0.75, 1.0],
        "context": {"max_turns": 10, "user_cut": 5000, "assistant_cut": 1500},
        "classifiers": [{"name": "intent", "labels": ["asking", "doing", "expressing"]},
                        {"name": "topic_group", "labels": GROUPS}],
        "tokenizer": TOKENIZER_JSON}
    assert model_file.read_model(path).header == header
    # The payload packed here value by value: int8 rows, then little-endian float32 scales, then per
    # classifier W row by row and b.
    expected = struct.pack("<48b", *[v for row in Q.tolist() for v in row]) + struct.pack("<12f", *SCALE.tolist())
    for _, W, b in heads.values():
        expected += struct.pack(f"<{W.size}f", *[v for row in W.tolist() for v in row])
        expected += struct.pack(f"<{b.size}f", *b.tolist())
    assert payload == expected
    assert trailer == hashlib.sha256(data[:-32]).digest()


def test_the_payload_starts_at_a_multiple_of_8_whatever_the_header_length(tmp_path):
    paddings = []
    for extra in range(8):       # the header one byte longer each time, so every padding from 0 to 7 occurs
        base_name = "toy" + "s" * extra
        path = write(tmp_path / f"m{extra}.bin", base_name=base_name)
        data = path.read_bytes()
        n = int.from_bytes(data[8:12], "little")
        text = data[12:12 + n].decode("utf-8")
        assert (12 + n) % 8 == 0 and text.rstrip(" ").endswith("}")
        assert data[-32:] == hashlib.sha256(data[:-32]).digest()
        assert model_file.read_model(path).header["base"] == base_name
        paddings.append(len(text) - len(text.rstrip(" ")))
    assert sorted(paddings) == list(range(8))


_HEADS = toy_heads()
_INTENT = _HEADS["intent"]
# case: (changes to write_model's arguments, what the error names)
REFUSED_WRITES = {
    "a classifier missing": ({"heads": {"intent": _INTENT}}, "classifiers"),
    "an extra classifier": ({"heads": _HEADS | {"work": (["work", "non_work"], _INTENT[1][:2], _INTENT[2][:2])}},
                            "classifiers"),
    "W a column short": ({"heads": _HEADS | {"intent": (_INTENT[0], _INTENT[1][:, :-1], _INTENT[2])}}, "intent"),
    "a NaN weight": ({"heads": _HEADS | {"intent": (_INTENT[0], changed(_INTENT[1], np.nan, at=-1), _INTENT[2])}},
                     "finite"),
    "a zero scale": ({"scale": changed(SCALE, 0, at=3)}, "positive"),
    "a mean for every feature": ({"scalar_mean": np.zeros(WIDTH)}, "scalars"),
    "a NaN std": ({"scalar_std": changed(STD, np.nan, at=0)}, "finite"),
    "vectors without the tokenizer's last token": ({"q": Q[:11], "scale": SCALE[:11]}, "token ids"),
}


@pytest.mark.parametrize("case", REFUSED_WRITES)
def test_values_that_would_predict_wrong_are_refused_before_anything_is_written(tmp_path, case):
    changes, match = REFUSED_WRITES[case]
    with pytest.raises(ValueError, match=match):
        write(tmp_path / "m.bin", **changes)
    assert not (tmp_path / "m.bin").exists()


@pytest.mark.parametrize("changes, match", [
    ({"dims": 5}, "payload"),
    ({"scalars": ["log_position", "log_words"]}, "scalars"),
    ({"context": {"max_turns": 20, "user_cut": 5000, "assistant_cut": 1500}}, "context"),
    ({"classifiers": [{"name": "intent", "labels": ["doing", "asking", "expressing"]},
                      {"name": "topic_group", "labels": GROUPS}]}, "classifiers"),
    ({"scalar_std": [0.75, 0.0]}, "positive"),
    ({"drop": ["base"]}, "keys"),
], ids=["dims 5", "scalars swapped", "context of 20 turns", "two intent labels swapped", "a zero std", "a key missing"])
def test_a_header_that_does_not_fit_the_payload_or_the_features_is_refused(tmp_path, changes, match):
    path = write(tmp_path / "m.bin")
    path.write_bytes(with_header(path.read_bytes(), **changes))
    with pytest.raises(ValueError, match=match):
        model_file.read_model(path)
