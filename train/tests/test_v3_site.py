"""v3's test site core (chatcls/v3/site.py): a pasted chat parsed into an Item, the model file checked against v3's
record, and labels that are ModelFile.predict's. The toy model file is helpers.toy_bert's network, exported and
quantized to 8 bits as candidate B is, with v3's record faked in conftest.py's reports folder; only the last test reads
the committed model file and record."""

import hashlib
import json
import re
import shutil

import numpy as np
import pytest
import torch

from chatcls import store
from chatcls.items import Item, Turn
from chatcls.taxonomy import REPO_ROOT
from chatcls.v3 import export, model_file, nets, site
from chatcls.v3.labels import MAIN_LABELS
from chatcls.v3.model_file import Prediction
from helpers import toy_bert, toy_tokenizer

EMPTY = "Type a chat to label."
LAST = "The last turn must be the user's message to label."
# label_chat's refusal of a lone surrogate, with its position (from 1) and its code point.
BROKEN_CHARACTER = ("The text has a broken character at position {} (U+{}, often half of an emoji): delete it and send "
                    "again.")
# The Global Constraints' model file: its name, bytes and sha256.
COMMITTED = ("v3-candidate-B.bin", 11_734_125, "d0eaa49c521a9d5ca8e93a2a918ac3f65c99cf9c28511161a951bc5e860aa3c9")

TOKENIZER_JSON = toy_tokenizer().to_str()
SEED = 20261204
# In the toy base's words. CHAT has context: labels computed from its last turn alone would have other probabilities.
MESSAGE = "the cat sat on a mat"
CHAT = "user: a dog sat\nassistant: the cat sat on a mat\nuser: the dogs sat on the mats"


def sha256_of(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def toy_onnx() -> bytes:
    """helpers.toy_bert's network with v3's two heads, exported and quantized to 8 bits as candidate B is, so that its
    graph quantizes activations as it runs, as B's does. Made once per module, since it takes about a second."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)
        net = nets.TransformerNet(toy_bert())
    return export.quantize(export.to_onnx(net))


def write_toy(path, onnx_bytes: bytes, **changes):
    """onnx_bytes as candidate B of version 3 over the toy tokenizer, at path, with changes to write_model's
    arguments. Returns path."""
    args = {"version": 3, "candidate": "B", "base": "toy/base", "base_revision": "r1",
            "tokenizer_json": TOKENIZER_JSON, "onnx_bytes": onnx_bytes}
    return model_file.write_model(path, **(args | changes))


def write_record(sha256):
    """v3's record, reports/v3/metrics.json naming sha256 as its model's, in conftest.py's reports folder. Returns its
    path."""
    path = store.reports_dir() / "v3" / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"model": {"sha256": sha256}}), encoding="utf-8")
    return path


@pytest.fixture
def toy(tmp_path, toy_onnx):
    """A toy model file at tmp_path/model/v3-candidate-B.bin and v3's record naming its sha256. Returns its path."""
    path = write_toy(tmp_path / "model" / "v3-candidate-B.bin", toy_onnx)
    write_record(sha256_of(path))
    return path


# Parsing: test-site's parse_chat, copied as it is, so these are its tests.

def test_plain_text_is_one_user_turn():
    item = site.parse_chat("How do I bake bread?")
    assert item.turns == (Turn("user", "How do I bake bread?"),)
    assert (item.item_id, item.source, item.platform, item.intended, item.meta) == ("site", "site", "site", None, None)
    # Lines with no prefix stay one turn, inner blank lines included.
    assert site.parse_chat("\n  How do I bake bread?\n\nI have no yeast.  \n").turns == (
        Turn("user", "How do I bake bread?\n\nI have no yeast."),)
    assert site.MAX_CHARS == 20_000
    assert site.parse_chat("a" * site.MAX_CHARS).turns == (Turn("user", "a" * site.MAX_CHARS),)


def test_prefixes_start_turns_in_any_case_and_lines_join():
    assert site.parse_chat("User: hi\nthere\nASSISTANT : hello\nuser: thanks").turns == (
        Turn("user", "hi\nthere"), Turn("assistant", "hello"), Turn("user", "thanks"))
    # Any case, any number of spaces before the colon, and nothing needed after it.
    assert site.parse_chat("uSeR   :no space\nAssistant:\tok\nUSER:last").turns == (
        Turn("user", "no space"), Turn("assistant", "ok"), Turn("user", "last"))
    # A prefix counts only at the very start of a line, as the whole word; "ſ" (long s) is not an s.
    text = "user: the user: said\nusers: no\n assistant: indented\nusername: x\nuſer: long s"
    assert site.parse_chat(text).turns == (
        Turn("user", "the user: said\nusers: no\n assistant: indented\nusername: x\nuſer: long s"),)


def test_a_turn_keeps_its_text_as_typed():
    # Only the blank space around a turn goes. Lines split at "\n" alone, so a "\r" inside a turn stays, and U+2028
    # and U+0085, which str.splitlines() would split at, stay in the text.
    text = "user:   two  spaces \n\n  indented\tline\t\r\nassistant: a b\x85c\r\nuser: x\r\ny\u2028z\r\n"
    assert site.parse_chat(text).turns == (
        Turn("user", "two  spaces \n\n  indented\tline"), Turn("assistant", "a b\x85c"), Turn("user", "x\r\ny\u2028z"))


def test_text_before_the_first_prefix_is_a_user_turn_and_blank_turns_drop():
    text = ("I need help with taxes.\nIt is urgent.\nassistant: Sure, what is it?\nuser:\n  \nassistant:   \n"
            "user: The deadline.")
    assert site.parse_chat(text).turns == (
        Turn("user", "I need help with taxes.\nIt is urgent."), Turn("assistant", "Sure, what is it?"),
        Turn("user", "The deadline."))
    assert site.parse_chat("\n \n\t\nuser: hi").turns == (Turn("user", "hi"),)
    # A blank last turn drops, so the user's turn before it is the one labelled.
    assert site.parse_chat("user: hi\nassistant:  ").turns == (Turn("user", "hi"),)


@pytest.mark.parametrize("text, message", [
    ("", EMPTY),
    (" \n\t\r\n ", EMPTY),
    ("user:\nassistant:  \nUSER :", EMPTY),
    ("a" * (20_000 + 1), "The chat is 20,001 characters; the limit is 20,000."),
    ("user: hi\nassistant: hello", LAST),
    ("hi\nASSISTANT: hello", LAST),
    ("user: hi\nassistant: hello\nuser:  ", LAST),
], ids=["empty", "blank", "prefixes only", "too long", "assistant last", "assistant after plain text",
        "blank last user turn"])
def test_bad_chats_are_refused_with_a_message(text, message):
    with pytest.raises(ValueError) as refused:
        site.parse_chat(text)
    assert str(refused.value) == message


# Labelling

class _Fixed:
    """A model whose predict gives one fixed Prediction per item and keeps the items it was given."""

    def __init__(self, prediction: Prediction):
        self.prediction, self.calls = prediction, []

    def predict(self, items, batch_size=64):
        self.calls.append(list(items))
        return [self.prediction for _ in items]


def test_label_chat_equals_predict(toy):
    model = site.load_model(toy)
    assert model.quantizes_at_run_time      # as B's graph does
    # The same turns as evaluation items: the model reads only the turns.
    query = Item("msmarco-0001", "msmarco", "search", (Turn("user", MESSAGE),))
    wildchat = Item("wc-h1-0", "wildchat", "chatgpt", (Turn("user", "a dog sat"),
                                                       Turn("assistant", "the cat sat on a mat"),
                                                       Turn("user", "the dogs sat on the mats")))
    for text, evaluated in ((MESSAGE, query), (CHAT, wildchat)):
        item = site.parse_chat(text)
        assert item.turns == evaluated.turns
        labelled = site.label_chat(model, text)
        for predicted in (model.predict([item])[0], model.predict([evaluated])[0]):
            assert list(labelled) == ["main", "commercial"]
            assert labelled["main"]["label"] == predicted.main
            assert list(labelled["main"]["probabilities"]) == list(MAIN_LABELS)
            # Exactly, as plain floats.
            assert list(labelled["main"]["probabilities"].values()) == predicted.main_probs.tolist()
            assert labelled["commercial"] == {"label": "yes" if predicted.commercial else "no",
                                              "probability": predicted.commercial_prob}
        assert all(type(p) is float for p in [*labelled["main"]["probabilities"].values(),
                                              labelled["commercial"]["probability"]])
        assert json.loads(json.dumps(labelled)) == labelled
    # The context reaches the model: the chat's last turn alone gets other probabilities.
    assert site.label_chat(model, CHAT) != site.label_chat(model, "the dogs sat on the mats")
    # Each field as predict gives it, whatever the toy happens to predict: the probabilities by label in MAIN_LABELS
    # order, the flag yes or no, and its probability that of yes. One item per call, the parsed chat.
    probs = np.array([0.05, 0.1, 0.45, 0.3, 0.1])
    for flag, p_yes, label in ((True, 0.7, "yes"), (False, 0.25, "no")):
        fixed = _Fixed(Prediction("navigational", probs, flag, p_yes))
        assert site.label_chat(fixed, CHAT) == {
            "main": {"label": "navigational",
                     "probabilities": {"social_other": 0.05, "make_change": 0.1, "navigational": 0.45,
                                       "fact_lookup": 0.3, "explanation_advice": 0.1}},
            "commercial": {"label": label, "probability": p_yes}}
        assert fixed.calls == [[site.parse_chat(CHAT)]]
    # A chat parse_chat refuses is refused with its message, before the model runs.
    fixed = _Fixed(Prediction("navigational", probs, True, 0.7))
    with pytest.raises(ValueError, match=f"^{re.escape(LAST)}$"):
        site.label_chat(fixed, "user: hi\nassistant: hello")
    assert fixed.calls == []


def test_text_that_is_not_valid_unicode_is_refused(toy):
    # JSON can carry half of a character, a lone surrogate ("\ud800"), and FastAPI passes it on as it is; the tokenizer
    # then raises TypeError, which the app would answer with a 500. label_chat refuses it with a message instead, before
    # parsing (the second chat, parse_chat would refuse for its last turn) and before the model runs.
    fixed = _Fixed(Prediction("navigational", np.array([0.05, 0.1, 0.45, 0.3, 0.1]), True, 0.7))
    model = site.load_model(toy)
    for labeller, text, position, code in ((fixed, "hi \ud800 there", 4, "D800"),
                                           (fixed, "user: hi\nassistant: \ude00", 21, "DE00"),
                                           (model, "the cat \ud83d sat", 9, "D83D")):
        with pytest.raises(ValueError) as refused:
            site.label_chat(labeller, text)
        assert str(refused.value) == BROKEN_CHARACTER.format(position, code)
    assert fixed.calls == []
    # A whole emoji is one character, and is labelled.
    assert site.label_chat(model, "the cat \U0001F600 sat")["main"]["label"] in MAIN_LABELS


# The model file

def _record_names_another(path, onnx_bytes, monkeypatch):
    write_record("ab" * 32)
    return [str(path), sha256_of(path), "ab" * 32]


def _another_model_file(path, onnx_bytes, monkeypatch):
    # A file read_model takes, but not the one the record names: the same graph, from another revision of the base.
    recorded = sha256_of(path)
    write_toy(path, onnx_bytes, base_revision="r2")
    return [str(path), sha256_of(path), recorded]


def _changed_byte(path, onnx_bytes, monkeypatch):
    recorded = sha256_of(path)
    data = bytearray(path.read_bytes())
    data[len(data) // 2] ^= 1
    path.write_bytes(bytes(data))
    return [str(path), sha256_of(path), recorded]


def _replaced_after_its_check(path, onnx_bytes, monkeypatch):
    # The file changes between load_model's check and read_model's read: the model returned is the bytes read.
    recorded = sha256_of(path)
    other = write_toy(path.with_name("other.bin"), onnx_bytes, base_revision="r2")
    read = model_file.read_model

    def replaced_first(target):
        shutil.copyfile(other, target)
        return read(target)

    monkeypatch.setattr(site, "read_model", replaced_first)
    return [str(path), sha256_of(other), recorded]


def _missing_file(path, onnx_bytes, monkeypatch):
    path.unlink()
    return [str(path), "copy data/models/v3-candidate-B.bin"]


def _missing_record(path, onnx_bytes, monkeypatch):
    record = store.reports_dir() / "v3" / "metrics.json"
    record.unlink()
    return [str(path), str(record), "restore"]


def _record_naming_no_sha256(path, onnx_bytes, monkeypatch):
    record = store.reports_dir() / "v3" / "metrics.json"
    record.write_text(json.dumps({"model": {"path": "data/models/v3-candidate-B.bin"}}), encoding="utf-8")
    return [str(record), "no model sha256"]


# Each case breaks the toy's file or record and returns what the refusal must name.
BROKEN = {"a record naming another sha256": _record_names_another, "another model file": _another_model_file,
          "a changed byte": _changed_byte, "a file replaced after its check": _replaced_after_its_check,
          "a missing file": _missing_file, "a missing record": _missing_record,
          "a record naming no sha256": _record_naming_no_sha256}


@pytest.mark.parametrize("case", BROKEN)
def test_a_model_file_not_matching_v3s_record_is_refused(toy, toy_onnx, monkeypatch, case):
    named = BROKEN[case](toy, toy_onnx, monkeypatch)
    with pytest.raises(ValueError) as refused:
        site.load_model(toy)
    missing = [part for part in named if part not in str(refused.value)]
    assert not missing, f"{refused.value!r} does not name {missing}"


def test_the_committed_model_file_is_v3s(monkeypatch):
    # conftest.py points CHATCLS_REPORTS at an empty folder in every test. This one reads the repo's own record, as
    # the site does with CHATCLS_REPORTS unset, and the committed model file, and writes nothing.
    monkeypatch.delenv("CHATCLS_REPORTS")
    name, size, sha256 = COMMITTED
    assert site.MODEL_PATH == REPO_ROOT / "model" / name
    record = json.loads((REPO_ROOT / "reports" / "v3" / "metrics.json").read_text(encoding="utf-8"))["model"]
    assert (record["sha256"], record["bytes"], record["candidate"]) == (sha256, size, "B")
    assert (sha256_of(site.MODEL_PATH), site.MODEL_PATH.stat().st_size) == (sha256, size)
    model = site.load_model()
    assert (model.sha256, model.size, model.header["classifier_version"], model.header["candidate"]) == (
        sha256, size, 3, "B")
    # The real tokenizer and weights label a chat end to end, as predict does.
    labelled = site.label_chat(model, CHAT)
    predicted = model.predict([site.parse_chat(CHAT)])[0]
    assert labelled["main"]["label"] == predicted.main
    assert labelled["main"]["label"] in MAIN_LABELS
    assert list(labelled["main"]["probabilities"].values()) == predicted.main_probs.tolist()
    assert sum(labelled["main"]["probabilities"].values()) == pytest.approx(1)
    assert labelled["commercial"]["probability"] == predicted.commercial_prob
    assert labelled["commercial"]["label"] in ("yes", "no")
