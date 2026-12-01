"""Loading a base embedding model. Every test builds a 12-token base in tmp_path; none downloads."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import BPE, WordPiece

from chatcls import embed

TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "cat", "sat", "on", "mat", "##s", "a", "dog")
VOCAB = {token: i for i, token in enumerate(TOKENS)}
# Exact in float32, with negatives, so that any change to the values shows.
VECTORS = (np.arange(48, dtype=np.float32).reshape(12, 4) - 24) / 8


def write_base(folder, model=None, tensors=None) -> None:
    """A base in folder: tokenizer.json from model (a WordPiece over the 12 tokens by default) and
    model.safetensors holding tensors (VECTORS as "embeddings" by default)."""
    folder.mkdir(parents=True, exist_ok=True)
    model = WordPiece(VOCAB, unk_token="[UNK]") if model is None else model
    Tokenizer(model).save(str(folder / "tokenizer.json"))
    save_file({"embeddings": VECTORS} if tensors is None else tensors, str(folder / "model.safetensors"))


@pytest.mark.parametrize("licence", ["mit", "apache-2.0"])
def test_a_wordpiece_base_loads_with_its_vectors(tmp_path, licence):
    write_base(tmp_path)
    base = embed.load_base_dir(tmp_path, "toy", licence)
    assert (base.name, base.licence) == ("toy", licence)
    assert base.tokenizer_json == (tmp_path / "tokenizer.json").read_text(encoding="utf-8")
    assert base.vectors.dtype == np.float32
    np.testing.assert_array_equal(base.vectors, VECTORS)
    with pytest.raises(dataclasses.FrozenInstanceError):
        base.name = "other"


def test_a_tokenizer_that_is_not_wordpiece_is_refused(tmp_path):
    # Same 12 tokens and vectors, so only the tokenizer type can be refused.
    write_base(tmp_path, model=BPE(vocab=VOCAB, merges=[], unk_token="[UNK]"))
    with pytest.raises(ValueError, match="WordPiece"):
        embed.load_base_dir(tmp_path, "toy", "mit")


def test_vectors_must_match_the_vocab(tmp_path):
    write_base(tmp_path, tensors={"embeddings": VECTORS[:11]})
    with pytest.raises(ValueError, match="12 tokens"):
        embed.load_base_dir(tmp_path, "toy", "mit")


@pytest.mark.parametrize("licence", ["cc-by-nc-4.0", ""])
def test_a_licence_that_does_not_allow_shipping_is_refused(tmp_path, licence):
    write_base(tmp_path)
    with pytest.raises(ValueError, match="licence"):
        embed.load_base_dir(tmp_path, "toy", licence)


def test_the_safetensors_file_must_hold_one_matrix(tmp_path):
    write_base(tmp_path, tensors={"embeddings": VECTORS, "weights": np.ones(12, dtype=np.float32)})
    with pytest.raises(ValueError, match="2 tensors"):
        embed.load_base_dir(tmp_path, "toy", "mit")


@pytest.mark.parametrize("matrix", [VECTORS[:, 0], VECTORS.astype(np.float64)], ids=["1-d", "float64"])
def test_the_matrix_must_be_float32_vocab_by_dims(tmp_path, matrix):
    # Base promises the later tasks a float32 [vocab, dims] matrix.
    write_base(tmp_path, tensors={"embeddings": matrix})
    with pytest.raises(ValueError, match="float32"):
        embed.load_base_dir(tmp_path, "toy", "mit")


def fake_hub(monkeypatch, folder, card_data):
    """Point embed's two hub calls at folder and a card, recording the download's arguments."""
    calls = []
    monkeypatch.setattr(embed, "model_info", lambda repo_id: SimpleNamespace(sha="f00d", card_data=card_data))
    monkeypatch.setattr(embed, "snapshot_download", lambda **kwargs: calls.append(kwargs) or str(folder))
    return calls


def test_fetch_base_loads_the_three_files_of_one_revision_with_the_card_licence(tmp_path, monkeypatch):
    write_base(tmp_path)
    calls = fake_hub(monkeypatch, tmp_path, SimpleNamespace(license="apache-2.0"))
    base = embed.fetch_base("org/toy")
    assert calls == [{"repo_id": "org/toy", "revision": "f00d",
                      "allow_patterns": ["tokenizer.json", "model.safetensors", "README.md"]}]
    assert (base.name, base.licence) == ("org/toy", "apache-2.0")
    np.testing.assert_array_equal(base.vectors, VECTORS)


def test_fetch_base_refuses_a_card_with_no_licence(tmp_path, monkeypatch):
    write_base(tmp_path)
    fake_hub(monkeypatch, tmp_path, card_data=None)
    with pytest.raises(ValueError, match="licence"):
        embed.fetch_base("org/toy")
