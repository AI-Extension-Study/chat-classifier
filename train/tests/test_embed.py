"""Loading a base embedding model. Every test builds the 12-token toy base (helpers.py) in tmp_path;
none downloads."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from tokenizers.models import BPE

from chatcls import embed
from helpers import VECTORS, VOCAB, write_base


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
    # A base holds an ndarray, so == is identity: field by field, the arrays' == would make it raise.
    assert base == base and base != embed.load_base_dir(tmp_path, "toy", licence)
    assert base.revision is None                 # a local folder has no Hub revision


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
    """Point embed's two hub calls at folder and a card, recording each call. The card's model_info reports the Hub's
    latest revision, f00d, whatever revision it is asked for."""
    calls = []

    def info(repo_id, revision=None):
        calls.append(("model_info", {"repo_id": repo_id, "revision": revision}))
        return SimpleNamespace(sha="f00d", card_data=card_data)

    monkeypatch.setattr(embed, "model_info", info)
    monkeypatch.setattr(embed, "snapshot_download", lambda **kwargs: calls.append(("snapshot_download", kwargs)) or str(folder))
    return calls


FILES = ["tokenizer.json", "model.safetensors", "README.md"]


def test_fetch_base_loads_the_three_files_of_one_revision_with_the_card_licence(tmp_path, monkeypatch):
    write_base(tmp_path)
    calls = fake_hub(monkeypatch, tmp_path, SimpleNamespace(license="apache-2.0"))
    base = embed.fetch_base("org/toy")
    # org/toy has no pin, so it floats: the files come from the revision model_info reports now.
    assert "org/toy" not in embed.REVISIONS
    assert calls == [("model_info", {"repo_id": "org/toy", "revision": None}),
                     ("snapshot_download", {"repo_id": "org/toy", "revision": "f00d", "allow_patterns": FILES})]
    assert (base.name, base.licence, base.revision) == ("org/toy", "apache-2.0", "f00d")
    np.testing.assert_array_equal(base.vectors, VECTORS)


def test_a_candidate_is_fetched_at_its_pinned_revision(tmp_path, monkeypatch):
    # The revisions v1's model-train read, the snapshots in the Hub cache.
    assert embed.REVISIONS == {"minishlab/potion-base-2M": "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da",
                               "minishlab/potion-base-4M": "9b3cff412d30be9ae8603fe10224c224f3401869",
                               "minishlab/potion-base-8M": "bf8b056651a2c21b8d2565580b8569da283cab23"}
    assert set(embed.REVISIONS) == set(embed.CANDIDATES)
    write_base(tmp_path)
    for name, pin in embed.REVISIONS.items():
        calls = fake_hub(monkeypatch, tmp_path, SimpleNamespace(license="mit"))
        base = embed.fetch_base(name)
        # The pin reaches both calls, though the Hub reports a later revision: the licence and the files are the pin's.
        assert calls == [("model_info", {"repo_id": name, "revision": pin}),
                         ("snapshot_download", {"repo_id": name, "revision": pin, "allow_patterns": FILES})]
        assert (base.name, base.licence, base.revision) == (name, "mit", pin)


def test_fetch_base_refuses_a_card_with_no_licence(tmp_path, monkeypatch):
    write_base(tmp_path)
    fake_hub(monkeypatch, tmp_path, card_data=None)
    with pytest.raises(ValueError, match="licence"):
        embed.fetch_base("org/toy")
