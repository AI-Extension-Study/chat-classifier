"""Base embedding models: a WordPiece tokenizer and one float32 vector per token.

The candidates are Model2Vec static embeddings (the potion models). The classifier runs in the
browser, so the base's tokenizer has to be ported to plain TypeScript with exact parity. BERT-style
WordPiece is the easy case, and the only type accepted. The vectors ship inside the extension, so the
licence has to allow that.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub import model_info, snapshot_download
from safetensors.numpy import load_file

CANDIDATES = ("minishlab/potion-base-2M", "minishlab/potion-base-4M", "minishlab/potion-base-8M")
# Hub licence ids that allow shipping the vectors in the extension.
LICENCES = {"mit", "apache-2.0"}
# README.md, the model card, is fetched with the base but not read here.
_FILES = ("tokenizer.json", "model.safetensors", "README.md")


@dataclass(frozen=True)
class Base:
    name: str              # the Hub repo id, or the name given to a local folder
    tokenizer_json: str    # tokenizer.json's text, as read
    vectors: np.ndarray    # float32 [vocab, dims], one row per token of the tokenizer's vocab
    licence: str


def load_base_dir(path: Path, name: str, licence: str) -> Base:
    """The base in path: its tokenizer.json, and model.safetensors holding one float32 [vocab, dims]
    matrix.

    Raises ValueError when the licence is not in LICENCES, the tokenizer is not WordPiece, the file holds
    anything but one 2-D float32 matrix, or the matrix's row count differs from the vocab size.
    """
    # A card can carry no licence (None) or a list; neither is a licence id that allows shipping.
    if not isinstance(licence, str) or licence not in LICENCES:
        raise ValueError(f"{name}: licence {licence!r} does not allow shipping; allowed: {', '.join(sorted(LICENCES))}")
    path = Path(path)
    tokenizer_json = (path / "tokenizer.json").read_text(encoding="utf-8")
    model = json.loads(tokenizer_json)["model"]
    if model["type"] != "WordPiece":
        raise ValueError(f"{name}: the tokenizer is {model['type']}, not WordPiece")
    tensors = load_file(str(path / "model.safetensors"))
    if len(tensors) != 1:
        raise ValueError(f"{name}: model.safetensors holds {len(tensors)} tensors ({', '.join(tensors)}), not one matrix")
    (vectors,) = tensors.values()
    if vectors.dtype != np.float32 or vectors.ndim != 2:
        raise ValueError(f"{name}: the vectors are {vectors.dtype} with shape {vectors.shape}, "
                         "not a float32 [vocab, dims] matrix")
    vocab = len(model["vocab"])
    if len(vectors) != vocab:
        raise ValueError(f"{name}: {len(vectors)} vectors for {vocab} tokens")
    return Base(name, tokenizer_json, vectors, licence)


def fetch_base(repo_id: str) -> Base:
    """repo_id's base from the Hugging Face Hub, with the licence on its model card.

    The download is pinned to the commit model_info reports, so the files and the licence come from one
    revision. Only _FILES are fetched, into the Hub's cache, and they are read as data (JSON and
    safetensors), so nothing in the download runs.
    """
    info = model_info(repo_id)
    path = snapshot_download(repo_id=repo_id, revision=info.sha, allow_patterns=list(_FILES))
    return load_base_dir(Path(path), repo_id, getattr(info.card_data, "license", None))
