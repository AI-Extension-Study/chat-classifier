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
# Each candidate's Hub revision, the one v1's model-train read. A model changes only with its version, so a run that
# read other vectors would be refused, or would write another model. A repo with no pin here (model-train --base) floats:
# it takes the revision the Hub reports when it runs.
REVISIONS = {"minishlab/potion-base-2M": "389b9f64be5aa4ae7a6bc6fe95ef20ce485ae5da",
             "minishlab/potion-base-4M": "9b3cff412d30be9ae8603fe10224c224f3401869",
             "minishlab/potion-base-8M": "bf8b056651a2c21b8d2565580b8569da283cab23"}
# Hub licence ids that allow shipping the vectors in the extension.
LICENCES = {"mit", "apache-2.0"}
# README.md, the model card, is fetched with the base but not read here.
_FILES = ("tokenizer.json", "model.safetensors", "README.md")


# eq=False: vectors is an ndarray, whose == is element by element, so == between two bases would raise. A base
# equals itself only.
@dataclass(frozen=True, eq=False)
class Base:
    name: str              # the Hub repo id, or the name given to a local folder
    tokenizer_json: str    # tokenizer.json's text, as read
    vectors: np.ndarray    # float32 [vocab, dims], one row per token of the tokenizer's vocab
    licence: str
    revision: str | None = None     # the Hub revision the files and the licence came from; None for a local folder


def load_base_dir(path: Path, name: str, licence: str, revision: str | None = None) -> Base:
    """The base in path: its tokenizer.json, and model.safetensors holding one float32 [vocab, dims]
    matrix. revision is the Hub revision the folder holds, if it came from the Hub.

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
    return Base(name, tokenizer_json, vectors, licence, revision)


def fetch_base(repo_id: str) -> Base:
    """repo_id's base from the Hugging Face Hub at its revision in REVISIONS, with the licence on its model
    card at that revision. A repo with no pin floats: it takes the revision model_info reports now, for the
    files and the licence alike. Either way the files and the licence come from one revision, which the
    base records.

    Only _FILES are fetched, into the Hub's cache, and they are read as data (JSON and safetensors), so
    nothing in the download runs.
    """
    pin = REVISIONS.get(repo_id)
    info = model_info(repo_id, revision=pin)
    revision = pin or info.sha
    path = snapshot_download(repo_id=repo_id, revision=revision, allow_patterns=list(_FILES))
    return load_base_dir(Path(path), repo_id, getattr(info.card_data, "license", None), revision)
