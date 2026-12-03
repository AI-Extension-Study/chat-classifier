"""Test helpers shared by the generator tests and the paste-loop tests, and the toy base the embedding
and feature tests build."""

import gzip
import hashlib
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from safetensors.numpy import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import BertPreTokenizer
from tokenizers.processors import TemplateProcessing

from chatcls import taxonomy as t
from chatcls.cells import Cell, Need, Person
from chatcls.items import Item, Turn
from chatcls.v3 import cells as v3_cells

FIX = t.REPO_ROOT / "train" / "tests" / "fixtures"

# The toy base: 12 tokens and a [12, 4] float32 matrix.
TOKENS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "the", "cat", "sat", "on", "mat", "##s", "a", "dog")
VOCAB = {token: i for i, token in enumerate(TOKENS)}
# Exact in float32, with negatives, so that any change to the values shows.
VECTORS = (np.arange(48, dtype=np.float32).reshape(12, 4) - 24) / 8


def toy_tokenizer(model=None) -> Tokenizer:
    """model (a WordPiece over the 12 tokens by default) with the potion bases' pre-tokenizer and
    post-processor: split on whitespace and punctuation, and [CLS] ... [SEP] around a text unless
    add_special_tokens=False. It has no normalizer, so nothing is lowercased."""
    tokenizer = Tokenizer(WordPiece(VOCAB, unk_token="[UNK]") if model is None else model)
    tokenizer.pre_tokenizer = BertPreTokenizer()
    tokenizer.post_processor = TemplateProcessing(single="[CLS] $A [SEP]",
                                                  special_tokens=[("[CLS]", VOCAB["[CLS]"]), ("[SEP]", VOCAB["[SEP]"])])
    return tokenizer


def write_base(folder, model=None, tensors=None) -> None:
    """A base in folder: tokenizer.json from toy_tokenizer(model) and model.safetensors holding
    tensors (VECTORS as "embeddings" by default)."""
    folder.mkdir(parents=True, exist_ok=True)
    toy_tokenizer(model).save(str(folder / "tokenizer.json"))
    save_file({"embeddings": VECTORS} if tensors is None else tensors, str(folder / "model.safetensors"))


def toy_bert(seed: int = 20261204):
    """The toy transformer for v3's candidates B and C: a BERT of 2 layers and hidden size 32 over the 12 toy tokens,
    its weights drawn from seed without touching torch's global generator. Nothing is downloaded. torch and
    transformers are imported here, so that the modules that never build one do not wait for them."""
    import torch
    from transformers import BertConfig, BertModel

    config = BertConfig(vocab_size=len(TOKENS), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=512, pad_token_id=VOCAB["[PAD]"])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return BertModel(config, add_pooling_layer=False)

# The two cells of taxonomy/generate-batch-smoke-test.txt. c0002's purpose is the taxonomy value
# non_work, which the paste shows as "personal".
SMOKE_CELLS = [
    Cell("c0001", "train",
         Person("45-54", "office manager at a small construction company", "high school diploma", "the South", "medium"),
         Need("work", "doing", "personal_writing_or_communication", "job"),
         "polite, full sentences, a few typos",
         {"chatgpt": (2, 25), "gemini": (1, 30), "claude": (2, 35), "ai_mode": (1, 10)}),
    Cell("c0002", "train",
         Person("18-24", "nursing student", "some college", "the West", "high"),
         Need("non_work", "asking", "health_fitness_beauty_or_self_care", "sleep"),
         "all lowercase, abbreviations, fragments",
         {"chatgpt": (3, 12), "gemini": (2, 10), "claude": (1, 25), "ai_mode": (2, 6)}),
]

# ChatGPT's reply to that paste: 8 conversations, batch gen-smoke-test-1.
SMOKE_GEN_REPLY = (t.REPO_ROOT / "taxonomy" / "generate-batch-smoke-test.reply.txt").read_text(encoding="utf-8")

# The two cells of taxonomy/v3-generate-smoke-test.txt, batch v3-gen-smoke-test-1: v1's two smoke personas with v3
# needs, a commercial navigational one and a non-commercial explanation_advice one.
V3_SMOKE_CELLS = [
    v3_cells.Cell("v3tr00001", "train",
                  Person("45-54", "office manager at a small construction company", "high school diploma", "the South", "medium"),
                  v3_cells.Need("navigational", True, "travel"),
                  "polite, full sentences, a few typos",
                  {"chatgpt": (1, 6), "gemini": (2, 10), "claude": (1, 8), "ai_mode": (1, 4)}),
    v3_cells.Cell("v3tr00002", "train",
                  Person("18-24", "nursing student", "some college", "the West", "high"),
                  v3_cells.Need("explanation_advice", False, "sleep"),
                  "all lowercase, abbreviations, fragments",
                  {"chatgpt": (3, 12), "gemini": (2, 10), "claude": (1, 25), "ai_mode": (2, 6)}),
]


def cut_block(text: str, cell: str, platform: str) -> str:
    """text without the <<<CHAT cell platform>>> block, its two marker lines included."""
    start = text.index(f"<<<CHAT {cell} {platform}>>>\n")
    end_line = f"<<<END {cell} {platform}>>>\n"
    end = text.index(end_line, start) + len(end_line)
    return text[:start] + text[end:]


def load_lengths() -> dict:
    """A made-up platform_lengths.json, shaped like the real one. A fresh dict on every call."""
    return json.loads((FIX / "platform_lengths.json").read_text(encoding="utf-8"))


# The batch sizes the tests were written for, train/config/batching.json's first values. conftest.py points
# $CHATCLS_BATCHING at them in every test, so tuning the committed file changes no test.
BATCHING = {"max_label_items": 40, "max_paste_chars": 60000, "gen_cells_per_batch": 5, "max_open_batches": 3}


def use_batching(path, monkeypatch, **changes) -> None:
    """Write BATCHING with changes to path and point $CHATCLS_BATCHING at it. A change to None drops its key."""
    values = {key: value for key, value in {**BATCHING, **changes}.items() if value is not None}
    path.write_text(json.dumps(values), encoding="utf-8")
    monkeypatch.setenv("CHATCLS_BATCHING", str(path))


def write_parquet(path, rows: list[dict]):
    """rows as a Parquet file at path, the format of WildChat's, Natural Questions' and MS MARCO's files. Returns path."""
    pq.write_table(pa.Table.from_pylist(rows), path)
    return path


def write_orcas(path, rows) -> bytes:
    """rows, tuples of strings, as a gzipped TSV at path with the \\r\\n line ends of the real orcas.tsv.gz. Returns the
    file's bytes, whose sha256 a test pins in place of the real one."""
    data = gzip.compress("".join("\t".join(row) + "\r\n" for row in rows).encode("utf-8"), mtime=0)
    path.write_bytes(data)
    return data



# Made-up items of v3's pools, for the label-job, check-set and pilot tests. Each carries what pools.unit_of needs: a
# WildChat message its user, a query one user turn on platform search, a synthetic chat its cell in its id.

def v3_wildchat(k: int, user: str | None = None, text: str | None = None) -> Item:
    """WildChat message k, id wc-h<k>-0, by user<k> unless user is given."""
    return Item(f"wc-h{k}-0", "wildchat", "chatgpt", (Turn("user", text or f"wildchat message {k}"),),
                meta={"hashed_ip": user or f"user{k}", "conversation_hash": f"h{k}", "country": "United States"})


def v3_query(source: str, k: int, text: str | None = None) -> Item:
    """Query k of a search source, with its id as v3/search.py makes them."""
    text = text or f"{source} query {k}"
    digest = hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()[:16]
    meta = {"msmarco": {"query_type": "description"}, "orcas": {"host": f"site{k}.com"}}.get(source)
    return Item(f"{source}-{digest}", source, "search", (Turn("user", text),), meta=meta)


def v3_synthetic(cell: str, platform: str, main: str = "fact_lookup", commercial: bool = False,
                 text: str | None = None) -> Item:
    """A synthetic chat: cell's version for platform, written for main and commercial."""
    return Item(f"syn-{cell}-{platform}", "synthetic", platform, (Turn("user", text or f"a chat for {cell} on {platform}"),),
                intended={"main": main, "commercial": commercial}, meta={"generator": "deepseek-flash"})


def v3_chat(*texts: str) -> Item:
    """A chat for v3's model input, its turns texts, oldest first: user and assistant by turns, ending on a user
    turn, the message classified."""
    roles = ["user" if (len(texts) - 1 - k) % 2 == 0 else "assistant" for k in range(len(texts))]
    return Item("chat", "wildchat", "chatgpt", tuple(map(Turn, roles, texts)))
