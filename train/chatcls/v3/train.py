"""Training v3's candidates on the vote shares, choosing each one's settings on dev (design: Models and the bake-off).

A candidate is a base (CANDIDATES, at its revision in REVISIONS) with the network nets.py builds on it. run trains it,
chooses its learning rate and epoch on dev, and writes its model file (format 2) and a record beside it,
data/models/v<N>-candidate-<X>.json.

The items are TRAIN_POOLS' items with at least one vote (votes.voted): dev is pools.is_dev, the rest train. An item
with no vote is left out and counted. The test pools are never read here.

Each item's targets are its main label's vote shares (5, in MAIN_LABELS' order) and its flag's (no, yes), and the loss
is the soft cross-entropy of each head, averaged over the batch and summed over the two heads. So an item whose voters
split teaches both labels, and an item with no voted label still trains.

fit: AdamW with weight decay 0.01 on every parameter, MAX_EPOCHS epochs of batches of BATCH, the order drawn from SEED.
The rate rises in a straight line over the first tenth of the steps and falls in a straight line to the end. After each
epoch the float network's main labels (the argmax) are scored by kappa against the voted main labels of the dev items
that have one; the best epoch's weights are kept, the earlier on a tie. choose takes the rate whose fit has the best dev
kappa, the smaller on a tie. Nothing is refitted on train plus dev, so the written file never trains on dev, and its dev
scores (dev_scores) come from the file itself.

The file: A's 8-bit module (nets.StaticNet.quantized) is exported as it is; B's and C's float graph goes through
export.quantize. dev_scores reads the file's labels through ModelFile.predict, which runs B and C one message per run,
unpadded, as the extension will (design: One message per call).
"""

import dataclasses
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import model_info, snapshot_download
from tokenizers import BertWordPieceTokenizer, Tokenizer
from torch import Tensor, nn
from transformers import AutoModel, AutoTokenizer

from chatcls import embed, store
from chatcls.items import Item
from chatcls.stats import cohen_kappa
from chatcls.taxonomy import REPO_ROOT
from chatcls.v3 import export, model_file, nets, pools, votes
from chatcls.v3.inputs import Encoder, segments
from chatcls.v3.labels import COMMERCIAL, MAIN_LABELS, Consensus
from chatcls.v3.model_file import INPUTS, ModelFile, Prediction

CANDIDATES = {"A": "minishlab/potion-base-8M", "B": "google/bert_uncased_L-4_H-256_A-4",
              "C": "sentence-transformers/all-MiniLM-L6-v2"}
# The Hub revision each candidate trains from, pinned at its first fetch (2026-12-02). A's is v1's pin, and C's its
# main branch. B's main holds only pickled, Flax and TensorFlow weights, so B's pin is the commit of its open pull
# request #2, where Hugging Face's conversion bot (SFconvertbot) added model.safetensors; the owner never merged it.
# Its 78 tensors equal, bit for bit, those of a second conversion of the same weights, gaunernst/bert-mini-uncased at
# 0772d264 (checked on 2026-12-02; that file only adds the position_ids buffer, 0 to 511).
REVISIONS = {"A": embed.REVISIONS[CANDIDATES["A"]],
             "B": "43ca9bbcdffc2f4220d09f6e4fc48c28bfffeede",
             "C": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"}
LR_GRID = {"A": (1e-3, 3e-3, 1e-2), "B": (2e-5, 5e-5, 1e-4), "C": (2e-5, 5e-5, 1e-4)}
MAX_EPOCHS = {"A": 8, "B": 4, "C": 4}
BATCH = 32
SEED = 20261204
WEIGHT_DECAY = 0.01
# How many dev chats a tokenizer built from vocab.txt must tokenize as transformers' AutoTokenizer does, each through
# the three texts the model reads (inputs.segments).
TOKENIZER_CHECK = 1_000
EVAL_BATCH = 256            # dev rows per forward pass of the float network
# All fetch downloads of B's or C's repo: never pickled weights, and nothing that would run.
_TRANSFORMER_FILES = ("config.json", "model.safetensors", "tokenizer.json", "vocab.txt", "tokenizer_config.json",
                      "special_tokens_map.json")
# Weight files, named in fetch's refusal: by suffix, and TensorFlow's checkpoints, model.ckpt.index and its data files.
_WEIGHTS = (".safetensors", ".bin", ".h5", ".msgpack", ".ckpt", ".pt", ".pth", ".onnx", ".ot")
_CHECKPOINT = ".ckpt."
_ANOTHER = "the user names another base of the same size class (design: Models and the bake-off)"
# The dev groups of the context scores (dev_scores), and how the printout names them.
CONTEXTS = {"opener": "openers", "follow_up_whole": "follow-ups whose earlier turns the model reads whole",
            "follow_up_cut": "follow-ups whose earlier turns the model reads in part"}


@dataclass(frozen=True, eq=False)
class Base3:
    candidate: str
    repo: str
    revision: str
    licence: str
    tokenizer_json: str
    make_net: Callable[[], nn.Module]    # a new network: the base's weights, untrained heads


@dataclass(eq=False)
class Fit:
    net: nn.Module                      # the best epoch's weights, on the CPU, in eval mode
    lr: float
    best_epoch: int                     # from 1
    dev_kappa_by_epoch: list[float]

    @property
    def dev_kappa(self) -> float:
        """The best epoch's dev kappa."""
        return self.dev_kappa_by_epoch[self.best_epoch - 1]


def _device() -> torch.device:
    """mps when torch reports it, else the CPU."""
    return torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


def _check_candidate(candidate: str) -> None:
    if candidate not in CANDIDATES:
        raise ValueError(f"candidate {candidate!r}: v3's candidates are {', '.join(CANDIDATES)}")


# The bases

def fetch(candidate: str) -> Base3:
    """The candidate's base at REVISIONS[candidate], once it passes every check. Raises ValueError for a candidate not
    in CANDIDATES and for a base that fails a check.

    A comes through embed.fetch_base, which checks the licence, the WordPiece tokenizer and model.safetensors' one
    matrix. B and C come from the Hub (_fetch_transformer)."""
    _check_candidate(candidate)
    if candidate != "A":
        return _fetch_transformer(candidate)
    base = embed.fetch_base(CANDIDATES["A"])
    special = tuple(Encoder(base.tokenizer_json).special.values())
    return Base3("A", base.name, base.revision, base.licence, base.tokenizer_json,
                 lambda: nets.StaticNet(base.vectors, special))


def _fetch_transformer(candidate: str) -> Base3:
    """B's or C's base, from the Hub at its revision. Checked before anything is downloaded: the model card's licence
    is in embed.LICENCES, and the weights are model.safetensors. Then the tokenizer (_tokenizer_json). Only
    _TRANSFORMER_FILES are downloaded, into the Hub's cache. make_net loads the weights with use_safetensors=True and
    never trust_remote_code, and refuses a checkpoint that leaves a weight of the model unfilled, since that weight
    would start random. The pooler is left out: the network pools the last hidden states itself."""
    repo, revision = CANDIDATES[candidate], REVISIONS[candidate]
    where = f"{repo} at {revision}"
    info = model_info(repo, revision=revision)
    # A card can carry no licence (None) or a list; neither is a licence id that allows shipping.
    licence = getattr(info.card_data, "license", None)
    if not isinstance(licence, str) or licence not in embed.LICENCES:
        raise ValueError(f"{where}: the model card's licence {licence!r} does not allow shipping the weights (allowed: "
                         f"{', '.join(sorted(embed.LICENCES))}), so {_ANOTHER}")
    files = {sibling.rfilename for sibling in info.siblings or ()}
    if "model.safetensors" not in files:
        weights = ", ".join(sorted(name for name in files if name.endswith(_WEIGHTS) or _CHECKPOINT in name)) or "none"
        raise ValueError(f"{where} has no model.safetensors (its weights: {weights}), and pickled weights are never "
                         f"loaded, so {_ANOTHER}")
    if "config.json" not in files or not files & {"tokenizer.json", "vocab.txt"}:
        raise ValueError(f"{where} lacks config.json, or both tokenizer.json and vocab.txt, so {_ANOTHER}")
    folder = Path(snapshot_download(repo_id=repo, revision=revision,
                                    allow_patterns=[name for name in _TRANSFORMER_FILES if name in files]))
    tokenizer_json = _tokenizer_json(folder, where)

    def make_net() -> nets.TransformerNet:
        model, loading = AutoModel.from_pretrained(folder, use_safetensors=True, trust_remote_code=False,
                                                   add_pooling_layer=False, output_loading_info=True)
        unfilled = [f"{kind} {', '.join(sorted(map(str, loading[kind])))}"
                    for kind in ("missing_keys", "mismatched_keys", "error_msgs") if loading.get(kind)]
        if unfilled:
            raise ValueError(f"{where}: model.safetensors does not fill the model ({'; '.join(unfilled)}), so those "
                             f"weights would start random, and {_ANOTHER}")
        return nets.TransformerNet(model)

    return Base3(candidate, repo, revision, licence, tokenizer_json, make_net)


def _tokenizer_json(folder: Path, where: str) -> str:
    """The repo's tokenizer.json text, or, when it has none, one built from its vocab.txt with tokenizers'
    BertWordPieceTokenizer(lowercase=True), whose ids must equal transformers' AutoTokenizer's on dev texts
    (_check_ids). Raises ValueError for a tokenizer that is not WordPiece, the only type v1's TypeScript port reads."""
    path = folder / "tokenizer.json"
    if path.exists():
        text = path.read_text(encoding="utf-8")
    else:
        text = BertWordPieceTokenizer(str(folder / "vocab.txt"), lowercase=True).to_str()
        _check_ids(text, folder, where)
    kind = json.loads(text)["model"]["type"]
    if kind != "WordPiece":
        raise ValueError(f"{where}: the tokenizer is {kind}, not WordPiece, which the TypeScript port reads, so "
                         f"{_ANOTHER}")
    return text


def _check_ids(tokenizer_json: str, folder: Path, where: str) -> None:
    """Raise ValueError unless tokenizer_json gives the ids AutoTokenizer gives, from the repo's own files, on each text
    of _dev_texts(), special tokens left out as the model input leaves them out."""
    ours = Tokenizer.from_str(tokenizer_json)
    ours.no_truncation()
    ours.no_padding()
    reference = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
    texts = _dev_texts()
    if not texts:
        raise ValueError(f"{where}: no dev text to check the tokenizer built from vocab.txt on")
    for k, text in enumerate(texts):
        if ours.encode(text, add_special_tokens=False).ids != reference.encode(text, add_special_tokens=False):
            raise ValueError(f"{where}: the tokenizer built from vocab.txt gives other ids than transformers' "
                             f"AutoTokenizer on dev text {k + 1} of {len(texts)}, so {_ANOTHER}")


def _dev_texts() -> list[str]:
    """The non-empty texts the model reads (inputs.segments) of TOKENIZER_CHECK dev chats of the training pools, drawn
    with SEED. Never a test pool."""
    dev = [item for item in pools.read(pools.TRAIN_POOLS) if pools.is_dev(item)]
    drawn = random.Random(SEED).sample(dev, min(TOKENIZER_CHECK, len(dev)))
    return [text for item in drawn for text in dataclasses.astuple(segments(item)) if text]


# The items and the targets

def split() -> tuple[list[Item], list[Item], dict[str, Consensus]]:
    """The training items, the dev items, and each one's consensus by item id (the module's docstring). Both lists keep
    pool order, and each item names its pool in meta["pool"]."""
    train, dev, consensus, _ = _split()
    return train, dev, consensus


def _split() -> tuple[list[Item], list[Item], dict[str, Consensus], int]:
    """split, and how many items of the training pools it left out for having no vote."""
    items = pools.read(pools.TRAIN_POOLS)
    consensus = votes.voted(items)
    kept = [item for item in items if item.item_id in consensus]
    in_dev = [pools.is_dev(item) for item in kept]
    return ([item for item, dev in zip(kept, in_dev) if not dev], [item for item, dev in zip(kept, in_dev) if dev],
            consensus, len(items) - len(kept))


def targets(items: Sequence[Item], consensus: dict[str, Consensus]) -> tuple[np.ndarray, np.ndarray]:
    """Each item's soft targets, in items' order: the main label's vote shares, float32 [n, 5] in MAIN_LABELS' order,
    and the flag's, float32 [n, 2] in COMMERCIAL's order (no, yes)."""
    main = np.array([consensus[item.item_id].main_shares for item in items], dtype=np.float64)
    yes = np.array([consensus[item.item_id].commercial_share for item in items], dtype=np.float64)
    return (main.reshape(-1, len(MAIN_LABELS)).astype(np.float32),
            np.stack([1 - yes, yes], axis=1).reshape(-1, len(COMMERCIAL)).astype(np.float32))


def _loss(main_logits: Tensor, commercial_logits: Tensor, main_targets: Tensor, commercial_targets: Tensor) -> Tensor:
    """The soft cross-entropy of each head against its vote shares, averaged over the batch, summed over the heads."""
    return F.cross_entropy(main_logits, main_targets) + F.cross_entropy(commercial_logits, commercial_targets)


# Training

def _schedule(total: int) -> Callable[[int], float]:
    """The rate's multiplier at step s (from 0) of total steps: up in a straight line over the first tenth of the steps
    (rounded up), reaching 1 at the last of them, then down in a straight line to 1 / (total - warmup) at the last
    step."""
    warmup = math.ceil(total / 10)      # total / 10, not 0.1 * total: 0.1 * 30 is 3.0000000000000004
    return lambda step: min((step + 1) / warmup, (total - step) / max(1, total - warmup))


def _tensors(feeds: dict[str, np.ndarray], rows: np.ndarray, device: torch.device) -> list[Tensor]:
    """feeds' rows as tensors on device, in INPUTS order, cut to the longest of them. Encoder.batch pads at the end,
    so the cut drops padding only."""
    width = int(feeds["attention_mask"][rows].sum(1).max())
    return [torch.from_numpy(feeds[name][rows, :width]).to(device) for name in INPUTS]


def _main_labels(net: nn.Module, feeds: dict[str, np.ndarray], device: torch.device) -> list[str]:
    """The net's main label (the argmax) for each row of feeds, EVAL_BATCH rows at a time in eval mode; the net is left
    in the mode it was in."""
    training, labels = net.training, []
    net.eval()
    with torch.no_grad():
        for start in range(0, len(feeds["input_ids"]), EVAL_BATCH):
            rows = np.arange(start, min(start + EVAL_BATCH, len(feeds["input_ids"])))
            main, _ = net(*_tensors(feeds, rows, device))
            labels += [MAIN_LABELS[k] for k in main.argmax(1).tolist()]
    net.train(training)
    return labels


def _dev_kappa(net: nn.Module, feeds: dict[str, np.ndarray], voted: dict[int, str], device: torch.device) -> float:
    """The float net's main-label kappa against voted, the voted main label of each dev row that has one."""
    labels = _main_labels(net, feeds, device)
    return cohen_kappa(list(voted.values()), [labels[row] for row in voted])


def fit(base: Base3, train: Sequence[Item], dev: Sequence[Item], consensus: dict[str, Consensus], lr: float) -> Fit:
    """A network of base trained on train at rate lr for MAX_EPOCHS[base.candidate] epochs (the module's docstring),
    with the weights of the epoch with the best dev kappa. Raises ValueError for no training item, and for no dev item
    with a voted main label, since then no epoch could be chosen."""
    if not train:
        raise ValueError("no training item to fit on")
    voted = {row: consensus[item.item_id].main for row, item in enumerate(dev)
             if consensus[item.item_id].main is not None}
    if not voted:
        raise ValueError("no dev item has a voted main label, so no epoch or learning rate can be chosen")
    device, encoder = _device(), Encoder(base.tokenizer_json)
    train_feeds, dev_feeds = encoder.batch(train), encoder.batch(dev)
    main_targets, commercial_targets = targets(train, consensus)
    epochs = MAX_EPOCHS[base.candidate]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEED)        # the heads' first weights and the dropout, the same for every rate
        net = base.make_net().to(device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _schedule(epochs * math.ceil(len(train) / BATCH)))
        order = np.random.default_rng(SEED)     # each epoch's order, the same for every rate
        kappas: list[float] = []
        best_epoch, best_state = 0, None
        for epoch in range(1, epochs + 1):
            net.train()
            shuffled = order.permutation(len(train))
            for start in range(0, len(train), BATCH):
                rows = shuffled[start:start + BATCH]
                main, commercial = net(*_tensors(train_feeds, rows, device))
                loss = _loss(main, commercial, torch.from_numpy(main_targets[rows]).to(device),
                             torch.from_numpy(commercial_targets[rows]).to(device))
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
            kappas.append(_dev_kappa(net, dev_feeds, voted, device))
            if best_state is None or kappas[-1] > kappas[best_epoch - 1]:
                best_epoch = epoch
                best_state = {name: tensor.detach().to("cpu", copy=True) for name, tensor in net.state_dict().items()}
    net = net.cpu()
    net.load_state_dict(best_state)
    return Fit(net.eval(), lr, best_epoch, kappas)


def choose(fits: dict[float, Fit]) -> Fit:
    """The fit with the best dev kappa, each at its best epoch; the smaller rate on a tie."""
    best = None
    for lr in sorted(fits):
        if best is None or fits[lr].dev_kappa > best.dev_kappa:
            best = fits[lr]
    if best is None:
        raise ValueError("no fit to choose from")
    return best


# The written file's scores

def dev_scores(model: ModelFile, dev: Sequence[Item], consensus: dict[str, Consensus]) -> dict:
    """The model file's scores on dev, from the labels it gives (model.predict, which runs B's and C's 8-bit graphs one
    message per run):

    - n and kappa_main: the dev items with a voted main label, and the kappa of the file's main labels with those;
    - n_commercial and kappa_commercial: the same for the flag, over the dev items with a voted flag;
    - context: over the same items as kappa_main, three groups by what the voters saw before the target that the
      model does not read (design: what the shorter context costs on follow-ups), each with its n, kappa_main, and
      target_cut, how many of its targets the 160-token rule cut (over 108 tokens), which decides no group:
      opener, the target is the chat's first user turn; follow_up_whole, the turns before the target are the previous
      user message, alone or with the assistant reply right before the target, and the rule cut neither;
      follow_up_cut, every other follow-up: a turn before the previous user message (the voters read up to 10), or
      that message or the reply cut to fit.

    A kappa over no item is None."""
    return _scores(model, dev, consensus, model.predict(dev))


def _scores(model: ModelFile, dev: Sequence[Item], consensus: dict[str, Consensus],
            predictions: Sequence[Prediction]) -> dict:
    main, flag = [], []
    context: dict[str, list[tuple[str, str]]] = {group: [] for group in CONTEXTS}
    target_cut = dict.fromkeys(CONTEXTS, 0)
    for item, prediction in zip(dev, predictions, strict=True):
        voted = consensus[item.item_id]
        if voted.main is not None:
            main.append((voted.main, prediction.main))
            group, cut = _context(model.encoder, item)
            context[group].append((voted.main, prediction.main))
            target_cut[group] += cut
        if voted.commercial is not None:
            flag.append((COMMERCIAL[int(voted.commercial)], COMMERCIAL[int(prediction.commercial)]))
    return {"n": len(main), "n_commercial": len(flag), "kappa_main": _kappa(main), "kappa_commercial": _kappa(flag),
            "context": {group: {"n": len(pairs), "kappa_main": _kappa(pairs), "target_cut": target_cut[group]}
                        for group, pairs in context.items()}}


def _context(encoder: Encoder, item: Item) -> tuple[str, bool]:
    """The item's context group (dev_scores), and whether the 160-token rule cut its target."""
    parts, kinds = segments(item), encoder.encode(item).token_type_ids
    # What the rule kept: [CLS] T' [SEP] have token type 0, and U' [SEP] A' [SEP] type 1. Encoded.cut alone cannot say
    # which segment lost tokens; _ids is the encoder's own tokenization, without the rule.
    target_cut = kinds.count(0) - 2 < len(encoder._ids(parts.target))
    before = [turn.role for turn in item.turns[:-1]]
    if "user" not in before:
        return "opener", target_cut
    context_cut = kinds.count(1) - 2 < len(encoder._ids(parts.previous_user)) + len(encoder._ids(parts.assistant_tail))
    whole = before in (["user"], ["user", "assistant"]) and not context_cut
    return ("follow_up_whole" if whole else "follow_up_cut"), target_cut


def _kappa(pairs: Sequence[tuple[str, str]]) -> float | None:
    """The kappa of the (voted, said) pairs; None for no pair."""
    return cohen_kappa(*map(list, zip(*pairs))) if pairs else None


# A run

def run(candidate: str, version: int = 3, say: Callable[[str], None] | None = None) -> dict:
    """Train the candidate on the split at each rate of LR_GRID, choose a rate, write its model file
    (export.write_candidate) and the record beside it, data/models/v<version>-candidate-<X>.json, and return the record:
    candidate, base, base_revision, licence; the file's sha256, its payload's (onnx_sha256) and its bytes; the chosen lr
    and epoch, and each rate's best dev kappa (dev_kappa_by_lr); the file's dev scores (dev), the digest of the dev
    labels they were scored against (dev_labels_sha256, votes.labels_sha256 of the dev items' voted_rows, which v3-pick
    checks across the candidates and against the labels as they are then) and the graph optimization of the session that
    gave them (graph_optimization: model_file.GRAPH_OPTIMIZATION in onnxruntime-web's words, basic); the share of dev
    items whose main label the file and the float network agree on (quantization_agreement); train_n; and left_out, the
    items with no vote.

    say, if given, gets the printout line by line as the run goes. Raises ValueError, before fetching anything, for a
    candidate not in CANDIDATES, a version that is not a whole number from 1, a version that evaluation has recorded
    (its candidates are fixed), and a candidate whose file is in data/models/ already, since a candidate file is never
    rewritten (export.write_candidate would refuse other bytes only after the training); and as fetch, fit and
    export.write_candidate do."""
    say = say or (lambda line: None)
    _check_candidate(candidate)
    if type(version) is not int or version < 1:
        raise ValueError(f"version {version!r}: a classifier version is a whole number from 1")
    recorded = store.recorded_sha256(version)
    if recorded is not None:
        raise ValueError(f"version {version} is recorded in {store.reports_dir() / f'v{version}'} with model sha256 "
                         f"{recorded}, so its candidates are fixed: train version {version + 1}")
    written = store.data_dir() / "models" / f"v{version}-candidate-{candidate}.bin"
    if written.exists():
        raise ValueError(f"{_shown_path(written)} exists, and a candidate file is never rewritten: delete it only if "
                         f"it was never used, then train again; otherwise train version {version + 1}")
    base = fetch(candidate)
    say(f"Base: {base.repo} at revision {base.revision}, licence {base.licence}. Training on {_device().type}.")
    train, dev, consensus, left_out = _split()
    names = list(pools.TRAIN_POOLS)
    say(f"Split: {len(train):,} training and {len(dev):,} dev items of {', '.join(names[:-1])} and {names[-1]}; "
        f"{left_out:,} items with no vote left out.")
    say("Dev main-label kappa of the float network after each epoch:")
    fits = {}
    for lr in LR_GRID[candidate]:
        fits[lr] = fitted = fit(base, train, dev, consensus, lr)
        say(f"  lr {lr:g}: {', '.join(f'{kappa:.3f}' for kappa in fitted.dev_kappa_by_epoch)}; best "
            f"{fitted.dev_kappa:.3f} at epoch {fitted.best_epoch}")
    chosen = choose(fits)
    say(_chose_line(fits, chosen))
    # A's 8-bit module exports int8 rows and per-row scales as they are; export.quantize is for B's and C's float graph.
    onnx_bytes = (export.to_onnx(chosen.net.quantized()) if candidate == "A"
                  else export.quantize(export.to_onnx(chosen.net)))
    path = export.write_candidate(version, candidate, onnx_bytes, base=base.repo, base_revision=base.revision,
                                  tokenizer_json=base.tokenizer_json)
    model = model_file.read_model(path)
    predictions = model.predict(dev)
    scores = _scores(model, dev, consensus, predictions)
    in_float = _main_labels(chosen.net, Encoder(base.tokenizer_json).batch(dev), torch.device("cpu"))
    agreement = sum(prediction.main == label for prediction, label in zip(predictions, in_float)) / len(dev)
    record = {"candidate": candidate, "base": base.repo, "base_revision": base.revision, "licence": base.licence,
              "sha256": model.sha256, "onnx_sha256": model.header["onnx"]["sha256"], "bytes": model.size,
              "lr": chosen.lr, "epoch": chosen.best_epoch,
              "dev_kappa_by_lr": {f"{lr:g}": fitted.dev_kappa for lr, fitted in fits.items()},
              "dev": scores, "dev_labels_sha256": votes.labels_sha256(votes.voted_rows(dev, consensus)),
              "graph_optimization": _web_level(model_file.GRAPH_OPTIMIZATION),
              "quantization_agreement": agreement, "train_n": len(train), "left_out": left_out}
    sidecar = path.with_suffix(".json")
    with store._replacing(sidecar) as tmp:
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    say(f"The 8-bit file on dev: main kappa {_shown_kappa(scores['kappa_main'])} on {scores['n']:,} items with a voted "
        f"main label; Commercial kappa {_shown_kappa(scores['kappa_commercial'])} on {scores['n_commercial']:,} with a "
        "voted flag.")
    say("  Main kappa by context:")
    for group, name in CONTEXTS.items():
        found = scores["context"][group]
        say(f"    {name}: none" if not found["n"] else
            f"    {name}: {_shown_kappa(found['kappa_main'])} on {found['n']:,} ({found['target_cut']:,} with the "
            "target cut)")
    say(f"Quantization agreement: the 8-bit file and the float network give the same main label on {agreement:.1%} of "
        f"the {len(dev):,} dev items.")
    say(f"Wrote {_shown_path(path)} ({model.size:,} bytes) and {_shown_path(sidecar)}.")
    return record


def _chose_line(fits: dict[float, Fit], chosen: Fit) -> str:
    """The printout's line for the chosen rate: its epoch and dev kappa, then the runner-up's rate and kappa (choose
    over the other rates), both kappas to 5 decimals, since at 3 a near tie reads as a tie. It says "a tie, so the
    smaller rate" only when the two kappas are exactly equal; with one rate there is no runner-up."""
    line = f"Chose lr {chosen.lr:g}, epoch {chosen.best_epoch}: the best dev kappa, {chosen.dev_kappa:.5f}"
    others = {lr: fitted for lr, fitted in fits.items() if fitted is not chosen}
    if not others:
        return line + "."
    runner = choose(others)
    tie = ", a tie, so the smaller rate" if runner.dev_kappa == chosen.dev_kappa else ""
    return f"{line}; next, lr {runner.lr:g} at {runner.dev_kappa:.5f}{tie}."


def _web_level(level) -> str:
    """An onnxruntime graph optimization level as onnxruntime-web names it, as bench.json names the page's: the
    record's graph_optimization, the level of model_file's sessions (GRAPH_OPTIMIZATION), which gave its dev scores.
    ORT_ENABLE_BASIC is basic, ORT_DISABLE_ALL disabled."""
    return "disabled" if level.name == "ORT_DISABLE_ALL" else level.name.removeprefix("ORT_ENABLE_").lower()


def _shown_kappa(kappa: float | None) -> str:
    return "none" if kappa is None else f"{kappa:.3f}"


def _shown_path(path: Path) -> Path:
    """path from the repo root when it is in the repo, so that the printout names no machine path."""
    return path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path
