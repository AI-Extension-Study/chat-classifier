# test_v3_train.py: training v3's candidates on the vote shares (v3/train.py) and the v3-train command. The pools are
# toy chats frozen in the temporary data folder conftest.py makes, and the votes come from a monkeypatched
# votes.voted. The bases are toys: helpers' tokenizer with random vectors for A, and helpers.toy_bert for B and C, saved
# as a Hub folder where fetch's own checks are tested. Nothing is downloaded (an autouse fixture makes every Hub call
# fail), and training runs on the CPU.
import dataclasses
import hashlib
import io
import json
import logging
import math
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers.models import BPE

from chatcls import cli, embed, store
from chatcls.items import Item, Turn
from chatcls.stats import cohen_kappa
from chatcls.v3 import export, jobs, model_file, nets, pools, train, votes
from chatcls.v3.inputs import Encoder
from chatcls.v3.labels import MAIN_LABELS, Consensus, Vote, consensus
from chatcls.v3.model_file import INPUTS
from helpers import TOKENS, VOCAB, toy_bert, toy_tokenizer, v3_query, v3_synthetic
from test_v3_samples import trap
from test_v3_votes import finished_votes, open_batch, settle, six_pools

SO, MC, NV, FL, EA = MAIN_LABELS
TOKENIZER_JSON = toy_tokenizer().to_str()
# A toy chat's target names its labels: its first word the main label, and "a" after it Commercial yes.
WORD = dict(zip(MAIN_LABELS, ("the", "cat", "sat", "on", "mat")))
YES = "a"
# A follow-up's context: words the toy vocabulary lacks, so [UNK] only, which names no label.
CONTEXT = (Turn("user", "hello there"), Turn("assistant", "hi how can i help"))
QUIETED = ("torch", "onnxscript", "transformers", "")      # "" is the root logger, where onnxruntime's quantizer logs
DEVICE = train._device      # the real one, which the autouse fixture replaces


@pytest.fixture(autouse=True)
def _offline_on_the_cpu(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a test reached the Hugging Face Hub")

    for module in (train, embed):
        monkeypatch.setattr(module, "model_info", refuse)
        monkeypatch.setattr(module, "snapshot_download", refuse)
    # train._device, not torch.backends.mps.is_available: torch.export and transformers read that one's __wrapped__.
    monkeypatch.setattr(train, "_device", lambda: torch.device("cpu"))


# The toy chats and their votes

def target(main: str, commercial: bool, first: str = "") -> str:
    return " ".join(word for word in (first, WORD[main], YES if commercial else "") if word)


def pair(k: int) -> tuple[str, bool]:
    """The k-th of the ten label pairs, so that every pool cycles through all of them."""
    return MAIN_LABELS[k % 5], k % 10 >= 5


def chat(k: int, text: str, context: tuple[Turn, ...] = ()) -> Item:
    """WildChat message k, by user<k>: context, then text."""
    return Item(f"wc-h{k}-0", "wildchat", "chatgpt", (*context, Turn("user", text)),
                meta={"hashed_ip": f"user{k}", "conversation_hash": f"h{k}", "country": "United States"})


def agree(item_id: str, main: str, commercial: bool) -> Consensus:
    return consensus([Vote(item_id, voter, main, commercial) for voter in ("deepseek", "haiku")])


def votes_for(item_id: str, *labels: tuple[str, bool]) -> Consensus:
    """The consensus of deepseek's, haiku's and sonnet's votes, in that order, as many as labels gives."""
    voters = ("deepseek", "haiku", "sonnet")
    return consensus([Vote(item_id, voter, main, flag) for voter, (main, flag) in zip(voters, labels)])


@dataclass
class Toy:
    pools: dict[str, list[Item]]
    table: dict[str, Consensus]

    def ids(self, names) -> list[str]:
        return [item.item_id for name in names for item in self.pools[name]]


def toy_pools(n_users: int = 300, n_queries: int = 40, n_cells: int = 40, mark: str | None = None,
              upper: bool = False, long_every: int | None = None) -> Toy:
    """Freeze the three training pools and the three test pools with toy chats, and return them with two agreeing
    votes on each, test chats included. Every third WildChat message is a follow-up after CONTEXT.

    With mark, each dev chat's target starts with that word and no training chat has it: WildChat users and synthetic
    cells are units chosen before their text, so the mark follows pools.is_dev; a query's text is its unit, so every
    query is drawn to be a training one. With upper, every other WildChat target is in capitals. With long_every,
    every so many WildChat targets say their words 60 times, over the 108 tokens a target keeps; the same words in the
    same shares pool as before, so the labels stay as easy to learn."""
    made = {name: [] for name in (*pools.TRAIN_POOLS, *pools.TEST_POOLS)}
    labels = {}
    for side, offset in (("train", 0), ("test", 100_000)):
        wildchat_pool, search_pool, synthetic_pool = (pools.TRAIN_POOLS if side == "train" else pools.TEST_POOLS)
        for k in range(n_users):
            main, commercial = pair(k)
            item = chat(offset + k, "", CONTEXT if k % 3 == 0 else ())
            first = mark if mark and side == "train" and pools.is_dev(item) else ""
            text = target(main, commercial, first)
            text = " ".join([text] * 60) if long_every and k % long_every == 1 else text
            item = chat(offset + k, text.upper() if upper and k % 2 else text, item.turns[:-1])
            made[wildchat_pool].append(item)
            labels[item.item_id] = (main, commercial)
        for k in range(n_queries):
            main, commercial = pair(k)
            for j in range(100):
                item = v3_query("nq", offset + k, text=f"{target(main, commercial)} q{offset + k}x{j}")
                if not (mark and pools.is_dev(item)):
                    break
            made[search_pool].append(item)
            labels[item.item_id] = (main, commercial)
        for k in range(n_cells):
            main, commercial = pair(k)
            cell = f"v3{'tr' if side == 'train' else 'te'}{k:05d}"
            platform = ("chatgpt", "gemini", "claude", "ai_mode")[k % 4]
            item = v3_synthetic(cell, platform, main, commercial)
            first = mark if mark and side == "train" and pools.is_dev(item) else ""
            item = v3_synthetic(cell, platform, main, commercial, text=target(main, commercial, first))
            made[synthetic_pool].append(item)
            labels[item.item_id] = (main, commercial)
    for name, items in made.items():
        store.freeze_pool(name, items)
    return Toy(made, {item_id: agree(item_id, *label) for item_id, label in labels.items()})


def finished_jobs() -> None:
    """The label jobs over the pools toy_pools froze, finished (test_v3_votes.finished_votes), as v3-train needs them
    before it starts. Training reads its votes from Votes, which answers votes.voted."""
    finished_votes(pools.read([*pools.TEST_POOLS, *pools.TRAIN_POOLS]))


class Votes:
    """votes.voted answered from table (item id to Consensus), recording every item it is asked about."""

    def __init__(self, monkeypatch, table: dict[str, Consensus]):
        self.table, self.asked = table, []
        monkeypatch.setattr(votes, "voted", self.voted)

    def voted(self, items):
        self.asked += [item.item_id for item in items]
        return {item.item_id: self.table[item.item_id] for item in items if item.item_id in self.table}


# The toy bases

def static_base(dims: int = 8, seed: int = 1) -> embed.Base:
    """Base A as embed.fetch_base gives it, with random vectors over helpers' 12 tokens."""
    vectors = np.random.default_rng(seed).standard_normal((len(TOKENS), dims)).astype(np.float32)
    return embed.Base(train.CANDIDATES["A"], TOKENIZER_JSON, vectors, "mit", train.REVISIONS["A"])


@pytest.fixture
def toy_a(monkeypatch):
    """embed.fetch_base answers potion-base-8M with the toy static base."""
    base = static_base()

    def fetch_base(repo_id):
        assert repo_id == "minishlab/potion-base-8M"
        return base

    monkeypatch.setattr(embed, "fetch_base", fetch_base)
    return base


def bert_base(candidate: str = "B") -> train.Base3:
    """A transformer candidate over the toy BERT, as fetch would give it."""
    return train.Base3(candidate, train.CANDIDATES[candidate], train.REVISIONS[candidate], "apache-2.0", TOKENIZER_JSON,
                       lambda: nets.TransformerNet(toy_bert()))


def static_net(base: embed.Base, seed: int) -> nets.StaticNet:
    """The static net over base's vectors, its rows and heads drawn from seed, in eval mode."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = nets.StaticNet(base.vectors, Encoder(base.tokenizer_json).special.values())
        with torch.no_grad():
            net.embedding.weight.add_(torch.randn_like(net.embedding.weight))
    return net.eval()


def main_labels(net, items) -> list[str]:
    """The float net's main label for each item, batched."""
    feeds = Encoder(TOKENIZER_JSON).batch(items)
    with torch.no_grad():
        main, _ = net.eval()(*(torch.from_numpy(feeds[name]) for name in INPUTS))
    return [MAIN_LABELS[k] for k in main.argmax(1).tolist()]


def candidate_path(candidate: str, suffix: str = ".bin"):
    return store.data_dir() / "models" / f"v3-candidate-{candidate}{suffix}"


SIDECAR_KEYS = {"candidate", "base", "base_revision", "licence", "sha256", "onnx_sha256", "bytes", "lr", "epoch",
                "dev_kappa_by_lr", "dev", "dev_labels_sha256", "graph_optimization", "quantization_agreement",
                "train_n", "left_out"}


# The targets and the loss

def test_soft_targets_are_the_vote_shares(monkeypatch, toy_a):
    items = [chat(k, "on") for k in range(4)]
    table = {
        items[0].item_id: votes_for(items[0].item_id, (FL, True), (FL, False)),
        items[1].item_id: votes_for(items[1].item_id, (NV, True), (FL, True), (NV, False)),
        items[2].item_id: votes_for(items[2].item_id, (SO, False)),
        items[3].item_id: votes_for(items[3].item_id, (MC, False), (EA, True), (MC, True)),
    }
    main, commercial = train.targets(items[::-1], table)
    assert (main.dtype, commercial.dtype, main.shape, commercial.shape) == (np.float32, np.float32, (4, 5), (4, 2))
    # In the items' order: each label's share of the item's votes, and the flag's no and yes.
    np.testing.assert_allclose(main, [[0, 2 / 3, 0, 0, 1 / 3], [1, 0, 0, 0, 0], [0, 0, 2 / 3, 1 / 3, 0],
                                      [0, 0, 0, 1, 0]], rtol=0, atol=1e-7)
    np.testing.assert_allclose(commercial, [[1 / 3, 2 / 3], [1, 0], [1 / 3, 2 / 3], [0.5, 0.5]], rtol=0, atol=1e-7)
    # The loss: soft cross-entropy on each head, averaged over the batch, then summed over the two heads.
    z_main = torch.tensor([[2.0, -1.0, 0.5, 0.0, 1.0], [0.1, 0.2, 0.3, 0.4, 0.5], [-2.0, 0.0, 3.0, 1.0, 0.0],
                           [0.0, 0.0, 0.0, 0.0, 0.0]])
    z_commercial = torch.tensor([[0.3, -0.2], [1.0, 2.0], [0.0, 0.5], [-1.0, -1.0]])
    t_main, t_commercial = torch.from_numpy(main), torch.from_numpy(commercial)
    want = (-(t_main * z_main.log_softmax(-1)).sum(-1).mean()
            - (t_commercial * z_commercial.log_softmax(-1)).sum(-1).mean())
    torch.testing.assert_close(train._loss(z_main, z_commercial, t_main, t_commercial), want)
    # fit trains on those targets: each epoch hands the loss every training item's shares once, in batches of 32.
    toy = toy_pools(n_users=60, n_queries=10, n_cells=10)
    first = toy.ids([pools.WILDCHAT_TRAIN])[:6]
    split_votes = [((FL, True), (FL, False)), ((NV, True), (FL, True), (NV, False)), ((SO, False),),
                   ((MC, False), (EA, True), (MC, True)), ((EA, True), (EA, False)), ((NV, False),)]
    for item_id, labels in zip(first, split_votes):
        toy.table[item_id] = votes_for(item_id, *labels)
    Votes(monkeypatch, toy.table)
    train_items, dev, voted = train.split()
    calls, loss = [], train._loss

    def recording(z_main, z_commercial, t_main, t_commercial):
        calls.append((t_main.detach().cpu().numpy(), t_commercial.detach().cpu().numpy()))
        return loss(z_main, z_commercial, t_main, t_commercial)

    monkeypatch.setattr(train, "_loss", recording)
    train.fit(train.fetch("A"), train_items, dev, voted, 1e-2)
    steps = math.ceil(len(train_items) / 32)
    assert len(calls) == train.MAX_EPOCHS["A"] * steps and len(train_items) % 32       # the last batch is short
    assert [len(t) for t, _ in calls[:steps]] == [32] * (steps - 1) + [len(train_items) % 32]
    want_main, want_commercial = train.targets(train_items, voted)
    assert len({tuple(row) for row in want_main}) > 2           # the shares differ from item to item
    for epoch in range(train.MAX_EPOCHS["A"]):
        batches = calls[epoch * steps:(epoch + 1) * steps]
        for got, want in ((np.concatenate([t for t, _ in batches]), want_main),
                          (np.concatenate([t for _, t in batches]), want_commercial)):
            assert sorted(map(tuple, got.tolist())) == sorted(map(tuple, want.tolist()))


# What training reads

class Recording(nets.StaticNet):
    """The static net, keeping for each forward pass whether it was in training mode and whether its ids held mark."""

    def __init__(self, base: embed.Base, mark: int, seen: list):
        super().__init__(base.vectors, Encoder(base.tokenizer_json).special.values())
        self.mark, self.seen = mark, seen

    def forward(self, input_ids, attention_mask, token_type_ids):
        self.seen.append((self.training, bool((input_ids == self.mark).any())))
        return super().forward(input_ids, attention_mask, token_type_ids)


def test_training_reads_no_test_pool_and_the_file_never_sees_dev(monkeypatch, toy_a):
    # Every dev chat's target starts with "dog", and no training chat holds it.
    toy = toy_pools(mark="dog")
    asked = trap(monkeypatch, pools.TEST_POOLS)           # a read of a test pool raises
    voter = Votes(monkeypatch, toy.table)                # which knows the test chats' votes too
    seen = []
    base = train.fetch("A")
    monkeypatch.setattr(train, "fetch", lambda candidate: dataclasses.replace(
        base, make_net=lambda: Recording(toy_a, VOCAB["dog"], seen)))
    record = train.run("A")
    assert set(asked) == set(pools.TRAIN_POOLS)
    assert sorted(voter.asked) == sorted(toy.ids(pools.TRAIN_POOLS))
    train_items, dev, voted = train.split()
    assert dev and all(item.turns[-1].text.startswith("dog ") for item in dev)
    assert not any("dog" in item.turns[-1].text for item in train_items)
    # No training batch held a dev chat, through every rate and epoch and no refit after the choice; dev was read in
    # eval mode only, for the kappas.
    trained = [held for training, held in seen if training]
    steps = math.ceil(len(train_items) / 32) * train.MAX_EPOCHS["A"] * len(train.LR_GRID["A"])
    assert len(trained) == steps and not any(trained)
    assert any(held for training, held in seen if not training)
    # The record's dev scores are the written file's.
    model = model_file.read_model(candidate_path("A"))
    assert record["dev"] == train.dev_scores(model, dev, voted) and record["train_n"] == len(train_items)


def test_items_without_votes_are_left_out_and_counted(monkeypatch, toy_a):
    toy = toy_pools()
    everything = [item for name in pools.TRAIN_POOLS for item in toy.pools[name]]
    dev_ids = {item.item_id for item in everything if pools.is_dev(item)}
    # Four chats have no vote, two of them in dev. A chat whose two voters split, with no decider yet, has no voted
    # label but does have votes: it stays, and trains on its shares.
    unvoted = [*sorted(dev_ids)[:2], *sorted(set(toy.ids(pools.TRAIN_POOLS)) - dev_ids)[:2]]
    for item_id in unvoted:
        del toy.table[item_id]
    undecided = sorted(set(toy.ids(pools.TRAIN_POOLS)) - set(unvoted) - dev_ids)[0]
    toy.table[undecided] = votes_for(undecided, (FL, False), (NV, True))
    assert toy.table[undecided].main is None
    Votes(monkeypatch, toy.table)
    train_items, dev, voted = train.split()
    kept = [item for item in everything if item.item_id not in unvoted]
    assert [item.item_id for item in train_items] == [item.item_id for item in kept if item.item_id not in dev_ids]
    assert [item.item_id for item in dev] == [item.item_id for item in kept if item.item_id in dev_ids]
    assert undecided in {item.item_id for item in train_items} and not set(unvoted) & set(voted)
    assert all(item.meta["pool"] in pools.TRAIN_POOLS for item in train_items + dev)
    record = train.run("A")
    assert (record["left_out"], record["train_n"]) == (4, len(train_items))


# Choosing the rate and the epoch

def test_the_learning_rate_is_chosen_by_dev_kappa_and_a_tie_takes_the_smaller(monkeypatch, toy_a):
    assert train.LR_GRID == {"A": (1e-3, 3e-3, 1e-2), "B": (2e-5, 5e-5, 1e-4), "C": (2e-5, 5e-5, 1e-4)}
    assert (train.MAX_EPOCHS, train.BATCH, train.SEED) == ({"A": 8, "B": 4, "C": 4}, 32, 20261204)

    def made(lr, kappas, net=None):
        return train.Fit(net, lr, kappas.index(max(kappas)) + 1, list(kappas))

    # 3e-3 and 1e-2 tie at 0.8 at their best epochs: the smaller wins, in whatever order the fits come.
    fits = {1e-2: made(1e-2, [0.6, 0.8]), 1e-3: made(1e-3, [0.5, 0.7]), 3e-3: made(3e-3, [0.8, 0.6])}
    assert train.choose(fits) is fits[3e-3] and train.choose(dict(reversed(fits.items()))) is fits[3e-3]
    assert fits[3e-3].dev_kappa == 0.8
    fits[1e-2] = made(1e-2, [0.6, 0.8 + 1e-9])
    assert train.choose(fits) is fits[1e-2]
    # run fits every rate of the grid, each from the same split, and writes the one choose picks.
    toy = toy_pools()
    Votes(monkeypatch, toy.table)
    split = train.split()
    script = {1e-3: [0.5, 0.7, 0.6], 3e-3: [0.8, 0.6, 0.8], 1e-2: [0.4, 0.8, 0.7]}
    fitted = {}

    def fake_fit(base, train_items, dev, voted, lr):
        assert (train_items, dev, voted) == split and base.candidate == "A"
        fitted[lr] = made(lr, script[lr], static_net(toy_a, seed=round(lr * 1e4)))
        return fitted[lr]

    monkeypatch.setattr(train, "fit", fake_fit)
    record = train.run("A")
    assert sorted(fitted) == sorted(train.LR_GRID["A"])
    assert (record["lr"], record["epoch"]) == (3e-3, 1)
    assert record["dev_kappa_by_lr"] == {"0.001": 0.7, "0.003": 0.8, "0.01": 0.8}
    # The file holds the chosen net's 8-bit module, and the agreement compares the file with that net in float.
    chosen = fitted[3e-3].net
    model = model_file.read_model(candidate_path("A"))
    assert model.onnx_bytes == export.to_onnx(chosen.quantized())
    assert model.onnx_bytes != export.to_onnx(fitted[1e-2].net.quantized())
    dev = split[1]
    from_file = [prediction.main for prediction in model.predict(dev)]
    assert record["quantization_agreement"] == sum(map(str.__eq__, from_file, main_labels(chosen, dev))) / len(dev)
    # Both come from the file's own labels, which on this toy are the float net's. A file that says social_other on
    # every chat scores kappa 0, and agrees with the float net only where that says social_other too.
    read_model = model_file.read_model

    def saying_social_other(path):
        model = read_model(path)
        predict = model.predict
        model.predict = lambda items, batch_size=64: [dataclasses.replace(prediction, main=SO)
                                                      for prediction in predict(items, batch_size)]
        return model

    monkeypatch.setattr(model_file, "read_model", saying_social_other)
    candidate_path("A").unlink()            # a run never rewrites a candidate file
    candidate_path("A", ".json").unlink()
    record = train.run("A")
    in_float = main_labels(chosen, dev)
    assert record["dev"]["kappa_main"] == 0.0 and 0 < in_float.count(SO) < len(dev)
    assert record["quantization_agreement"] == in_float.count(SO) / len(dev)


def test_the_choice_line_names_the_runner_up_and_says_tie_only_on_an_exact_tie(monkeypatch, toy_a):
    # On the real data B printed "a tie going to the smaller rate" for lr 1e-4 at 0.7723768 over lr 5e-5 at 0.7723559,
    # both shown as 0.772. The line gives both kappas to 5 decimals, and says tie only when they are exactly equal.
    toy = toy_pools(n_users=60, n_queries=10, n_cells=10)
    Votes(monkeypatch, toy.table)
    script = {}
    monkeypatch.setattr(train, "fit", lambda base, train_items, dev, voted, lr: train.Fit(
        static_net(toy_a, seed=round(lr * 1e5)), lr, script[lr].index(max(script[lr])) + 1, list(script[lr])))

    def chose(grid, kappas):
        monkeypatch.setitem(train.LR_GRID, "A", grid)
        script.clear()
        script.update(kappas)
        for suffix in (".bin", ".json"):
            candidate_path("A", suffix).unlink(missing_ok=True)
        lines = []
        record = train.run("A", say=lines.append)
        (line,) = [line for line in lines if line.startswith("Chose ")]
        return record["lr"], line

    # B's real pair: the kappas differ in the fifth decimal. Both are printed, and no tie is claimed.
    assert chose((5e-5, 1e-4), {5e-5: [0.7723559], 1e-4: [0.7723768]}) == (
        1e-4, "Chose lr 0.0001, epoch 1: the best dev kappa, 0.77238; next, lr 5e-05 at 0.77236.")
    # An exact tie: the smaller rate, and the line says so.
    assert chose((5e-5, 1e-4), {5e-5: [0.7723768], 1e-4: [0.7723768]}) == (
        5e-5, "Chose lr 5e-05, epoch 1: the best dev kappa, 0.77238; next, lr 0.0001 at 0.77238, a tie, so the smaller "
              "rate.")
    # The runner-up is the best of the other rates at its best epoch, the smaller on a tie between them.
    assert chose((1e-3, 3e-3, 1e-2), {1e-3: [0.5, 0.7], 3e-3: [0.8, 0.6], 1e-2: [0.7, 0.4]}) == (
        3e-3, "Chose lr 0.003, epoch 1: the best dev kappa, 0.80000; next, lr 0.001 at 0.70000.")
    # One rate: no runner-up.
    assert chose((1e-2,), {1e-2: [0.6, 0.65]}) == (1e-2, "Chose lr 0.01, epoch 2: the best dev kappa, 0.65000.")


def test_the_record_names_the_dev_labels_it_was_scored_against(monkeypatch, toy_a):
    toy = toy_pools(n_users=60, n_queries=10, n_cells=10)
    everything = [item for name in pools.TRAIN_POOLS for item in toy.pools[name]]
    dev_ids = sorted(item.item_id for item in everything if pools.is_dev(item))
    train_ids = sorted(item.item_id for item in everything if not pools.is_dev(item))
    # Dev chats whose voters split with no decider yet (labels None), whose decider voted, and with no vote at all.
    toy.table[dev_ids[0]] = votes_for(dev_ids[0], (FL, False), (NV, True))
    toy.table[dev_ids[1]] = votes_for(dev_ids[1], (FL, True), (EA, True), (FL, False))
    del toy.table[dev_ids[2]]
    Votes(monkeypatch, toy.table)
    monkeypatch.setattr(train, "fit", lambda base, train_items, dev, voted, lr: train.Fit(
        static_net(toy_a, seed=1), lr, 1, [0.5]))
    record = train.run("A")
    # A row per dev chat with a vote, [id, main, commercial, main shares, commercial share], sorted by id, hashed as
    # compact JSON. A label the voters split on stays null; a chat with no vote has no row.
    rows = sorted([item_id, found.main, found.commercial, list(found.main_shares), found.commercial_share]
                  for item_id in dev_ids if (found := toy.table.get(item_id)) is not None)
    text = json.dumps(rows, separators=(",", ":"), allow_nan=False)
    assert record.get("dev_labels_sha256") == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert f'["{dev_ids[0]}",null,null,[0.0,0.0,0.5,0.5,0.0],0.5]' in text and dev_ids[2] not in text
    # v3-pick reads the dev labels as they are now through votes.dev_labels_sha256: the same digest, until a dev chat's
    # votes change. A training chat's do not move it.
    assert votes.dev_labels_sha256() == record["dev_labels_sha256"]
    toy.table[train_ids[0]] = votes_for(train_ids[0], (SO, False), (SO, False), (MC, True))
    assert votes.dev_labels_sha256() == record["dev_labels_sha256"]
    toy.table[dev_ids[3]] = votes_for(dev_ids[3], (SO, False), (SO, False), (MC, True))
    assert votes.dev_labels_sha256() != record["dev_labels_sha256"]


def test_the_record_names_the_graph_optimization_its_dev_scores_ran_at(monkeypatch, toy_a):
    toy = toy_pools(n_users=60, n_queries=10, n_cells=10)
    Votes(monkeypatch, toy.table)
    monkeypatch.setattr(train, "fit", lambda base, train_items, dev, voted, lr: train.Fit(
        static_net(toy_a, seed=1), lr, 1, [0.5]))
    levels, session = [], model_file.ort.InferenceSession

    def recording(onnx_bytes, options, **kwargs):
        levels.append(options.graph_optimization_level)
        return session(onnx_bytes, options, **kwargs)

    monkeypatch.setattr(model_file.ort, "InferenceSession", recording)
    level = model_file.ort.GraphOptimizationLevel
    # In onnxruntime-web's words, as bench.json names the page's level: the dev scores came from a session at basic.
    assert model_file.GRAPH_OPTIMIZATION == level.ORT_ENABLE_BASIC
    assert train.run("A").get("graph_optimization") == "basic" and set(levels) == {level.ORT_ENABLE_BASIC}
    # The name is model_file's level, not a string of its own: scored at another level, the record says that one.
    candidate_path("A").unlink()
    monkeypatch.setattr(model_file, "GRAPH_OPTIMIZATION", level.ORT_ENABLE_ALL)
    levels.clear()
    assert train.run("A").get("graph_optimization") == "all" and set(levels) == {level.ORT_ENABLE_ALL}
    assert [train._web_level(each) for each in level.__members__.values()] == ["disabled", "basic", "extended",
                                                                              "layout", "all"]


def test_early_stopping_keeps_the_best_epoch(monkeypatch, toy_a):
    toy = toy_pools(n_users=60, n_queries=10, n_cells=10)
    Votes(monkeypatch, toy.table)
    train_items, dev, voted = train.split()
    base = train.fetch("A")
    # Unscripted, the kept net's dev kappa is the best of the epochs, and it is that net's own.
    fitted = train.fit(base, train_items, dev, voted, 1e-2)
    assert len(fitted.dev_kappa_by_epoch) == train.MAX_EPOCHS["A"] and not fitted.net.training
    assert fitted.dev_kappa == max(fitted.dev_kappa_by_epoch) == fitted.dev_kappa_by_epoch[fitted.best_epoch - 1]
    assert fitted.dev_kappa == cohen_kappa([voted[item.item_id].main for item in dev], main_labels(fitted.net, dev))
    # Seeded with SEED: the same fit again gives the same weights, and another seed gives others.
    weights = fitted.net.state_dict()
    again = train.fit(base, train_items, dev, voted, 1e-2).net.state_dict()
    assert all(torch.equal(again[name], weights[name]) for name in weights)
    with monkeypatch.context() as patched:
        patched.setattr(train, "SEED", train.SEED + 1)
        other = train.fit(base, train_items, dev, voted, 1e-2).net.state_dict()
    assert not all(torch.equal(other[name], weights[name]) for name in weights)
    # Scripted: epochs 3 and 5 tie at the best kappa, and the earlier is kept, with the weights it had then.
    script = [0.1, 0.4, 0.7, 0.6, 0.7, 0.2, 0.65, 0.5]
    states = []

    def scripted(net, *args):
        states.append({name: tensor.detach().cpu().clone() for name, tensor in net.state_dict().items()})
        return script[len(states) - 1]

    monkeypatch.setattr(train, "_dev_kappa", scripted)
    fitted = train.fit(base, train_items, dev, voted, 3e-3)
    assert len(states) == train.MAX_EPOCHS["A"] == len(script)
    assert (fitted.lr, fitted.best_epoch, fitted.dev_kappa_by_epoch, fitted.dev_kappa) == (3e-3, 3, script, 0.7)
    kept = fitted.net.state_dict()
    assert set(kept) == set(states[2]) and all(torch.equal(kept[name], states[2][name]) for name in kept)
    assert not all(torch.equal(kept[name], states[-1][name]) for name in kept)      # training went on after epoch 3


def test_training_is_adamw_with_a_warmup_over_a_tenth_of_the_steps_then_a_linear_decay(monkeypatch, toy_a):
    toy = toy_pools(n_users=60, n_queries=10, n_cells=10)
    Votes(monkeypatch, toy.table)
    train_items, dev, voted = train.split()
    rates, decays = [], []

    class Recorded(torch.optim.AdamW):
        def step(self, closure=None):
            rates.append(self.param_groups[0]["lr"])
            decays.append(self.param_groups[0]["weight_decay"])
            return super().step(closure)

    monkeypatch.setattr(torch.optim, "AdamW", Recorded)
    train.fit(train.fetch("A"), train_items, dev, voted, 1e-2)
    total = train.MAX_EPOCHS["A"] * math.ceil(len(train_items) / 32)
    warmup = math.ceil(total / 10)
    assert total == len(rates) and warmup >= 2 and set(decays) == {0.01}
    # Up over the first tenth of the steps, reaching the rate at the last of them, then down in a straight line.
    want = [1e-2 * min((s + 1) / warmup, (total - s) / (total - warmup)) for s in range(total)]
    assert rates == pytest.approx(want, rel=1e-9, abs=0)
    assert max(rates) == pytest.approx(1e-2) and rates[warmup - 1] == pytest.approx(1e-2)


def test_training_runs_on_mps_when_torch_reports_it_and_on_the_cpu_otherwise(monkeypatch):
    for available, device in ((True, "mps"), (False, "cpu")):
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
        assert DEVICE() == torch.device(device)


# A run

def test_a_toy_run_writes_a_candidate_and_its_record(monkeypatch, toy_a):
    toy = toy_pools()
    Votes(monkeypatch, toy.table)

    def never(onnx_bytes):
        raise AssertionError("A's 8-bit module is written as it is: export.quantize is for B and C")

    monkeypatch.setattr(export, "quantize", never)
    record = train.run("A")
    path, sidecar = candidate_path("A"), candidate_path("A", ".json")
    assert sorted(p.name for p in path.parent.iterdir()) == ["v3-candidate-A.bin", "v3-candidate-A.json"]
    assert json.loads(sidecar.read_text(encoding="utf-8")) == record and set(record) == SIDECAR_KEYS
    data = path.read_bytes()
    model = model_file.read_model(path)
    assert (record["candidate"], record["base"], record["base_revision"], record["licence"]) == (
        "A", "minishlab/potion-base-8M", train.REVISIONS["A"], "mit")
    assert (record["sha256"], record["bytes"]) == (hashlib.sha256(data).hexdigest(), len(data))
    assert record["onnx_sha256"] == model.header["onnx"]["sha256"] == hashlib.sha256(model.onnx_bytes).hexdigest()
    assert (model.header["classifier_version"], model.header["candidate"], model.header["base"],
            model.header["base_revision"]) == (3, "A", "minishlab/potion-base-8M", train.REVISIONS["A"])
    # A's file is its 8-bit module as it is: int8 rows, no activation quantized as it runs.
    assert not model.quantizes_at_run_time
    graph = onnx.load_model_from_string(model.onnx_bytes).graph
    assert any(init.data_type == onnx.TensorProto.INT8 for init in graph.initializer)
    # The toy set is separable, so the file gives every dev chat its voted main label. The flag, which the pick does not
    # read, is nearly learned in the 80 steps of the best rate.
    train_items, dev, voted = train.split()
    assert record["dev"]["kappa_main"] == 1.0 and record["dev"]["kappa_commercial"] > 0.9
    assert record["dev"] == train.dev_scores(model, dev, voted) and record["dev"]["n"] == len(dev)
    assert record["lr"] in train.LR_GRID["A"] and 1 <= record["epoch"] <= train.MAX_EPOCHS["A"]
    assert list(record["dev_kappa_by_lr"]) == ["0.001", "0.003", "0.01"]
    assert record["dev_kappa_by_lr"][f"{record['lr']:g}"] == max(record["dev_kappa_by_lr"].values())
    assert (record["train_n"], record["left_out"], record["quantization_agreement"]) == (len(train_items), 0, 1.0)
    # A candidate file is never rewritten: with the file there, a run stops before it fetches or trains, naming the
    # file and the rule, and leaves the file and its record as they were.
    written = (path.read_bytes(), sidecar.read_bytes())
    monkeypatch.setattr(train, "fetch", lambda candidate: pytest.fail("fetched although v3-candidate-A.bin exists"))
    monkeypatch.setattr(train, "_split", lambda: pytest.fail("split although v3-candidate-A.bin exists"))
    with pytest.raises(ValueError, match="v3-candidate-A.bin exists, and a candidate file is never rewritten: "
                                         "delete it only if it was never used"):
        train.run("A")
    assert (path.read_bytes(), sidecar.read_bytes()) == written
    # Once evaluation records version 3, which fixes its candidates, a run stops before it fetches or trains.
    metrics = store.reports_dir() / "v3" / "metrics.json"
    metrics.parent.mkdir()
    metrics.write_text(json.dumps({"model": {"sha256": record["sha256"]}}), encoding="utf-8")
    monkeypatch.setattr(train, "fetch", lambda candidate: pytest.fail("fetched after version 3 was recorded"))
    with pytest.raises(ValueError, match="version 3 is recorded"):
        train.run("A")
    for candidate, version, match in (("D", 4, "candidate 'D'"), ("A", 0, "version 0"), ("A", True, "version True")):
        with pytest.raises(ValueError, match=match):
            train.run(candidate, version)


def test_a_transformer_candidate_is_quantized_and_scored_one_message_per_run(monkeypatch, capsys):
    toy = toy_pools(n_users=40, n_queries=10, n_cells=10)
    finished_jobs()
    Votes(monkeypatch, toy.table)
    monkeypatch.setattr(train, "fetch", lambda candidate: bert_base(candidate))
    quantized, read, runs = [], [], []
    quantize, read_model = export.quantize, model_file.read_model

    def counting(onnx_bytes):
        quantized.append(onnx_bytes)
        return quantize(onnx_bytes)

    def spying(path):
        model = read_model(path)
        batch = model.encoder.batch

        def recording(items, pad_to=None):
            runs.append((len(items), pad_to))
            return batch(items, pad_to)

        model.encoder.batch = recording
        read.append(model)
        return model

    monkeypatch.setattr(export, "quantize", counting)
    monkeypatch.setattr(model_file, "read_model", spying)
    assert cli.main(["v3-train", "--candidate", "C"]) == 0
    record = json.loads(candidate_path("C", ".json").read_text(encoding="utf-8"))
    assert len(quantized) == 1 and set(record) == SIDECAR_KEYS and record["base"] == train.CANDIDATES["C"]
    (model,) = read
    assert model.quantizes_at_run_time and model.header["candidate"] == "C"
    # The labels that count come from the 8-bit file, one message per run, unpadded, through predict.
    train_items, dev, voted = train.split()
    assert runs == [(1, None)] * len(dev)
    assert record["dev"] == train.dev_scores(model_file.read_model(candidate_path("C")), dev, voted)
    assert 0 <= record["quantization_agreement"] <= 1
    # The exporter's and onnxruntime's log lines are quiet: the printout is the command's own.
    captured = capsys.readouterr()
    assert captured.err == "" and captured.out.startswith("Base: sentence-transformers/all-MiniLM-L6-v2 at revision ")


# The context scores

def test_the_context_scores_split_dev_into_openers_whole_and_cut_follow_ups(tmp_path, monkeypatch):
    # The groups go by what the voters saw that the model does not read. A target over 108 tokens is cut whatever the
    # group, and is counted in its group as target_cut. 200 [UNK]s are more than the 160-token input holds.
    user, reply, long_target, long_text = Turn("user", "hello"), Turn("assistant", "hi"), "the " * 150, "hello " * 200
    openers = [chat(0, "cat"), chat(1, "cat"),
               chat(2, long_target),                                   # the target cut
               chat(3, "cat", (Turn("assistant", "how can i help"),))]  # after a greeting: still the first user turn
    whole = [chat(10, "cat", CONTEXT),                                 # the previous user message and the reply to it
             chat(11, "cat", CONTEXT),
             chat(12, "cat", (user,)),                                 # two user turns in a row: no reply between
             chat(13, long_target, CONTEXT)]                           # the target cut, the context whole
    cut = [chat(20, "cat", (user, Turn("assistant", long_text))),     # the reply cut to fit
           chat(21, "cat", (Turn("user", long_text), reply)),         # the previous user message cut to fit
           chat(22, "cat", (Turn("user", "earlier"), reply, *CONTEXT)),  # an earlier exchange before an uncut one
           chat(23, long_target, (Turn("user", "first"), user)),      # a user turn before the previous one
           chat(24, "cat", (user, reply, Turn("assistant", "more"))),  # a reply before the one right before
           chat(25, "cat", (reply, user, reply))]                      # an assistant turn before the previous user's
    undecided = chat(30, long_target)                                  # its voters split, with no decider yet
    dev = [*openers, *whole, *cut, undecided]
    model = model_file.read_model(model_file.write_model(
        tmp_path / "a.bin", version=3, candidate="A", base="toy/base", base_revision="r1",
        tokenizer_json=TOKENIZER_JSON, onnx_bytes=export.to_onnx(static_net(static_base(), seed=1).quantized())))
    # Encoded.cut, any segment cut, is another split: it marks the whole follow-up with a cut target, and misses the
    # follow-ups whose earlier turns the model never reads.
    assert [model.encoder.encode(item).cut for item in dev] == [False, False, True, False, False, False, False, True,
                                                                True, True, False, True, False, False, True]
    # The voted labels, and what the file says: right on every opener, two of four on the whole follow-ups, wrong on
    # every cut one. The Commercial flag: the first whole follow-up's voters split on it, with no decider yet.
    voted = {item.item_id: agree(item.item_id, (FL, NV)[k % 2], k % 3 == 0) for k, item in enumerate(dev)}
    voted[undecided.item_id] = votes_for(undecided.item_id, (FL, False), (NV, False))
    voted[whole[0].item_id] = votes_for(whole[0].item_id, (FL, True), (FL, False))
    said = {item.item_id: voted[item.item_id].main for item in openers}
    said |= {item.item_id: (voted[item.item_id].main if k < 2 else MC) for k, item in enumerate(whole)}
    said |= {item.item_id: EA for item in cut} | {undecided.item_id: SO}
    flags = {item.item_id: k % 2 == 0 for k, item in enumerate(dev)}
    calls = []

    def predict(items, batch_size=64):
        calls.append([item.item_id for item in items])
        return [model_file.Prediction(said[item.item_id], np.full(5, 0.2), flags[item.item_id], 0.5) for item in items]

    monkeypatch.setattr(model, "predict", predict)
    scores = train.dev_scores(model, dev, voted)
    assert calls == [[item.item_id for item in dev]]             # one call to predict, which runs B and C alone

    def kappa(items, field="main"):
        if field == "main":
            return cohen_kappa([voted[item.item_id].main for item in items], [said[item.item_id] for item in items])
        return cohen_kappa([str(voted[item.item_id].commercial) for item in items],
                           [str(flags[item.item_id]) for item in items])

    decided = [item for item in dev if item is not undecided]
    flagged = [item for item in dev if voted[item.item_id].commercial is not None]
    # Each group counts the cut targets among the items it scores: the undecided chat's cut target is in no group.
    assert scores == {"n": 14, "n_commercial": len(flagged), "kappa_main": kappa(decided),
                      "kappa_commercial": kappa(flagged, "commercial"),
                      "context": {"opener": {"n": 4, "kappa_main": 1.0, "target_cut": 1},
                                  "follow_up_whole": {"n": 4, "kappa_main": kappa(whole), "target_cut": 1},
                                  "follow_up_cut": {"n": 6, "kappa_main": kappa(cut), "target_cut": 1}}}
    assert len(flagged) == 14 and kappa(cut) < kappa(whole) < 1.0
    # A group with no item has no kappa.
    assert train.dev_scores(model, openers, voted)["context"]["follow_up_cut"] == {"n": 0, "kappa_main": None,
                                                                                    "target_cut": 0}


# fetch's checks

def hub(monkeypatch, folder, licence="apache-2.0", files=None) -> list:
    """The Hub as a folder: model_info reports licence and the folder's files (or files), snapshot_download returns
    the folder. Returns the calls, in order."""
    names = sorted(path.name for path in folder.iterdir()) if files is None else files
    calls = []

    def info(repo_id, revision=None, **kwargs):
        calls.append(("model_info", repo_id, revision))
        return SimpleNamespace(sha=revision, card_data=SimpleNamespace(license=licence),
                               siblings=[SimpleNamespace(rfilename=name) for name in names])

    def download(repo_id, revision=None, allow_patterns=None, **kwargs):
        calls.append(("snapshot_download", repo_id, revision, sorted(allow_patterns)))
        return str(folder)

    monkeypatch.setattr(train, "model_info", info)
    monkeypatch.setattr(train, "snapshot_download", download)
    return calls


def bert_repo(folder, tokenizer_json: bool, tokenizer_config: dict | None = None):
    """A repo as the Hub serves B or C: the toy BERT's config.json and model.safetensors, vocab.txt, and tokenizer.json
    if asked. pytorch_model.bin is a decoy that no pickle reader could load."""
    toy_bert().save_pretrained(folder)
    (folder / "vocab.txt").write_text("\n".join(TOKENS) + "\n", encoding="utf-8")
    (folder / "pytorch_model.bin").write_bytes(b"a decoy: never loaded")
    if tokenizer_json:
        toy_tokenizer().save(str(folder / "tokenizer.json"))
    if tokenizer_config is not None:
        (folder / "tokenizer_config.json").write_text(json.dumps(tokenizer_config), encoding="utf-8")
    return folder


def test_a_base_with_another_licence_or_no_safetensors_is_refused(tmp_path, monkeypatch):
    folder = bert_repo(tmp_path / "repo", tokenizer_json=True)
    loads = []
    monkeypatch.setattr(train.AutoModel, "from_pretrained", lambda *args, **kwargs: loads.append(kwargs))
    for candidate in ("B", "C"):
        for licence in ("cc-by-nc-4.0", None, ["apache-2.0"]):
            calls = hub(monkeypatch, folder, licence=licence)
            with pytest.raises(ValueError, match="licence") as refused:
                train.fetch(candidate)
            assert "another base" in str(refused.value)
            assert calls == [("model_info", train.CANDIDATES[candidate], train.REVISIONS[candidate])]
        # No model.safetensors, as on B's main branch: refused before anything is downloaded, naming the weights the
        # repo has.
        calls = hub(monkeypatch, folder, files=["README.md", "bert_model.ckpt.data-00000-of-00001",
                                                "bert_model.ckpt.index", "config.json", "flax_model.msgpack",
                                                "pytorch_model.bin", "vocab.txt"])
        with pytest.raises(ValueError, match="has no model.safetensors") as refused:
            train.fetch(candidate)
        assert ("(its weights: bert_model.ckpt.data-00000-of-00001, bert_model.ckpt.index, flax_model.msgpack, "
                "pytorch_model.bin)") in str(refused.value)
        assert "another base" in str(refused.value) and [call[0] for call in calls] == ["model_info"]
    assert loads == []
    # A: embed.fetch_base's own check, with the Hub faked as test_train_model.py fakes it.
    (tmp_path / "potion").mkdir()
    toy_tokenizer().save(str(tmp_path / "potion" / "tokenizer.json"))
    save_file({"embeddings": torch.zeros(len(TOKENS), 4)}, str(tmp_path / "potion" / "model.safetensors"))
    monkeypatch.setattr(embed, "model_info", lambda repo_id, revision=None: SimpleNamespace(
        sha=revision, card_data=SimpleNamespace(license="cc-by-4.0")))
    monkeypatch.setattr(embed, "snapshot_download", lambda **kwargs: str(tmp_path / "potion"))
    with pytest.raises(ValueError, match="licence 'cc-by-4.0'"):
        train.fetch("A")


def test_a_transformer_base_loads_from_safetensors_with_its_tokenizer(tmp_path, monkeypatch):
    # C ships tokenizer.json: it is taken as it is, once it is WordPiece.
    folder = bert_repo(tmp_path / "c", tokenizer_json=True)
    calls = hub(monkeypatch, folder)
    loads, from_pretrained = [], train.AutoModel.from_pretrained

    def recording(*args, **kwargs):
        loads.append(kwargs)
        return from_pretrained(*args, **kwargs)

    monkeypatch.setattr(train.AutoModel, "from_pretrained", recording)
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained",
                        lambda *args, **kwargs: pytest.fail("C has tokenizer.json"))
    base = train.fetch("C")
    assert (base.candidate, base.repo, base.revision, base.licence) == (
        "C", "sentence-transformers/all-MiniLM-L6-v2", train.REVISIONS["C"], "apache-2.0")
    assert base.tokenizer_json == (folder / "tokenizer.json").read_text(encoding="utf-8")
    download = calls[1]
    assert download[:3] == ("snapshot_download", train.CANDIDATES["C"], train.REVISIONS["C"])
    assert "model.safetensors" in download[3]
    assert not [name for name in download[3] if name.endswith((".bin", ".h5", ".msgpack"))]
    # Each net is the base's weights, from model.safetensors, with new heads; no remote code.
    net = base.make_net()
    assert isinstance(net, nets.TransformerNet) and loads[-1]["use_safetensors"] is True
    assert loads[-1].get("trust_remote_code") is False
    saved = toy_bert().state_dict()
    assert all(torch.equal(tensor, saved[name]) for name, tensor in net.encoder.state_dict().items())
    # A checkpoint that leaves a weight of the model unfilled is refused, since that weight would start random.
    tensors = load_file(str(folder / "model.safetensors"))
    del tensors["embeddings.LayerNorm.bias"]
    save_file(tensors, str(folder / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="embeddings.LayerNorm.bias"):
        base.make_net()
    # A tokenizer.json that is not WordPiece is refused: v1's TypeScript port reads WordPiece only.
    bpe = BPE({token: k for k, token in enumerate(TOKENS)}, [], unk_token="[UNK]")
    toy_tokenizer(bpe).save(str(folder / "tokenizer.json"))
    with pytest.raises(ValueError, match="WordPiece") as refused:
        train.fetch("C")
    assert "another base" in str(refused.value)


def test_a_base_without_tokenizer_json_gets_one_from_its_vocab_that_must_match_autotokenizer(tmp_path, monkeypatch):
    # B ships vocab.txt only: its tokenizer is built with BertWordPieceTokenizer(lowercase=True) and checked against
    # transformers' AutoTokenizer on dev texts. Every other WildChat target is in capitals, which lowercasing changes.
    toy = toy_pools(n_users=40, n_queries=10, n_cells=10, upper=True)
    asked = trap(monkeypatch, pools.TEST_POOLS)
    folder = bert_repo(tmp_path / "b", tokenizer_json=False)
    hub(monkeypatch, folder)
    texts = []
    from_pretrained = train.AutoTokenizer.from_pretrained

    def recording(*args, **kwargs):
        reference = from_pretrained(*args, **kwargs)
        encode = reference.encode

        def counting(text, **options):
            texts.append(text)
            return encode(text, **options)

        reference.encode = counting
        return reference

    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", recording)
    base = train.fetch("B")
    spec = json.loads(base.tokenizer_json)
    assert spec["model"]["type"] == "WordPiece" and spec["normalizer"]["lowercase"] is True
    assert Encoder(base.tokenizer_json).special == {"cls": VOCAB["[CLS]"], "sep": VOCAB["[SEP]"], "pad": VOCAB["[PAD]"]}
    # The dev chats' texts, and nothing of a test pool.
    dev = [item for name in pools.TRAIN_POOLS for item in toy.pools[name] if pools.is_dev(item)]
    dev_texts = {turn.text for item in dev for turn in item.turns}
    assert texts and set(texts) <= dev_texts and any(text != text.lower() for text in texts)
    assert set(asked) <= set(pools.TRAIN_POOLS)
    # A repo whose own tokenizer does not lowercase gives other ids on the capitals: refused.
    bert_repo(tmp_path / "b2", tokenizer_json=False, tokenizer_config={"do_lower_case": False,
                                                                        "tokenizer_class": "BertTokenizer"})
    hub(monkeypatch, tmp_path / "b2")
    with pytest.raises(ValueError, match="AutoTokenizer") as refused:
        train.fetch("B")
    assert "another base" in str(refused.value)


# The command

def test_v3_train_prints_the_base_the_kappas_the_choice_the_file_and_the_agreement(monkeypatch, toy_a, capsys):
    toy = toy_pools(long_every=7)
    finished_jobs()
    for item_id in toy.ids([pools.WILDCHAT_TRAIN])[:3]:
        del toy.table[item_id]
    Votes(monkeypatch, toy.table)
    monkeypatch.setattr(train, "REPO_ROOT", store.data_dir().parent)
    assert cli.main(["v3-train", "--candidate", "A"]) == 0
    out = capsys.readouterr().out
    record = json.loads(candidate_path("A", ".json").read_text(encoding="utf-8"))
    train_items, dev, voted = train.split()
    lines = out.splitlines()
    assert lines[0] == (f"Base: minishlab/potion-base-8M at revision {train.REVISIONS['A']}, licence mit. Training "
                        "on cpu.")
    assert lines[1] == (f"Split: {len(train_items):,} training and {len(dev):,} dev items of v3-wildchat-train, "
                        "v3-search-train and v3-synthetic-train; 3 items with no vote left out.")
    assert lines[2] == "Dev main-label kappa of the float network after each epoch:"
    for line, (lr, kappa) in zip(lines[3:6], record["dev_kappa_by_lr"].items()):
        assert line.startswith(f"  lr {lr}: ") and f"; best {kappa:.3f} at epoch " in line
        assert len(line.split(";")[0].split(", ")) == train.MAX_EPOCHS["A"]
    kappas = {float(lr): kappa for lr, kappa in record["dev_kappa_by_lr"].items()}
    best = kappas[record["lr"]]
    others = {lr: kappa for lr, kappa in kappas.items() if lr != record["lr"]}
    runner = min(others, key=lambda lr: (-others[lr], lr))      # the best of the other rates, the smaller on a tie
    tie = ", a tie, so the smaller rate" if others[runner] == best else ""
    assert lines[6] == (f"Chose lr {record['lr']:g}, epoch {record['epoch']}: the best dev kappa, {best:.5f}; next, lr "
                        f"{runner:g} at {others[runner]:.5f}{tie}.")
    scores, context = record["dev"], record["dev"]["context"]
    assert lines[7] == (f"The 8-bit file on dev: main kappa {scores['kappa_main']:.3f} on {scores['n']:,} items with a "
                        f"voted main label; Commercial kappa {scores['kappa_commercial']:.3f} on "
                        f"{scores['n_commercial']:,} with a voted flag.")
    # The toy's follow-ups are one short exchange before the target, so the model reads every one whole; some targets
    # are cut.
    opener, whole = context["opener"], context["follow_up_whole"]
    assert lines[8] == "  Main kappa by context:"
    assert lines[9] == (f"    openers: {opener['kappa_main']:.3f} on {opener['n']:,} ({opener['target_cut']:,} with "
                        "the target cut)")
    assert lines[10] == (f"    follow-ups whose earlier turns the model reads whole: {whole['kappa_main']:.3f} on "
                         f"{whole['n']:,} ({whole['target_cut']:,} with the target cut)")
    assert lines[11] == "    follow-ups whose earlier turns the model reads in part: none"
    assert context["follow_up_cut"]["n"] == 0 and opener["n"] and whole["n"]
    assert opener["target_cut"] + whole["target_cut"] > 0
    assert lines[12] == (f"Quantization agreement: the 8-bit file and the float network give the same main label on "
                         f"{record['quantization_agreement']:.1%} of the {len(dev):,} dev items.")
    assert lines[13] == (f"Wrote {store.data_dir().name}/models/v3-candidate-A.bin ({record['bytes']:,} bytes) and "
                         f"{store.data_dir().name}/models/v3-candidate-A.json.")
    assert len(lines) == 14


def test_v3_train_quiets_the_exporters_and_onnxruntimes_logs_and_puts_them_back(monkeypatch, capsys):
    finished_votes(six_pools())
    before = {name: logging.getLogger(name).level for name in QUIETED}
    during = {}

    def fake_run(candidate, version=3, say=None):
        during.update({name: logging.getLogger(name).level for name in QUIETED})
        say(f"ran {candidate} {version}")
        if candidate == "B":
            raise ValueError("google/bert_uncased_L-4_H-256_A-4 has no model.safetensors:\nname another base")
        return {}

    monkeypatch.setattr(train, "run", fake_run)
    assert cli.main(["v3-train", "--candidate", "C"]) == 0
    assert during == {name: logging.ERROR for name in QUIETED}
    assert {name: logging.getLogger(name).level for name in QUIETED} == before
    assert capsys.readouterr().out == "ran C 3\n"
    # A refusal is one line on stderr and exit code 1, and the levels come back all the same.
    assert cli.main(["v3-train", "--candidate", "B"]) == 1
    captured = capsys.readouterr()
    assert captured.err == "google/bert_uncased_L-4_H-256_A-4 has no model.safetensors: name another base\n"
    assert {name: logging.getLogger(name).level for name in QUIETED} == before
    # The command takes exactly the candidates train.py names.
    for candidate in train.CANDIDATES:
        cli.main(["v3-train", "--candidate", candidate])
    assert [line.split()[1] for line in capsys.readouterr().out.splitlines()] == ["A", "B", "C"]
    with pytest.raises(SystemExit):
        cli.main(["v3-train", "--candidate", "D"])


def test_v3_train_flushes_each_line_as_it_goes(monkeypatch):
    class Piped(io.StringIO):
        """stdout piped to a log, which shows only what a flush has handed on."""

        def __init__(self):
            super().__init__()
            self.shown = ""

        def flush(self):
            self.shown = self.getvalue()

    finished_votes(six_pools())
    piped, seen = Piped(), []

    def fake_run(candidate, version=3, say=None):
        for line in ("Base: the base.", "Split: the split."):
            say(line)
            seen.append(piped.shown)
        return {}

    monkeypatch.setattr(train, "run", fake_run)
    monkeypatch.setattr(sys, "stdout", piped)
    assert cli.main(["v3-train", "--candidate", "A"]) == 0
    # Each line is in the log as soon as the run says it, not when the buffer fills or the command ends.
    assert seen == ["Base: the base.\n", "Base: the base.\nSplit: the split.\n"]


def test_v3_train_refuses_while_a_vote_batch_is_out(monkeypatch, capsys):
    toy_pools(n_users=40, n_queries=10, n_cells=10)
    finished_jobs()
    ran = []
    monkeypatch.setattr(train, "run", lambda candidate, version=3, say=None: ran.append(candidate) or {})
    # A batch of vote-haiku's is out: its results may still come in and change the labels training would read.
    open_batch("vote-haiku")
    assert cli.main(["v3-train", "--candidate", "A"]) == 1
    assert capsys.readouterr().err == (
        "v3-train needs finished labels: job vote-haiku has a batch out (its results not all logged) or a create that "
        "may have made one: collect it with ./bin/paste v3-vote --voter haiku --budget 0, which sends nothing new\n")
    # Refused before the run starts: nothing fetched, trained or written.
    assert ran == [] and not (store.data_dir() / "models").exists()
    # Collected, training goes on.
    settle("vote-haiku")
    assert cli.main(["v3-train", "--candidate", "A"]) == 0 and ran == ["A"]
    assert jobs.ledger("vote-haiku")["unsettled"] == 0
