"""Training v2: the split of the training pools, one logistic regression head per classifier with its scaling and C, the
learning curve, the choice of base, one rebalancing shift per head with its dev check, and the model file.

The items are the training pools' items with a first label (the reference labels, not is_repeat), less the ids that
workflow.set_aside() lists for their pool and the items of the cells it lists for cells-train. The test pools are
never read here. The dev split holds DEV_SHARE of real-train's users (a WildChat item's hashed_ip;
wildchat.split_pools lets a user give two items) with all their items, and DEV_SHARE of synthetic-train's cells with
all their platform versions. So neither a user nor a need written four ways sits on both sides.

A head is scikit-learn's multinomial LogisticRegression on the frozen features, with unweighted classes, since class
weights would bias the shares. Its scaling and its C are the pair of SCALINGS and C_GRID with the best dev kappa. v1
standardized only the two scalars, so the L2 penalty treated the small embedding columns (sd about 0.06) differently
from them; "all" standardizes every column. A head is fitted on its scaled rows and its scaling is folded into W and b
(Scaling.fold), so the model file and its reader stay as they are. Every candidate base is scored that way, the choice
follows choose_base's rule, and build refits the chosen base's heads on train plus dev and writes the model file.

Taking each message's most likely label over-uses the common labels (v1: 42.3% writing on real-test's WildChat
messages, against 33.9% in the reference labels). So each head gets a shift d added to its intercepts, the same for
every chat, that brings the shares of its most likely labels on WildChat items to their reference shares
(rebalance.py). d is fitted on out-of-fold logits, so that no logit comes from a head that saw its item's user or cell,
and on WildChat rows alone, since real chats are what the model will label; the platform never enters the model. The
dev check (rebalance_check) fits d within the training split and reports what it does on dev. The file's intercepts are
the folded b plus d fitted over train plus dev, so its format does not change.

run stops before writing anything (Stopped) in four cases: d lowers dev mean kappa by more than KAPPA_DROP; a shift, in
the dev check or in the final fit, leaves a WildChat share more than SHIFT_MAX_RESIDUAL from its target; a label has no
WildChat item, so its target share would be 0; or the dev split has no item in a group the dev check reports on. The
stop carries what run had computed by then, which model-train prints before the error.
"""

import hashlib
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from chatcls import embed, features, model_file, rebalance, store, wildchat, workflow
from chatcls.embed import Base
from chatcls.features import SCALARS
from chatcls.gen_replies import cell_id_of
from chatcls.items import Item
from chatcls.stats import cohen_kappa
from chatcls.store import LabelRecord
from chatcls.taxonomy import PLATFORMS

TRAIN_POOLS = ("real-train", "synthetic-train")
SEED = 20261201
DEV_SHARE = 0.2              # of real-train's users and of synthetic-train's cells
# Scaled embedding columns are about 16 times larger than raw ones (sd about 0.06), so the best C for them is likely
# smaller.
C_GRID = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
# v1's scaling (only the two scalars standardized) and every column standardized.
SCALINGS = ("scalars", "all")
# The learning curve's subset sizes; it adds half the training items and all of them.
CURVE_SIZES = (400, 800, 1600)
# The spec's stopping rule: more labels while doubling them raises dev kappa by this much or more.
STOP_GAIN = 0.01
# A smaller base whose mean dev kappa is within this much of the best one wins.
BASE_MARGIN = 0.01
MAX_BYTES = 10_000_000       # the spec's budget for the model file
MIN_STD = 1e-9               # a column whose training std is below this is only centred
FOLDS = 5                    # the out-of-fold split behind each shift
# The dev check's stop rule: the shift may lower dev mean kappa (the mean over the two heads) by at most this much.
KAPPA_DROP = 0.02
# The most a shift may leave any WildChat share from its target. The bar's share rule is +-3 points, and a shift that
# stops short of its target does not do its job.
SHIFT_MAX_RESIDUAL = 0.01
HEADS = model_file.CLASSIFIERS


# The split

def split(seed: int = SEED) -> tuple[list[Item], list[Item], dict[str, LabelRecord]]:
    """The training items, the dev items, and each one's first label by item id.

    Items: TRAIN_POOLS' items with a first label (the first one not is_repeat, in the order written), less the ids
    workflow.set_aside() lists for their pool, and less the items of a cell it lists for the cells pool behind their
    pool (the gen phase in phases.json that writes it: cells-train for synthetic-train). Dev: in each pool, DEV_SHARE
    of the units at random, with all their items, where a unit is a WildChat item's user (its hashed_ip) and a
    synthetic item's cell (cell_id_of). Both lists keep pool order. Raises ValueError for a WildChat item without a
    hashed_ip, and for a synthetic item whose id names no cell.
    """
    first = store.first_labels(store.read_labels())
    aside, phases = workflow.set_aside(), workflow.load_phases()
    train: list[Item] = []
    dev: list[Item] = []
    for pool in TRAIN_POOLS:
        cells = next((phase["cells"] for phase in phases if phase["kind"] == "gen" and phase["pool"] == pool), None)
        own, own_cells = aside.get(pool, {}), (aside.get(cells, {}) if cells else {})
        items = [item for item in store.read_pool(pool)
                 if item.item_id in first and item.item_id not in own and cell_id_of(item) not in own_cells]
        units = sorted({_unit(item) for item in items})
        # One seed per pool, so that one pool's draw does not move when the other pool grows.
        random.Random(f"{seed}:{pool}").shuffle(units)
        held = set(units[:round(DEV_SHARE * len(units))])
        train += [item for item in items if _unit(item) not in held]
        dev += [item for item in items if _unit(item) in held]
    return train, dev, {item.item_id: first[item.item_id] for item in train + dev}


def _unit(item: Item) -> tuple[str, str]:
    """What the dev split draws: a WildChat item's user, so that a user's items stay together, and a synthetic item's
    cell, so that its platform versions do. Any other item is drawn alone. The kind comes first, so a hashed_ip that
    reads like a cell id is still another unit. Raises ValueError for a synthetic item whose id names no cell, which
    drawn alone could put its cell's versions on both sides."""
    if item.source == "wildchat":
        return ("user", wildchat.user_of(item))
    cell = cell_id_of(item)
    if cell is not None:
        return ("cell", cell)
    if item.source == "synthetic":
        raise ValueError(f"synthetic item {item.item_id} has no cell in its id (syn-<cell>-<platform>), so the dev split "
                         "could not keep its cell's versions together")
    return ("item", item.item_id)


def targets(items: Sequence[Item], first: dict[str, LabelRecord]) -> dict[str, list[str]]:
    """Each head's reference label for each item, in item order."""
    return {head: [getattr(first[item.item_id], head) for item in items] for head in HEADS}


# The heads

def fit_head(X: np.ndarray, y: Sequence[str], labels: Sequence[str], C: float) -> tuple[np.ndarray, np.ndarray]:
    """A multinomial logistic regression of y on X at C: W [k, width] and b [k], row i for labels[i].

    scikit-learn sorts its classes, so the rows are put back in labels' order, the order model_file writes. Raises
    ValueError for a label in y that is not in labels (it would have no row), and for a label in labels that no row
    of y has (the head could never predict it).
    """
    # Imported here so that the CLI's other commands do not load scikit-learn, which takes about 0.7 s.
    from sklearn.linear_model import LogisticRegression

    labels = list(labels)
    present = set(y)
    unknown = sorted(present - set(labels))
    if unknown:
        raise ValueError(f"training labels {', '.join(unknown)} are not among {', '.join(labels)}")
    missing = [label for label in labels if label not in present]
    if missing:
        raise ValueError(f"no training item is labelled {', '.join(missing)}, so the head could never predict it")
    # lbfgs, the default solver, fits the multinomial model. No class_weight: class weights would bias the shares.
    model = LogisticRegression(C=C, max_iter=5000).fit(X, np.asarray(y))
    rows = [list(model.classes_).index(label) for label in labels]
    return model.coef_[rows], model.intercept_[rows]


def _predict(W: np.ndarray, b: np.ndarray, X: np.ndarray, labels: Sequence[str]) -> list[str]:
    """Each row's most probable label, the first on a tie, as model_file predicts."""
    return [labels[k] for k in np.argmax(X @ W.T + b, axis=1)]


# The scaling

@dataclass(frozen=True, eq=False)
class Scaling:
    """How a head's feature rows are scaled before it is fitted: (raw - mean) / divisor, column by column, with kind
    one of SCALINGS. The scalar columns' mean and divisor are _scalar_stats' in every kind, the ones the model file's
    header holds. The file's reader takes the embedding columns raw, so fold moves their scaling into W and b."""
    kind: str
    mean: np.ndarray
    divisor: np.ndarray

    def apply(self, raw: np.ndarray) -> np.ndarray:
        """raw's rows, scaled."""
        return (raw - self.mean) / self.divisor

    def header(self) -> tuple[np.ndarray, np.ndarray]:
        """The scalar columns' mean and divisor: write_model's scalar_mean and scalar_std."""
        return self.mean[-len(SCALARS):], self.divisor[-len(SCALARS):]

    def fold(self, W: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The W and b that give, on the reader's features (model_file.ModelFile.features, which standardizes only the
        scalars, with header()), the logits W @ apply(raw) + b: the embedding columns of W divided by their divisor,
        and b less those columns of W times mean / divisor. The scalar columns stay as they are. For "scalars" this
        is W and b to the last bit, since dividing by 1 and subtracting W @ 0 are exact, so v1's file would not
        change."""
        e = len(self.mean) - len(SCALARS)            # the embedding columns come first
        folded = W.copy()
        folded[:, :e] = W[:, :e] / self.divisor[:e]
        return folded, b - W[:, :e] @ (self.mean[:e] / self.divisor[:e])


def scaling_of(raw: np.ndarray, kind: str) -> Scaling:
    """The scaling of kind over raw's rows. The scalar columns take _scalar_stats(raw) in both kinds, so both write the
    same header. The embedding columns get mean 0 and divisor 1 for "scalars", v1's scaling; for "all", their mean and
    std over raw's rows, with divisor 1 where the std is below MIN_STD. Raises ValueError for another kind."""
    e = raw.shape[1] - len(SCALARS)
    mean, divisor = np.zeros(raw.shape[1]), np.ones(raw.shape[1])
    if kind == "all":
        std = raw[:, :e].std(axis=0)
        mean[:e], divisor[:e] = raw[:, :e].mean(axis=0), np.where(std < MIN_STD, 1.0, std)
    elif kind != "scalars":
        raise ValueError(f"scaling {kind!r}: a scaling is 'scalars' (the two scalars standardized) or 'all' (every "
                         "column)")
    mean[e:], divisor[e:] = _scalar_stats(raw)
    return Scaling(kind, mean, divisor)


def _scalar_stats(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each scalar's mean over raw's rows, and its divisor: its std, or 1 where that is below MIN_STD."""
    scalars = raw[:, -len(SCALARS):]
    std = scalars.std(axis=0)
    # np.std of a constant column can come out near 1e-16 instead of 0, and dividing by that would blow the scalar up.
    return scalars.mean(axis=0), np.where(std < MIN_STD, 1.0, std)


# A head's scaling and C

@dataclass(frozen=True, eq=False)
class Config:
    """A head's choice on dev: its scaling's kind, its C, its dev kappa, its W and b as fitted on the scaled training
    rows (scaling.fold gives the file's), and the scaling of those rows."""
    kind: str
    C: float
    kappa: float
    W: np.ndarray
    b: np.ndarray
    scaling: Scaling


def _best_config(raw_tr: np.ndarray, ytr: Sequence[str], raw_dev: np.ndarray, ydev: Sequence[str],
                 labels: Sequence[str]) -> Config:
    """The kind of SCALINGS and the C of C_GRID whose head, fitted on the training rows, has the best kappa on the dev
    rows, both rows scaled with scaling_of(raw_tr, kind). Each kind in SCALINGS order, each C ascending, and only a
    strictly better kappa moves, so a tie keeps "scalars" and the smaller C."""
    best = None
    for kind in SCALINGS:
        scaling = scaling_of(raw_tr, kind)
        Xtr, Xdev = scaling.apply(raw_tr), scaling.apply(raw_dev)
        for C in sorted(C_GRID):
            W, b = fit_head(Xtr, ytr, labels, C)
            kappa = cohen_kappa(ydev, _predict(W, b, Xdev, labels))
            if best is None or kappa > best.kappa:   # only a better kappa moves to a larger C or the next kind
                best = Config(kind, C, kappa, W, b, scaling)
    return best


# The learning curve

def learning_curve(raw_train: np.ndarray, ytr: dict[str, list[str]], raw_dev: np.ndarray, ydev: dict[str, list[str]],
                   seed: int = SEED) -> list[dict]:
    """Each head's dev kappa when trained on n of the training rows: [{"n", "kappa_intent", "kappa_topic_group"}],
    smallest n first. The sizes are the CURVE_SIZES below the number of rows N, N // 2 and N, each once, so that the
    last doubling ends at all the labels there are.

    The rows are raw feature rows. ytr and ydev map each head to its labels, as targets gives them. A subset is the
    first n rows of one seeded shuffle, so each subset holds the smaller ones. Each head takes its best scaling and C
    at each size, scaled over the subset's rows (_best_config), as it does on all the rows, so that the gain is the
    gain from more labels alone.
    """
    order = np.random.default_rng(seed).permutation(len(raw_train))
    curve = []
    for n in sorted({size for size in CURVE_SIZES if size < len(raw_train)} | {len(raw_train) // 2, len(raw_train)}):
        rows = np.sort(order[:n])
        point = {"n": n}
        for head, labels in HEADS.items():
            point[f"kappa_{head}"] = _best_config(raw_train[rows], [ytr[head][k] for k in rows], raw_dev, ydev[head],
                                                  labels).kappa
        curve.append(point)
    return curve


def last_doubling(curve: list[dict]) -> dict | None:
    """The kappa gain of the curve's last doubling, from n // 2 to the largest size n whose n // 2 is also in the curve
    (odd n included): {"from", "to", "gain_intent", "gain_topic_group"}. None when there is no such n.

    The spec's stopping rule asks for more labels while a doubling raises kappa by STOP_GAIN or more.
    """
    by_n = {point["n"]: point for point in curve}
    doubled = [n for n in by_n if n // 2 in by_n]
    if not doubled:
        return None
    n = max(doubled)
    return {"from": n // 2, "to": n,
            **{f"gain_{head}": by_n[n][f"kappa_{head}"] - by_n[n // 2][f"kappa_{head}"] for head in HEADS}}


# The base

@dataclass(eq=False)
class Prepared:
    """A base ready to fit: its 8-bit vectors, the split's items with their reference labels (as targets gives them),
    and their raw feature rows. Each head scales the rows with its own kind (scaling_of)."""
    base: Base
    q: np.ndarray
    scale: np.ndarray
    train_items: list[Item]
    dev_items: list[Item]
    ytr: dict[str, list[str]]
    ydev: dict[str, list[str]]
    raw_train: np.ndarray
    raw_dev: np.ndarray


@dataclass
class Candidate:
    """A base scored on the split: each head's C, its scaling's kind and its dev kappa at those, and the size of its
    model file with heads fitted on the training items. build's file, refitted on train plus dev, can differ from it by
    a few header bytes (the scalars' means and stds are written as JSON numbers)."""
    name: str
    C: dict[str, float]
    scaling: dict[str, str]
    kappa: dict[str, float]
    bytes: int
    prepared: Prepared | None = None

    @property
    def mean_kappa(self) -> float:
        return sum(self.kappa.values()) / len(self.kappa)


def score_base(name: str, train: list[Item], dev: list[Item], first: dict[str, LabelRecord]) -> Candidate:
    """The base called name, scored on the split: its features from its 8-bit vectors, each head's C, scaling and dev
    kappa, and the size of its model file."""
    base = embed.fetch_base(name)
    q, scale = features.quantize(base.vectors)
    embedder = features.Embedder(base.tokenizer_json, q, scale)
    raw_train, raw_dev = features.featurize(train, embedder), features.featurize(dev, embedder)
    p = Prepared(base, q, scale, train, dev, targets(train, first), targets(dev, first), raw_train, raw_dev)
    C, kinds, kappa, heads = {}, {}, {}, {}
    for head, labels in HEADS.items():
        config = _best_config(raw_train, p.ytr[head], raw_dev, p.ydev[head], labels)
        C[head], kinds[head], kappa[head] = config.C, config.kind, config.kappa
        heads[head] = (list(labels), *config.scaling.fold(config.W, config.b))
    mean, std = scaling_of(raw_train, "scalars").header()
    with tempfile.TemporaryDirectory() as folder:
        path = model_file.write_model(Path(folder) / "size.bin", version=1, base_name=base.name,
                                      tokenizer_json=base.tokenizer_json, q=q, scale=scale, scalar_mean=mean,
                                      scalar_std=std, heads=heads)
        size = path.stat().st_size
    return Candidate(base.name, C, kinds, kappa, size, p)


def choose_base(train: list[Item], dev: list[Item], first: dict[str, LabelRecord],
                candidates: Sequence[str] | None = None) -> dict:
    """Score each candidate (embed.CANDIDATES by default) and pick one.

    A candidate whose file would pass MAX_BYTES is dropped, with the reason. Of the rest, the one with the best mean
    dev kappa of the two heads wins, unless smaller ones come within BASE_MARGIN of it: then the smallest of those
    wins. Returns {"candidates": {name: Candidate}, "dropped": {name: reason}, "best": name, "pick": name}, and raises
    ValueError when every candidate is dropped. A base that fails fetch_base (its licence or tokenizer checks, or the
    network) stops the run instead of being dropped, so that it cannot quietly change the pick.
    """
    names = embed.CANDIDATES if candidates is None else candidates
    scored = {name: score_base(name, train, dev, first) for name in names}
    dropped = {name: f"its model file would be {c.bytes:,} bytes, over the {MAX_BYTES:,}-byte budget"
               for name, c in scored.items() if c.bytes > MAX_BYTES}
    fits = [c for name, c in scored.items() if name not in dropped]
    if not fits:
        raise ValueError("no candidate base fits: " + "; ".join(f"{name}: {why}" for name, why in dropped.items()))
    best = max(fits, key=lambda c: c.mean_kappa)
    # 1e-9 so that a gap of exactly BASE_MARGIN counts as within it: 0.71 - 0.70 is 0.010000000000000009 in floats.
    close = [c for c in fits if best.mean_kappa - c.mean_kappa <= BASE_MARGIN + 1e-9]
    return {"candidates": scored, "dropped": dropped, "best": best.name, "pick": min(close, key=lambda c: c.bytes).name}


# The shift

class Stopped(ValueError):
    """A stop before anything is written (the module docstring lists the four cases). partial holds what run had
    computed by then, under the keys of run's result, so that model-train can print it, the dev check included, before
    the error."""

    def __init__(self, message: str, partial: dict | None = None):
        super().__init__(message)
        self.partial = dict(partial or {})


def out_of_fold_logits(raw: np.ndarray, y: Sequence[str], units: Sequence, labels: Sequence[str], kind: str, C: float,
                       folds: int = FOLDS, seed: int = SEED) -> np.ndarray:
    """Each row's logits [n, k] from a head that did not see the row's unit (_unit: a WildChat item's user, a synthetic
    item's cell). A head is more confident on the rows it was fitted on than on a new chat, so a shift fitted on those
    logits would correct too little.

    The distinct units are sorted, shuffled with one seeded draw, and dealt to the folds in turn. Each fold's rows get
    the logits of a head fitted at C on the other folds' rows, scaled with scaling_of(those rows, kind), as
    _best_config scales a head's training rows.
    """
    dealt = sorted(set(units))
    random.Random(f"{seed}:folds").shuffle(dealt)
    fold_of = {unit: i % folds for i, unit in enumerate(dealt)}
    fold = np.array([fold_of[unit] for unit in units])
    Z = np.full((len(raw), len(labels)), np.nan)
    for f in range(folds):
        held, rest = fold == f, fold != f
        scaling = scaling_of(raw[rest], kind)
        W, b = fit_head(scaling.apply(raw[rest]), [y[i] for i in np.flatnonzero(rest)], labels, C)
        Z[held] = scaling.apply(raw[held]) @ W.T + b
    return Z


def wildchat_shift(raw: np.ndarray, y: Sequence[str], items: Sequence[Item], labels: Sequence[str], kind: str,
                   C: float, fitting_set: str = "the items given") -> tuple[np.ndarray, float]:
    """One head's shift d [k] and its residual (rebalance.fit_shift): the search runs on the out-of-fold logits of the
    WildChat items among items, aimed at those items' reference shares.

    The heads behind the logits are fitted on all the items, synthetic ones included, as the model is; the search sees
    WildChat's rows and shares alone, since real chats are what the model will label. For a label that no WildChat
    item among items has, raises Stopped naming that label and fitting_set (the items' name, such as "the training
    split"): the search cannot aim at a share of 0, since it takes the target's log.
    """
    labels = list(labels)
    real = [i for i, item in enumerate(items) if item.source == "wildchat"]
    found = {y[i] for i in real}
    missing = [label for label in labels if label not in found]
    if missing:
        raise Stopped(f"no WildChat item in {fitting_set} is labelled {', '.join(missing)}, and the shift cannot aim "
                      "at a share of 0")
    Z = out_of_fold_logits(raw, y, [_unit(item) for item in items], labels, kind, C)
    target = rebalance.label_shares(np.array([labels.index(y[i]) for i in real]), len(labels))
    return rebalance.fit_shift(Z[real], target)


def _missed(shift: dict[str, dict], fitting_set: str) -> str | None:
    """Why the run stops, or None: the first head in shift (head -> its "d" and "residual", with fitting_set the
    items' name) whose shift leaves a WildChat share more than SHIFT_MAX_RESIDUAL from its target. A shift that stops
    short of its target does not do its job."""
    for head, found in shift.items():
        # 1e-9 so that a residual of exactly SHIFT_MAX_RESIDUAL counts as within it, whatever its float rounding.
        if found["residual"] > SHIFT_MAX_RESIDUAL + 1e-9:
            return (f"the {head.replace('_', ' ')} shift fitted on {fitting_set} leaves a WildChat share "
                    f"{found['residual'] * 100:.2f} points from its target, more than the {SHIFT_MAX_RESIDUAL * 100:g} "
                    "allowed, so nothing is written")
    return None


def rebalance_check(candidate: Candidate) -> dict:
    """What the shift does on dev, before anything is written.

    For each head: its chosen scaling and C fitted on the training split, and its shift fitted on the training split
    alone (out-of-fold, wildchat_shift), so that dev items only take the report. On dev, without the shift and with it:
    kappa, and each label's share error (its share among the model's labels less its share among the reference
    labels) on the WildChat items and on each platform's synthetic items.

    Returns {"heads": {head: {"d", "residual", "kappa": (without, with), "share_errors": {group: (without, with)}}},
    "mean_kappa": (without, with), "kappa_drop", "stop"}, where a group is "wildchat" or a platform and each side of
    its share errors maps each label to its error. kappa_drop is dev mean kappa without the shift less dev mean kappa
    with it, and stop says it is above KAPPA_DROP. The residuals are reported, not judged: run stops on them (_missed),
    after the whole check, so that model-train can print it. Raises Stopped for a dev split with no item in a group,
    and wildchat_shift's for a label with no WildChat item in the training split.
    """
    p = candidate.prepared
    real = np.array([item.source == "wildchat" for item in p.dev_items], dtype=bool)
    groups = {"wildchat": real, **{platform: np.array([item.source == "synthetic" and item.platform == platform
                                                       for item in p.dev_items], dtype=bool) for platform in PLATFORMS}}
    empty = ["WildChat" if group == "wildchat" else f"synthetic {group}" for group, mask in groups.items()
             if not mask.any()]
    if empty:
        raise Stopped(f"the dev split has no {' or '.join(empty)} items, so the dev check has no shares to report "
                      "there")
    heads = {}
    for head, labels in HEADS.items():
        kind, C = candidate.scaling[head], candidate.C[head]
        scaling = scaling_of(p.raw_train, kind)
        W, b = fit_head(scaling.apply(p.raw_train), p.ytr[head], labels, C)
        d, residual = wildchat_shift(p.raw_train, p.ytr[head], p.train_items, labels, kind, C,
                                     fitting_set="the training split")
        Z = scaling.apply(p.raw_dev) @ W.T + b
        reference = np.array([labels.index(label) for label in p.ydev[head]])
        sides = (rebalance.top_labels(Z), rebalance.top_labels(Z + d))
        errors = {group: tuple(_share_errors(side[mask], reference[mask], labels) for side in sides)
                  for group, mask in groups.items()}
        heads[head] = {"d": d, "residual": residual,
                       "kappa": tuple(cohen_kappa(p.ydev[head], [labels[k] for k in side]) for side in sides),
                       "share_errors": errors}
    mean = tuple(sum(found["kappa"][side] for found in heads.values()) / len(heads) for side in (0, 1))
    drop = mean[0] - mean[1]
    # 1e-9 so that a drop of exactly KAPPA_DROP does not stop the run: 0.665 - 0.645 is 0.020000000000000018 in floats.
    return {"heads": heads, "mean_kappa": mean, "kappa_drop": drop, "stop": drop > KAPPA_DROP + 1e-9}


def _share_errors(predicted: np.ndarray, reference: np.ndarray, labels: Sequence[str]) -> dict[str, float]:
    """Each label's share among predicted less its share among reference, both label indexes into labels."""
    errors = rebalance.label_shares(predicted, len(labels)) - rebalance.label_shares(reference, len(labels))
    return {label: float(error) for label, error in zip(labels, errors)}


# The model file

def write_version(version: int, base_name: str, **model) -> Path:
    """write_model to data/models/v<version>-<base short name>.bin, with model as its other arguments.

    A model's content changes only with its version, so the file is not written when reports/v<N>/metrics.json, which
    git keeps, names another model sha256 (store.recorded_sha256): version N is recorded even when data/models/ no
    longer holds its file. Nor is it written when another file of that version in data/models/, for this base or
    another, holds other bytes; writing the same bytes again is fine. Nor when it would pass MAX_BYTES. Each refusal
    raises ValueError and changes no file in data/models/, though the folder itself may have been made
    (store._replacing makes it first).
    """
    if type(version) is not int or version < 1:
        raise ValueError(f"version {version!r}: a classifier version is a whole number from 1")
    folder = store.data_dir() / "models"
    path = folder / f"v{version}-{base_name.rsplit('/', 1)[-1]}.bin"
    with store._replacing(path) as tmp:
        model_file.write_model(tmp, version=version, base_name=base_name, **model)
        data = tmp.read_bytes()
        if len(data) > MAX_BYTES:
            raise ValueError(f"{path.name} would be {len(data):,} bytes, over the {MAX_BYTES:,}-byte budget")
        recorded, digest = store.recorded_sha256(version), hashlib.sha256(data).hexdigest()
        if recorded is not None and recorded != digest:
            raise ValueError(f"version {version} is recorded in {store.reports_dir() / f'v{version}'} with model sha256 "
                             f"{recorded}, and this model's is {digest}. A model changes only with its version, so "
                             "this one needs a new version number.")
        for other in sorted(folder.glob(f"v{version}-*.bin")):
            if other.read_bytes() != data:
                raise ValueError(f"{other} holds version {version} with other bytes, and a model changes only with its "
                                 f"version: train version {version + 1}, or delete {other.name} if version {version} "
                                 "was never used")
    return path


def _refit_and_write(version: int, candidate: Candidate) -> tuple[Path, dict]:
    """Refit each head on train plus dev at its chosen C, with those rows scaled by its chosen kind, fold the scaling
    into W and b, add the head's shift to b, and write the file through write_version. The shift is fitted on train
    plus dev's out-of-fold logits (wildchat_shift). Every head's is fitted before the file is written, and a shift that
    misses its target (_missed) raises Stopped carrying {"shift": ...}, with nothing written. The header holds those
    rows' scalar stats, which every kind shares. Returns the path, and {head: {"d", "residual"}}."""
    p = candidate.prepared
    raw, items = np.vstack([p.raw_train, p.raw_dev]), p.train_items + p.dev_items
    heads, shift = {}, {}
    for head, labels in HEADS.items():
        kind, C, y = candidate.scaling[head], candidate.C[head], p.ytr[head] + p.ydev[head]
        scaling = scaling_of(raw, kind)
        W, b = scaling.fold(*fit_head(scaling.apply(raw), y, labels, C))
        d, residual = wildchat_shift(raw, y, items, labels, kind, C, fitting_set="train plus dev")
        # d adds the same to every chat's logits, so it goes into the folded b as it is.
        heads[head] = (list(labels), W, b + d)
        shift[head] = {"d": d, "residual": residual}
    missed = _missed(shift, "train plus dev")
    if missed:
        raise Stopped(missed, {"shift": shift})
    mean, std = scaling_of(raw, "scalars").header()
    path = write_version(version, p.base.name, tokenizer_json=p.base.tokenizer_json, q=p.q, scale=p.scale,
                         scalar_mean=mean, scalar_std=std, heads=heads)
    return path, shift


def build(version: int, base_name: str | None = None) -> Path:
    """Split, choose the base among embed.CANDIDATES (or take base_name), refit each head on train plus dev at its
    chosen scaling and C with its shift, and write data/models/v<version>-<base short name>.bin through write_version.
    Only run does the dev check."""
    train, dev, first = split()
    choice = choose_base(train, dev, first, None if base_name is None else [base_name])
    return _refit_and_write(version, choice["candidates"][choice["pick"]])[0]


def run(version: int, base_name: str | None = None) -> dict:
    """build, with the chosen base's learning curve and the dev check after it: what model-train prints.

    Returns {"train", "dev", "choice", "curve", "doubling", "check", "shift", "path", "bytes"}: the item counts,
    choose_base's result, the curve and last_doubling's gain, rebalance_check's result, each head's shift over train
    plus dev with its residual, and the file written with its size. A stop (the module docstring's four cases) raises
    Stopped and writes nothing; after the whole dev check, a shift that missed its target there stops the run first,
    then a kappa drop above KAPPA_DROP, named with dev mean kappa without the shift and with it. The stop's partial is
    this result as far as the run got: always the split, the choice and the curve; the check once it is complete; the
    shift when the final fit stops it.
    """
    train, dev, first = split()
    choice = choose_base(train, dev, first, None if base_name is None else [base_name])
    picked = choice["candidates"][choice["pick"]]
    p = picked.prepared
    curve = learning_curve(p.raw_train, p.ytr, p.raw_dev, p.ydev)
    out = {"train": len(train), "dev": len(dev), "choice": choice, "curve": curve, "doubling": last_doubling(curve)}
    try:
        check = rebalance_check(picked)
        out["check"] = check
        missed = _missed(check["heads"], "the training split")
        if missed:
            raise Stopped(missed)
        if check["stop"]:
            (without, with_), heads = check["mean_kappa"], check["heads"]
            raise Stopped(f"the shift lowers dev mean kappa from {without:.4f} to {with_:.4f}, by "
                          f"{check['kappa_drop']:.4f}, more than the {KAPPA_DROP} it may cost, so v{version} is not "
                          "written (" + "; ".join(f"{head.replace('_', ' ')} {found['kappa'][0]:.4f} to "
                                                  f"{found['kappa'][1]:.4f}" for head, found in heads.items()) + ")")
        path, out["shift"] = _refit_and_write(version, picked)
    except Stopped as stopped:
        stopped.partial = {**out, **stopped.partial}
        raise
    return {**out, "path": path, "bytes": path.stat().st_size}
