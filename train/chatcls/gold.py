"""A hand-labelled gold set (user, 2026-12-01: "give it to me as mcqs ... in a browser and i can label it").

The user labels the pilot set's real WildChat chats on a browser page, blind to every model's labels, so each
labeller gets an accuracy and a kappa against a person, as the paper's Table 5 does for its labeller. A chat is
shown as the labeller saw it (the target message and up to 10 turns before it, cut the same way). WildChat is
public, so a person may read it; no participant chat goes in.
"""

import json
import random
import re
from pathlib import Path

from chatcls import relabel, stats, store
from chatcls.items import MAX_CONTEXT_TURNS, Item, _shown_text
from chatcls.rounds import _script_json
from chatcls.taxonomy import GROUP_OF, INTENTS, REPO_ROOT, TOPIC_CATEGORIES

PAGE = REPO_ROOT / "train" / "config" / "gold-page.html"
PROMPT = REPO_ROOT / "taxonomy" / "label-batch-prompt.txt"
SEED = 20261201
GROUP_ORDER = ("writing", "practical_guidance", "technical_help", "multimedia", "seeking_information", "self_expression",
               "other_unknown")


def gold_items(set_name: str = relabel.SET) -> list[Item]:
    """The pilot set's real chats, in a fixed shuffled order (so neighbours share no batch)."""
    ids = [i for b in json.loads((relabel.folder(set_name) / "batches.json").read_text(encoding="utf-8")) for i in b["item_ids"]]
    pool = {i.item_id: i for name in ("real-train", "real-test") for i in store.read_pool(name, missing_ok=True)}
    chosen = [pool[i] for i in ids if i in pool]
    random.Random(SEED).shuffle(chosen)
    return chosen


def _definitions() -> tuple[list[dict], list[dict]]:
    """The intents' and the 24 topics' definitions, as the labeller's prompt gives them."""
    text = PROMPT.read_text(encoding="utf-8")
    intents = {m.group(1).lower(): m.group(2).strip() for m in re.finditer(r"^- (Asking|Doing|Expressing): (.+)$", text, re.M)}
    topics = {m.group(1): m.group(2).strip() for m in re.finditer(r"^- \*\*(\w+)\*\*: (.+)$", text, re.M)}
    if set(intents) != set(INTENTS) or set(topics) != set(TOPIC_CATEGORIES):
        raise ValueError(f"{PROMPT} no longer lists the 3 intents and 24 topics this page reads")
    groups = [{"name": g, "topics": [{"name": t, "text": topics[t]} for t in TOPIC_CATEGORIES if GROUP_OF[t] == g]} for g in GROUP_ORDER]
    return [{"name": i, "text": intents[i]} for i in INTENTS], groups


def write_page(path: Path, items: list[Item]) -> Path:
    """The labelling page: the template with every item and the definitions in it. The page keeps the answers in
    the browser, keyed by the set's size, so writing it again with the same items keeps them."""
    intents, groups = _definitions()
    data = {"set": f"gold-{len(items)}", "intents": intents, "groups": groups,
            "items": [{"id": i.item_id, "target": _shown_text(i.turns[-1]),
                       "context": [{"role": t.role, "text": _shown_text(t)} for t in i.turns[-(MAX_CONTEXT_TURNS + 1):-1]]}
                      for i in items]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(PAGE.read_text(encoding="utf-8").replace("{{DATA}}", _script_json(data)), encoding="utf-8")
    return path


def read_gold(path: Path) -> dict[str, dict]:
    """The page's downloaded file: {item_id: {"intent", "topic"}}. Raises ValueError for a value outside the sets."""
    labels = json.loads(Path(path).read_text(encoding="utf-8"))["labels"]
    for item_id, answer in labels.items():
        if answer.get("intent") not in INTENTS:
            raise ValueError(f"{item_id}: intent {answer.get('intent')!r} is not one of {', '.join(INTENTS)}")
        if answer.get("topic") not in TOPIC_CATEGORIES:
            raise ValueError(f"{item_id}: topic {answer.get('topic')!r} is not one of the 24 topics")
    return labels


def agreement(hand: dict[str, dict], set_name: str = relabel.SET) -> dict[str, dict]:
    """Each labeller against the hand labels: {labeller: {"intent" | "topic_group" | "topic": {"n", "accuracy", "kappa"}}},
    over the items both labelled."""
    labels = store.read_labels()
    labellers = {"deepseek-flash, first label": {l.item_id: (l.intent, l.topic) for l in labels if not l.is_repeat},
                 "deepseek-flash, second label": {l.item_id: (l.intent, l.topic) for l in labels if l.is_repeat}}
    for arm, (model, thinking) in relabel.ARMS.items():
        path = relabel.folder(set_name) / arm / "results.jsonl"
        if path.exists():
            name = f"{model}{', thinking' if thinking else ''}"
            labellers[name] = {r["item_id"]: (r["intent"], r["topic"]) for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
    out = {}
    for name, given in labellers.items():
        ids = [i for i in hand if i in given]
        if not ids:
            continue
        pairs = {"intent": ([given[i][0] for i in ids], [hand[i]["intent"] for i in ids]),
                 "topic_group": ([GROUP_OF[given[i][1]] for i in ids], [GROUP_OF[hand[i]["topic"]] for i in ids]),
                 "topic": ([given[i][1] for i in ids], [hand[i]["topic"] for i in ids])}
        out[name] = {dim: {"n": len(ids), "accuracy": sum(a == b for a, b in zip(*p)) / len(ids), "kappa": stats.cohen_kappa(*p)}
                     for dim, p in pairs.items()}
    return out
