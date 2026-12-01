"""The labeller pilot (user, 2026-12-01): relabel chosen items with a smarter DeepSeek model or mode, and compare
with the labels the pipeline stored (deepseek-flash, thinking off).

Everything goes under data/relabel/<set>/: the batches (made once, so every arm sees the same pastes), and per arm
the raw replies, the log and results.jsonl. Nothing here writes labels.jsonl or a batch record. The pastes are
the pipeline's own label prompt (taxonomy/label-batch-prompt.txt) over the items, with batch ids R0001, ...
"""

import json
import random
from pathlib import Path

from chatcls import api_run, label_batches, store, workflow
from chatcls.items import Item
from chatcls.taxonomy import GROUP_OF, PLATFORMS, load_prompt

ARMS = {"pro": ("deepseek-v4-pro", False), "flash-thinking": ("deepseek-flash", True)}
SET = "pilot"
POOLS = ("real-train", "real-test", "synthetic-train", "synthetic-test")


def folder(set_name: str = SET) -> Path:
    return store.data_dir() / "relabel" / set_name


def pilot_items(per_platform: int = 125, seed: int = 20261201) -> list[Item]:
    """Every item labelled twice (its two labels show where the current labeller is unsure), sorted by id, then
    per_platform synthetic items of each platform with a first label, drawn with a fixed seed."""
    labels = store.read_labels()
    first = {label.item_id for label in labels if not label.is_repeat}
    repeated = sorted({label.item_id for label in labels if label.is_repeat})
    items = {i.item_id: i for name in POOLS for i in store.read_pool(name, missing_ok=True) if i.item_id in first}
    chosen = [items[item_id] for item_id in repeated if item_id in items]
    rng = random.Random(seed)
    for platform in PLATFORMS:
        candidates = sorted((i for i in items.values() if i.source == "synthetic" and i.platform == platform
                             and i.item_id not in set(repeated)), key=lambda i: i.item_id)
        chosen += rng.sample(candidates, min(per_platform, len(candidates)))
    return chosen


def make_batches(items: list[Item], set_name: str = SET) -> list[dict]:
    """Label batches over the items, in order, at the sizes in batching.json: [{"id", "item_ids", "paste"}]. Made
    once and kept in batches.json; a later call returns the kept batches, whatever items it is given."""
    path = folder(set_name) / "batches.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    limits = workflow.load_batching()
    template = load_prompt(workflow.LABEL_TEMPLATE)
    batches, rest = [], list(items)
    while rest:
        batch_id = f"R{len(batches) + 1:04d}"
        paste, ids = label_batches.build_label_batch(batch_id, rest, template, max_items=limits["max_label_items"],
                                                     max_chars=limits["max_paste_chars"])
        batches.append({"id": batch_id, "item_ids": ids, "paste": paste})
        rest = rest[len(ids):]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(batches, ensure_ascii=False), encoding="utf-8")
    return batches


def _check(batch: dict, text: str) -> tuple[bool, str, int]:
    if not text.strip():
        return False, "empty reply", -1
    reply = label_batches.parse_label_reply(text, batch["id"], len(batch["item_ids"]))
    if reply.fatal:
        return False, reply.fatal, -1
    missing = len(batch["item_ids"]) - len(reply.rows)
    return missing == 0, f"{missing} items without a valid row" if missing else "", len(reply.rows)


def run(arm: str, budget: float, set_name: str = SET, **send) -> dict:
    """Send the set's batches with the arm's model and mode (api_run.send_all; `send` passes post, key, now, sleep
    and workers), then write results.jsonl from each batch's best try: one line per labelled item, {"item_id",
    "work", "intent", "topic", "topic_group"}. Returns {"cost", "unfinished", "labelled", "items"}."""
    model, thinking = ARMS[arm]
    batches = json.loads((folder(set_name) / "batches.json").read_text(encoding="utf-8"))
    out_dir = folder(set_name) / arm
    jobs = [{"id": b["id"], "kind": "label", "paste": b["paste"], "check": (lambda text, b=b: _check(b, text))} for b in batches]
    sent = api_run.send_all(jobs, out_dir, budget, model=model, thinking=thinking, **send)
    results = []
    for batch in batches:
        texts = [(out_dir / f"{batch['id']}.{entry['try']}.txt").read_text(encoding="utf-8")
                 for entry in sent["tries"].get(batch["id"], [])]
        best = api_run.best_last(texts, lambda text: _check(batch, text))
        if not best or _check(batch, best[-1])[2] < 0:
            continue
        reply = label_batches.parse_label_reply(best[-1], batch["id"], len(batch["item_ids"]))
        for n in sorted(reply.rows):
            row = reply.rows[n]
            results.append({"item_id": batch["item_ids"][n - 1], "work": row.work, "intent": row.intent,
                            "topic": row.topic, "topic_group": GROUP_OF[row.topic]})
    (out_dir / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    return {"cost": sent["cost"], "unfinished": sent["unfinished"], "labelled": len(results),
            "items": sum(len(b["item_ids"]) for b in batches)}


def compare(set_name: str = SET) -> dict[str, dict]:
    """For each arm with results: how many items it labelled; its agreement with the current labels (the first
    labels) on intent and topic group; and on synthetic items, the share labelled as written, for the current
    labels and for the arm on the same items, overall and by platform."""
    current = {label.item_id: label for label in store.read_labels() if not label.is_repeat}
    items = {i.item_id: i for name in POOLS for i in store.read_pool(name, missing_ok=True)}
    out = {}
    for arm in ARMS:
        path = folder(set_name) / arm / "results.jsonl"
        if not path.exists():
            continue
        results = {r["item_id"]: r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())}
        both = [i for i in results if i in current]
        share = lambda pairs: sum(a == b for a, b in pairs) / len(pairs) if pairs else None
        agree = {dim: share([(results[i][dim], getattr(current[i], dim)) for i in both]) for dim in ("intent", "topic_group")}

        def written(ids: list[str]) -> dict:
            want = {"intent": lambda i: items[i].intended["intent"], "topic_group": lambda i: GROUP_OF[items[i].intended["category"]]}
            return {"n": len(ids),
                    "flash": {d: share([(getattr(current[i], d), want[d](i)) for i in ids]) for d in want},
                    "arm": {d: share([(results[i][d], want[d](i)) for i in ids]) for d in want}}

        synthetic = [i for i in both if items.get(i) is not None and items[i].intended]
        by_platform = {p: written([i for i in synthetic if items[i].platform == p]) for p in PLATFORMS}
        out[arm] = {"items": len(results), "agree": agree, "written": written(synthetic), "by_platform": by_platform}
    return out
