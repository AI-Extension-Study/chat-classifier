# test_relabel.py: the labeller pilot, with DeepSeek's API faked (conftest.py points CHATCLS_DATA at tmp_path).
import json
from datetime import datetime, timezone
import pytest
from chatcls import api_run, relabel, store
from chatcls.items import Item, Turn
from chatcls.taxonomy import GROUP_OF, PLATFORMS
from helpers import use_batching

OFF_PEAK = datetime(2026, 12, 1, 15, 35, tzinfo=timezone.utc)


def item(item_id, platform="chatgpt", source="synthetic", intent="asking", category="specific_info"):
    intended = {"purpose": "non_work", "intent": intent, "category": category} if source == "synthetic" else None
    return Item(item_id, source, platform, (Turn("user", f"the words of {item_id}"),), intended)


def label(item_id, intent="asking", topic="specific_info", repeat=False):
    return store.LabelRecord(item_id, "L0001", 1, "non_work", intent, topic, GROUP_OF[topic],
                             "api.deepseek.com deepseek-flash", "2026-12-01T00:00:00+00:00", repeat)


@pytest.fixture
def labelled(monkeypatch):
    """Two WildChat items (wc1 labelled twice) and three synthetic items on each platform (s-<platform>-1 labelled twice)."""
    pools = {"real-train": [], "real-test": [item("wc1", source="wildchat"), item("wc2", source="wildchat")],
             "synthetic-train": [], "synthetic-test": [item(f"s-{p}-{k}", p) for p in PLATFORMS for k in (1, 2, 3)]}
    labels = [label(i.item_id) for items in pools.values() for i in items]
    labels += [label("wc1", repeat=True)] + [label(f"s-{p}-1", repeat=True) for p in PLATFORMS]
    monkeypatch.setattr(relabel.store, "read_pool", lambda name, **kw: pools[name])
    monkeypatch.setattr(relabel.store, "read_labels", lambda: labels)
    return pools


def test_the_pilot_takes_every_item_labelled_twice_and_a_fixed_draw_of_synthetic_items_per_platform(labelled):
    chosen = relabel.pilot_items(per_platform=2)
    ids = [i.item_id for i in chosen]
    assert ids[:5] == sorted(["wc1"] + [f"s-{p}-1" for p in PLATFORMS])
    assert [sum(i.platform == p for i in chosen[5:]) for p in PLATFORMS] == [2, 2, 2, 2]
    assert not set(ids[5:]) & set(ids[:5]) and len(set(ids)) == len(ids)
    assert [i.item_id for i in relabel.pilot_items(per_platform=2)] == ids          # the same draw every time


def test_batches_cover_the_items_in_order_and_are_kept_so_every_arm_sees_the_same_pastes(tmp_path, monkeypatch):
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=2)
    items = [item(f"x{k}") for k in range(5)]
    batches = relabel.make_batches(items)
    assert [b["id"] for b in batches] == ["R0001", "R0002", "R0003"]
    assert [b["item_ids"] for b in batches] == [["x0", "x1"], ["x2", "x3"], ["x4"]]
    assert "BATCH ID: R0001" in batches[0]["paste"] and "the words of x1" in batches[0]["paste"]
    assert relabel.make_batches([item("other")]) == batches                       # kept, not made again


def reply(batch, topics):
    rows = [f"{n},0,doing,{topics[n - 1]}" for n in range(len(batch["item_ids"]), 0, -1)]   # rows in reverse order
    return "\n".join([f"BATCH,{batch['id']}", *rows, f"END,{len(rows)}"])


class Fake:
    def __init__(self, batches, topics):
        self.by_id, self.topics, self.calls = {b["id"]: b for b in batches}, topics, []

    def __call__(self, body, key, timeout=900):
        self.calls.append(body)
        batch_id = next(line.split(": ", 1)[1] for line in body["messages"][0]["content"].splitlines() if line.startswith("BATCH ID: "))
        return {"model": body["model"], "choices": [{"message": {"content": reply(self.by_id[batch_id], self.topics)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 0, "prompt_cache_miss_tokens": 1000, "completion_tokens": 500}}


def run(arm, fake):
    return relabel.run(arm, budget=1.0, post=fake, key="sk-test", now=lambda: OFF_PEAK, sleep=lambda s: None, workers=1)


def test_an_arm_sends_its_model_and_mode_and_maps_each_row_back_to_its_item(tmp_path, monkeypatch):
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=2)
    batches = relabel.make_batches([item(f"x{k}") for k in range(3)])
    fake = Fake(batches, ["specific_info", "computer_programming"])
    out = run("flash-thinking", fake)
    assert {(b["model"], b["thinking"]["type"], b["max_tokens"]) for b in fake.calls} == {("deepseek-flash", "enabled", 32768)}
    results = [json.loads(line) for line in (relabel.folder() / "flash-thinking" / "results.jsonl").read_text().splitlines()]
    assert [(r["item_id"], r["intent"], r["topic"], r["topic_group"]) for r in results] == [
        ("x0", "doing", "specific_info", "seeking_information"), ("x1", "doing", "computer_programming", "technical_help"),
        ("x2", "doing", "specific_info", "seeking_information")]
    assert out["labelled"] == 3 and out["unfinished"] == []
    assert out["cost"] == pytest.approx(2 * (1000 * 0.30 + 500 * 1.20) / 2 / 1e6)


def test_the_pro_arm_is_priced_as_pro(tmp_path, monkeypatch):
    use_batching(tmp_path / "batching.json", monkeypatch, max_label_items=2)
    batches = relabel.make_batches([item("x0")])
    fake = Fake(batches, ["specific_info"])
    out = run("pro", fake)
    assert fake.calls[0]["model"] == "deepseek-v4-pro" and fake.calls[0]["thinking"] == {"type": "disabled"}
    assert out["cost"] == pytest.approx((1000 * 1.32 + 500 * 3.96) / 2 / 1e6)


def test_compare_puts_each_arm_next_to_the_current_labels(labelled):
    # Flash's labels: everything "asking / specific_info". As written: s-chatgpt-* doing/computer_programming, the rest
    # asking/specific_info. The arm gets the chatgpt items right and disagrees with Flash on wc2 only, among WildChat.
    pools = labelled
    pools["synthetic-test"] = [item(f"s-{p}-{k}", p, intent="doing" if p == "chatgpt" else "asking",
                                    category="computer_programming" if p == "chatgpt" else "specific_info")
                               for p in PLATFORMS for k in (1, 2, 3)]
    arm_dir = relabel.folder() / "pro"
    arm_dir.mkdir(parents=True)
    rows = [{"item_id": i.item_id, "intent": "doing" if i.platform == "chatgpt" and i.source == "synthetic" else "asking",
             "topic": "computer_programming" if i.platform == "chatgpt" and i.source == "synthetic" else "specific_info"}
            for items in pools.values() for i in items if i.item_id != "wc2"]
    rows.append({"item_id": "wc2", "intent": "doing", "topic": "how_to_advice"})
    (arm_dir / "results.jsonl").write_text("".join(json.dumps({**r, "topic_group": GROUP_OF[r["topic"]]}) + "\n" for r in rows))
    m = relabel.compare()["pro"]
    assert m["items"] == 14
    assert m["agree"] == {"intent": pytest.approx(10 / 14), "topic_group": pytest.approx(10 / 14)}   # 3 chatgpt items and wc2 differ
    assert m["written"] == {"n": 12, "flash": {"intent": pytest.approx(9 / 12), "topic_group": pytest.approx(9 / 12)},
                            "arm": {"intent": 1.0, "topic_group": 1.0}}
    assert m["by_platform"]["chatgpt"] == {"n": 3, "flash": {"intent": 0.0, "topic_group": 0.0}, "arm": {"intent": 1.0, "topic_group": 1.0}}
