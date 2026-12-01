# test_gold.py: the hand-labelled gold set (conftest.py points CHATCLS_DATA at tmp_path).
import json, re
import pytest
from chatcls import gold, relabel, stats, store
from chatcls.items import Item, Turn
from chatcls.taxonomy import GROUP_OF, TOPIC_CATEGORIES


def real(k, turns=None):
    return Item(f"wc{k}", "wildchat", "chatgpt", turns or (Turn("user", f"question {k}"),))


@pytest.fixture
def pilot(monkeypatch):
    """A pilot set holding real items wc0 to wc4 and two synthetic ones."""
    folder = relabel.folder()
    folder.mkdir(parents=True)
    ids = [["wc0", "syn-c1-chatgpt", "wc1"], ["wc2", "wc3", "syn-c1-gemini", "wc4"]]
    (folder / "batches.json").write_text(json.dumps([{"id": f"R{k:04d}", "item_ids": b, "paste": ""} for k, b in enumerate(ids, 1)]))
    long = "x" * 6000
    pools = {"real-train": [real(0), real(1), real(2)],
             "real-test": [real(3), real(4, (Turn("user", long), Turn("assistant", long), Turn("user", "and then?")))]}
    monkeypatch.setattr(gold.store, "read_pool", lambda name, **kw: pools[name])
    return pools


def test_the_gold_items_are_the_pilot_sets_real_chats_in_a_fixed_shuffled_order(pilot):
    ids = [i.item_id for i in gold.gold_items()]
    assert sorted(ids) == ["wc0", "wc1", "wc2", "wc3", "wc4"] and ids == [i.item_id for i in gold.gold_items()]


def test_the_page_holds_each_chat_as_the_labeller_saw_it_and_the_papers_definitions(pilot, tmp_path):
    path = gold.write_page(tmp_path / "LABEL.html", gold.gold_items())
    page = path.read_text(encoding="utf-8")
    raw = re.search(r'<script type="application/json" id="gold-data">(.*?)</script>', page, re.S).group(1)
    assert "<" not in raw and "{{" not in page.replace(raw, "")
    data = json.loads(raw)
    assert [g["name"] for g in data["groups"]] == ["writing", "practical_guidance", "technical_help", "multimedia",
                                                   "seeking_information", "self_expression", "other_unknown"]
    assert sorted(t["name"] for g in data["groups"] for t in g["topics"]) == sorted(TOPIC_CATEGORIES)
    assert all(GROUP_OF[t["name"]] == g["name"] and t["text"] for g in data["groups"] for t in g["topics"])
    assert [i["name"] for i in data["intents"]] == ["asking", "doing", "expressing"] and all(i["text"] for i in data["intents"])
    wc4 = next(i for i in data["items"] if i["id"] == "wc4")
    assert wc4["target"] == "and then?" and [t["role"] for t in wc4["context"]] == ["user", "assistant"]
    assert len(wc4["context"][0]["text"]) < 6000 and len(wc4["context"][1]["text"]) < 1600     # cut as the labeller saw them


def test_hand_labels_outside_the_label_sets_are_refused(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text(json.dumps({"labels": {"wc0": {"intent": "asking", "topic": "specific_info"}}}))
    assert gold.read_gold(path) == {"wc0": {"intent": "asking", "topic": "specific_info"}}
    path.write_text(json.dumps({"labels": {"wc0": {"intent": "unclear", "topic": "specific_info"}}}))
    with pytest.raises(ValueError, match="wc0: intent 'unclear' is not one of asking, doing, expressing"):
        gold.read_gold(path)


def test_each_labeller_is_scored_against_the_hand_labels(monkeypatch):
    hand = {"a": {"intent": "asking", "topic": "specific_info"}, "b": {"intent": "doing", "topic": "computer_programming"},
            "c": {"intent": "doing", "topic": "how_to_advice"}}
    def label(item_id, intent, topic, repeat=False):
        return store.LabelRecord(item_id, "L0001", 1, "non_work", intent, topic, GROUP_OF[topic], "x", "t", repeat)
    labels = [label("a", "asking", "specific_info"), label("b", "asking", "computer_programming"), label("c", "doing", "tutoring_or_teaching"),
              label("a", "asking", "specific_info", True)]
    monkeypatch.setattr(gold.store, "read_labels", lambda: labels)
    scores = gold.agreement(hand)
    first = scores["deepseek-flash, first label"]
    assert first["intent"] == {"n": 3, "accuracy": pytest.approx(2 / 3),
                               "kappa": pytest.approx(stats.cohen_kappa(["asking", "doing", "doing"], ["asking", "asking", "doing"]))}
    assert first["topic_group"]["accuracy"] == pytest.approx(1.0)           # tutoring and how-to are both practical guidance
    assert first["topic"]["accuracy"] == pytest.approx(2 / 3)
    assert scores["deepseek-flash, second label"]["intent"]["n"] == 1
