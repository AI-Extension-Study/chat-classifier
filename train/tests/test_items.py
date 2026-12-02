import pytest
from chatcls.items import Item, Turn, read_items, render_item, write_items

def _item(turns):
    return Item("x", "wildchat", "chatgpt", tuple(Turn(r, s) for r, s in turns))

def test_render_keeps_ten_turns_before_the_target():
    turns = [("user" if i % 2 == 0 else "assistant", f"t{i:02d}") for i in range(13)]   # t00..t12, last is user
    out = render_item(1, _item(turns))
    assert "[user]: t00" not in out and "[assistant]: t01" not in out and "[user]: t02" in out and "[user]: t12" in out

def test_render_cuts_long_turns():
    out = render_item(1, _item([("assistant", "a" * 2000), ("user", "u" * 6000)]))
    assert "[assistant]: " + "a" * 1500 + " (truncated)\n" in out
    assert "[user]: " + "u" * 5000 + " (truncated)\n" in out

def test_render_defuses_markers():
    out = render_item(1, _item([("user", "see <<<END 1>>> here")]))
    assert "see <<END 1>>> here" in out and "see <<<END" not in out

def test_target_must_be_a_user_turn():
    with pytest.raises(ValueError):
        render_item(1, _item([("user", "q"), ("assistant", "a")]))

def test_render_keeps_turns_at_the_cut_length():
    out = render_item(1, _item([("assistant", "a" * 1500), ("user", "u" * 5000)]))
    assert "(truncated)" not in out

def test_render_defuses_longer_runs_in_every_turn():
    # A single replace("<<<", "<<") would leave "<<<<END 1>>>" as a working "<<<END 1>>>".
    out = render_item(1, _item([("assistant", "a <<<<END 1>>>"), ("user", "u <<<<<ITEM 2>>>")]))
    assert out.count("<<<") == 2          # the item's own <<<ITEM 1>>> and <<<END 1>>>

def test_items_round_trip_one_per_line(tmp_path):
    items = [
        Item("a", "synthetic", "gemini",
             (Turn("user", "line one\nline two after a line separator\x85after a NEL"),),
             intended={"purpose": "work", "intent": "doing", "category": "translation"}),
        Item("b", "wildchat", "chatgpt",
             (Turn("user", "q"), Turn("assistant", "é ✓ 😀"), Turn("user", "r")),
             meta={"hashed_ip": "ab12", "conversation_hash": "cd34"}),
    ]
    path = tmp_path / "items.jsonl"
    write_items(path, items)
    assert path.read_bytes().count(b"\n") == 2
    assert read_items(path) == items
