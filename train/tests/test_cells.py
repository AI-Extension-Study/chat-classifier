import dataclasses, hashlib, json, platform, statistics
from collections import Counter
import pytest
from chatcls import cli, store, taxonomy as t
from chatcls.cells import GEN_CELLS_PER_BATCH, build_gen_batch, cell_from_dict, cell_to_dict, make_cells
from helpers import FIX, SMOKE_CELLS, load_lengths

VALUES = json.loads((t.REPO_ROOT / "train" / "config" / "cell_values.json").read_text(encoding="utf-8"))
LENGTHS = load_lengths()

def test_smoke_gen_batch_matches_file():
    text = build_gen_batch("gen-smoke-test-1", SMOKE_CELLS, t.load_prompt("generate-batch-prompt.txt"))
    assert text == (t.REPO_ROOT / "taxonomy" / "generate-batch-smoke-test.txt").read_text()

def test_train_and_test_cells_disjoint_and_stable():
    tr = make_cells(200, "train", 1, VALUES, LENGTHS); te = make_cells(200, "test", 2, VALUES, LENGTHS)
    assert not {c.person.occupation for c in tr} & {c.person.occupation for c in te}
    assert not {c.need.life_area for c in tr} & {c.need.life_area for c in te}
    assert not {c.style for c in tr} & {c.style for c in te}
    assert make_cells(200, "train", 1, VALUES, LENGTHS) == tr and tr[0].cell_id == "tr00001" and te[0].cell_id == "te00001"
    assert {c.need.category for c in tr} == set(t.TOPIC_CATEGORIES)
    assert all(1 <= n <= 6 and 2 <= w <= 300 for c in tr for n, w in c.messages.values())

def test_test_cells_follow_group_weights():
    te = make_cells(1000, "test", 2, VALUES, LENGTHS)
    for g, w in VALUES["test_group_weights"].items():
        assert abs(sum(t.GROUP_OF[c.need.category] == g for c in te) / 1000 - w) <= 0.06

def test_null_quantiles_refused():
    with pytest.raises(ValueError):
        make_cells(5, "train", 1, VALUES, {**LENGTHS, "user_messages_per_chat": {**LENGTHS["user_messages_per_chat"], "claude": None}})

def test_templates_share_reply_format():
    a, b = (t.load_prompt(n) for n in ("generate-batch-prompt.txt", "generate-batch-prompt.test.txt"))
    tail = lambda s: s[s.index("==================== REPLY FORMAT"):]
    assert tail(a) == tail(b) and "{{CELLS}}" in b and "{{BATCH_ID}}" in b and a != b

# Below: rules that the tests above leave unchecked.

def test_cell_values_are_the_planned_lists_and_weights():
    v = VALUES
    assert v["ages"] == ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    assert v["educations"] == ["high school diploma", "some college", "bachelor's degree", "graduate degree"]
    assert v["regions"] == ["the Northeast", "the Midwest", "the South", "the West"]
    assert v["techs"] == ["low", "medium", "high"]
    for key, size in [("occupations", 40), ("life_areas", 15), ("styles", 12)]:
        train, test = v[key]["train"], v[key]["test"]
        assert len(set(train)) == len(train) == size and len(set(test)) == len(test) == size
        assert not set(train) & set(test)
    assert v["test_group_weights"] == {"practical_guidance": 0.29, "seeking_information": 0.24, "writing": 0.24,
                                       "multimedia": 0.07, "technical_help": 0.05, "self_expression": 0.05,
                                       "other_unknown": 0.06}
    assert v["work_prob_by_group"] == {"writing": 0.45, "technical_help": 0.5, "practical_guidance": 0.2,
                                       "seeking_information": 0.2, "multimedia": 0.25, "self_expression": 0.05,
                                       "other_unknown": 0.1}
    intents = {"writing": (0.15, 0.85, 0), "practical_guidance": (0.75, 0.25, 0), "technical_help": (0.5, 0.5, 0),
               "multimedia": (0.2, 0.8, 0), "seeking_information": (0.9, 0.1, 0),
               "self_expression": (0.15, 0.15, 0.7), "other_unknown": (0.4, 0.2, 0.4)}
    assert v["intent_by_group"] == {g: dict(zip(t.INTENTS, w)) for g, w in intents.items()}
    # Every value fills one line of a rendered cell, so none may hold a line break or end in a space.
    lists = [v[k] for k in ("ages", "educations", "regions", "techs")]
    lists += [v[k][s] for k in ("occupations", "life_areas", "styles") for s in ("train", "test")]
    assert all(s and s == s.strip() and "\n" not in s for values in lists for s in values)

def test_train_categories_are_balanced_in_every_prefix():
    # A prefix is what exists if generation stops early.
    cells = make_cells(400, "train", 1, VALUES, LENGTHS)
    for m in (24, 50, 200, 400):
        counts = Counter(c.need.category for c in cells[:m])
        assert set(counts) == set(t.TOPIC_CATEGORIES) and set(counts.values()) <= {m // 24, -(-m // 24)}

def test_lengths_come_from_each_platforms_quantiles_rounded_and_clamped():
    flat = lambda x: {q: x for q in ("0.05", "0.1", "0.25", "0.5", "0.75", "0.9", "0.95")}
    lengths = {**LENGTHS,
               "user_messages_per_chat": {"chatgpt": flat(2.4), "gemini": flat(3.6), "claude": flat(0.0), "ai_mode": flat(9.0)},
               "words_per_user_message": {"chatgpt": flat(7.4), "gemini": flat(1.0), "claude": flat(250.6), "ai_mode": flat(900.0)}}
    cells = make_cells(30, "test", 3, VALUES, lengths)
    assert all(c.messages == {"chatgpt": (2, 7), "gemini": (4, 2), "claude": (1, 251), "ai_mode": (6, 300)} for c in cells)

def test_lengths_interpolate_linearly_between_quantile_points():
    # Words are 10 at 0.05, 20 at 0.5 and 100 at 0.95. Linear interpolation puts half the draws in
    # 10-20 and the mean at 37.5; drawing one of the three points instead would give a mean of 43.3.
    table = {"0.05": 10.0, "0.5": 20.0, "0.95": 100.0}
    lengths = {**LENGTHS, "words_per_user_message": {p: table for p in t.PLATFORMS}}
    words = [w for c in make_cells(1000, "train", 4, VALUES, lengths) for _, w in c.messages.values()]
    assert min(words) >= 10 and max(words) <= 100 and len(set(words)) > 80
    assert abs(sum(w <= 20 for w in words) / len(words) - 0.5) < 0.03
    assert abs(statistics.mean(words) - 37.5) < 2

def test_intent_and_purpose_follow_the_group():
    cells = make_cells(2400, "train", 5, VALUES, LENGTHS)
    for g in t.TOPIC_GROUPS:
        own = [c for c in cells if t.GROUP_OF[c.need.category] == g]
        for intent, w in VALUES["intent_by_group"][g].items():
            share = sum(c.need.intent == intent for c in own) / len(own)
            assert share == 0 if w == 0 else abs(share - w) < 0.1
        work = sum(c.need.purpose == "work" for c in own) / len(own)
        assert abs(work - VALUES["work_prob_by_group"][g]) < 0.1
    assert {c.need.purpose for c in cells} == {"work", "non_work"}

def test_cells_round_trip_through_json():
    cells = make_cells(30, "test", 2, VALUES, LENGTHS) + SMOKE_CELLS
    assert [cell_from_dict(json.loads(json.dumps(cell_to_dict(c)))) for c in cells] == cells

def test_gen_batch_refusals_and_placeholder_text():
    template = t.load_prompt("generate-batch-prompt.txt")
    six = make_cells(GEN_CELLS_PER_BATCH + 1, "train", 1, VALUES, LENGTHS)
    assert build_gen_batch("G0001", six[:-1], template).count("\nCELL tr0000") == GEN_CELLS_PER_BATCH
    for cells in ([], six, [SMOKE_CELLS[0], SMOKE_CELLS[0]]):
        with pytest.raises(ValueError):
            build_gen_batch("G0001", cells, template)
    for broken in (template.replace("{{CELLS}}", ""), template.replace("{{BATCH_ID}}", "G0001")):
        with pytest.raises(ValueError):
            build_gen_batch("G0001", SMOKE_CELLS, broken)
    odd = dataclasses.replace(SMOKE_CELLS[0], style="fills {{BATCH_ID}} and {{CELLS}} in my template")
    text = build_gen_batch("G0007", [odd], template)
    assert "\nstyle: fills {{BATCH_ID}} and {{CELLS}} in my template\n" in text
    assert "BATCH ID: G0007\n" in text and "BATCH,G0007\n" in text

def test_a_gen_batch_takes_more_cells_when_its_caller_allows_them():
    template = t.load_prompt("generate-batch-prompt.txt")
    seven = make_cells(7, "train", 1, VALUES, LENGTHS)
    assert build_gen_batch("G0001", seven[:6], template, max_cells=6).count("\nCELL tr0000") == 6
    with pytest.raises(ValueError, match="a generator batch holds 1 to 6 cells, not 7"):
        build_gen_batch("G0001", seven, template, max_cells=6)

def test_test_template_keeps_the_rules_markers():
    train, test = (t.load_prompt(n) for n in ("generate-batch-prompt.txt", "generate-batch-prompt.test.txt"))
    body = lambda s: s[s.index("==================== WHAT TO WRITE"):s.index("==================== CELLS")]
    assert body(train) != body(test)
    for marker in ("[assistant]", "[image attached]", "[file attached: name.ext]", "(truncated)", "80 words",
                   "em dashes", "SKIP line", "ChatGPT", "Gemini", "Claude", "Google AI Mode"):
        assert marker in body(train) and marker in body(test), marker

def test_cli_freezes_both_cell_pools_and_records_their_inputs(tmp_path, monkeypatch, capsys):
    assert cli.CELL_POOLS == {"cells-train": ("train", 400, 1), "cells-test": ("test", 1000, 2)}
    assert cli.PLATFORM_LENGTHS == t.REPO_ROOT / "train" / "config" / "platform_lengths.json"
    monkeypatch.setattr(cli, "CELL_POOLS", {"cells-train": ("train", 30, 1), "cells-test": ("test", 20, 2)})
    monkeypatch.setattr(cli, "PLATFORM_LENGTHS", FIX / "platform_lengths.json")
    assert cli.main(["cells"]) == 0
    assert [cell_from_dict(r) for r in store.read_records("cells-train")] == make_cells(30, "train", 1, VALUES, LENGTHS)
    assert [cell_from_dict(r) for r in store.read_records("cells-test")] == make_cells(20, "test", 2, VALUES, LENGTHS)
    manifest = json.loads((tmp_path / "MANIFEST.json").read_text())
    assert {name: pool["n"] for name, pool in manifest["pools"].items()} == {"cells-train": 30, "cells-test": 20}
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    assert manifest["cells"] == {
        "seeds": {"cells-train": 1, "cells-test": 2},
        "pool_sizes": {"cells-train": 30, "cells-test": 20},
        "cell_values_sha256": sha(t.REPO_ROOT / "train" / "config" / "cell_values.json"),
        "platform_lengths_sha256": sha(FIX / "platform_lengths.json"),
        "versions": {"python": platform.python_version()},
    }
    assert "cells-train (30 cells)" in capsys.readouterr().out
    with pytest.raises(store.PoolExists):
        cli.main(["cells"])

# Personas: occupation_rules gives each occupation its educations, and the occupations tied to an age their
# age bands; educations_by_age keeps a graduate degree away from 18-24.

def allowed_educations(values, occupation, age):
    rule = values["occupation_rules"][occupation]
    if age not in rule.get("ages", values["ages"]):
        return set()
    return set(rule["educations"]) & set(values["educations_by_age"].get(age, values["educations"]))

def test_no_cell_breaks_the_persona_table():
    for n, split, seed in ((400, "train", 1), (1000, "test", 2)):       # the sizes and seeds cli.CELL_POOLS freezes
        cells = make_cells(n, split, seed, VALUES, LENGTHS)
        for c in cells:
            assert c.person.education in allowed_educations(VALUES, c.person.occupation, c.person.age), c.person
            assert not (c.person.age == "18-24" and c.person.education == "graduate degree")
        # Every occupation, age and education still turns up.
        assert {c.person.occupation for c in cells} == set(VALUES["occupations"][split])
        assert {c.person.age for c in cells} == set(VALUES["ages"]) and {c.person.education for c in cells} == set(VALUES["educations"])

def test_the_persona_table_covers_every_occupation_and_age():
    rules = VALUES["occupation_rules"]
    occupations = VALUES["occupations"]["train"] + VALUES["occupations"]["test"]
    assert sorted(rules) == sorted(occupations)
    assert VALUES["educations_by_age"] == {"18-24": ["high school diploma", "some college", "bachelor's degree"]}
    for occupation, rule in rules.items():
        assert set(rule) in ({"educations"}, {"educations", "ages"}) and rule["educations"], occupation
        assert len(set(rule["educations"])) == len(rule["educations"]) and set(rule["educations"]) <= set(VALUES["educations"])
        assert len(set(rule.get("ages", []))) == len(rule.get("ages", [])) and set(rule.get("ages", [])) <= set(VALUES["ages"])
        for age in rule.get("ages", VALUES["ages"]):
            assert allowed_educations(VALUES, occupation, age), (occupation, age)
    # The five students are tied to the ages students have; no student is 55 or older.
    students = [o for o in occupations if "student" in o]
    assert len(students) == 5 and all("ages" in rules[o] and not {"55-64", "65+"} & set(rules[o]["ages"]) for o in students)

@pytest.mark.parametrize("change", [
    lambda v: v["occupation_rules"].pop("plumber"),                                  # an occupation with no rule
    lambda v: v["occupation_rules"]["plumber"]["educations"].append("doctorate"),   # an education not in the list
    lambda v: v["occupation_rules"]["plumber"].update(ages=["70-79"]),              # an age not in the list
    lambda v: v["occupation_rules"]["plumber"].update(educations=["graduate degree"]),  # nothing allowed at 18-24
    lambda v: v["occupation_rules"].update(astronaut={"educations": ["graduate degree"]}),  # a rule for no occupation
])
def test_make_cells_refuses_a_persona_table_with_a_gap(change):
    values = json.loads(json.dumps(VALUES))
    change(values)
    with pytest.raises(ValueError):
        make_cells(10, "test", 2, values, LENGTHS)
