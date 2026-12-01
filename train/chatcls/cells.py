"""Synthetic cells, and the generator batches that show them to the chatbot.

A cell is a made-up person, a need (purpose, intent and topic category of the last user message,
and a life area), a style, and for each platform the number of user messages and words per message.
make_cells draws them from train/config/cell_values.json and train/config/platform_lengths.json.
In cell_values.json, test_group_weights are the topic group shares in the paper's Section 5.2;
work_prob_by_group and intent_by_group were set by hand to vary the chats, and the labeller decides
the real labels. occupation_rules and educations_by_age were set by hand so that a person's job, age
and schooling fit together: each occupation's allowed educations (mostly a floor), age bands for the
students and the jobs that need a graduate degree, and no graduate degree at 18-24. render_cell
writes the format of taxonomy/generate-batch-smoke-test.txt.
"""

import bisect
import random
from dataclasses import asdict, dataclass
from typing import Sequence

from chatcls.taxonomy import GROUP_OF, INTENTS, PLATFORMS, TOPIC_CATEGORIES, TOPIC_GROUPS

# build_gen_batch's default cap; the paste loop passes gen_cells_per_batch from batching.json instead.
GEN_CELLS_PER_BATCH = 5

_ID_PREFIX = {"train": "tr", "test": "te"}
# Need.purpose holds the label values; the generator prompts call non_work "personal".
_PURPOSE_WORD = {"work": "work", "non_work": "personal"}
# The quantile range u is drawn from: the export quantiles stop at 0.05 and 0.95.
_U_RANGE = (0.05, 0.95)
_MESSAGES = (1, 6)     # user messages per chat
_WORDS = (2, 300)      # words per user message


@dataclass(frozen=True)
class Person:
    age: str
    occupation: str
    education: str
    region: str     # "the South", so the cell reads "lives in the South"
    tech: str       # comfort with technology: low, medium or high


@dataclass(frozen=True)
class Need:
    purpose: str     # "work" or "non_work", as in store.LabelRecord.work
    intent: str      # one of taxonomy.INTENTS
    category: str    # one of the 24 categories
    life_area: str


@dataclass(frozen=True)
class Cell:
    cell_id: str
    split: str                              # "train" or "test"
    person: Person
    need: Need
    style: str
    messages: dict[str, tuple[int, int]]    # platform -> (user messages, words per user message)


def cell_to_dict(cell: Cell) -> dict:
    return {"cell_id": cell.cell_id, "split": cell.split, "person": asdict(cell.person), "need": asdict(cell.need),
            "style": cell.style, "messages": {platform: list(pair) for platform, pair in cell.messages.items()}}


def cell_from_dict(d: dict) -> Cell:
    return Cell(d["cell_id"], d["split"], Person(**d["person"]), Need(**d["need"]), d["style"],
                {platform: (n, words) for platform, (n, words) in d["messages"].items()})


def make_cells(n: int, split: str, seed: int, values: dict, lengths: dict) -> list[Cell]:
    """n cells for split ("train" or "test"), drawn by random.Random(seed).

    values is cell_values.json and lengths is platform_lengths.json, both parsed. Train categories
    come from shuffled rounds of the 24, so each appears floor(n/24) or ceil(n/24) times; test
    categories take a group by test_group_weights, then a category uniformly within it. Purpose and
    intent are drawn by the group's weights. The person is drawn so that the parts fit together: the
    occupation uniformly from the split's list, then the age uniformly from the ages its
    occupation_rules entry allows (all, if it names none), then the education uniformly from those
    that entry allows at that age under educations_by_age; region and comfort with technology
    uniformly. The life area and style are drawn uniformly from the split's lists. Each platform's
    user messages and words come from its quantiles: u from U(0.05, 0.95), interpolated linearly
    between the quantile points, then rounded and clamped to 1-6 messages and 2-300 words, by two
    independent draws. Raises ValueError if a platform's quantiles are null or missing, or if the
    persona table leaves an occupation or one of its ages with nothing to draw.
    """
    if split not in _ID_PREFIX:
        raise ValueError(f"split {split!r} is not train or test")
    quantiles = {platform: (_quantiles(lengths, "user_messages_per_chat", platform),
                            _quantiles(lengths, "words_per_user_message", platform)) for platform in PLATFORMS}
    personas = _persona_table(values)
    rng = random.Random(seed)
    train_categories = _train_categories(n, rng) if split == "train" else []
    cells = []
    for k in range(n):
        category = train_categories[k] if split == "train" else _test_category(rng, values["test_group_weights"])
        group = GROUP_OF[category]
        occupation = rng.choice(values["occupations"][split])
        age = rng.choice(list(personas[occupation]))
        education = rng.choice(personas[occupation][age])
        person = Person(age, occupation, education, rng.choice(values["regions"]), rng.choice(values["techs"]))
        purpose = "work" if rng.random() < values["work_prob_by_group"][group] else "non_work"
        intent = _weighted(rng, INTENTS, values["intent_by_group"][group])
        need = Need(purpose, intent, category, rng.choice(values["life_areas"][split]))
        style = rng.choice(values["styles"][split])
        messages = {platform: (_draw(rng, per_chat, *_MESSAGES), _draw(rng, per_message, *_WORDS))
                    for platform, (per_chat, per_message) in quantiles.items()}
        cells.append(Cell(f"{_ID_PREFIX[split]}{k + 1:05d}", split, person, need, style, messages))
    return cells


def _persona_table(values: dict) -> dict[str, dict[str, list[str]]]:
    """occupation -> {age: the educations a person of that occupation and age may have}, from
    occupation_rules and educations_by_age, for every occupation of both splits. Ages and educations
    keep the order of values["ages"] and values["educations"], so the file's list order never decides
    which draw gives which value.

    Raises ValueError for an occupation with no rule or a rule for no occupation, an age or education
    that is not in the lists, or an allowed age at which the occupation has no education left.
    """
    rules, by_age = values["occupation_rules"], values["educations_by_age"]
    occupations = values["occupations"]["train"] + values["occupations"]["test"]
    if sorted(rules) != sorted(occupations):
        raise ValueError("occupation_rules must have one entry per occupation; check "
                         + ", ".join(sorted(set(rules) ^ set(occupations))))
    ages_named = set(by_age) | {age for rule in rules.values() for age in rule.get("ages", [])}
    educations_named = {e for rule in rules.values() for e in rule["educations"]}
    educations_named |= {e for allowed in by_age.values() for e in allowed}
    unknown = (ages_named - set(values["ages"])) | (educations_named - set(values["educations"]))
    if unknown:
        raise ValueError(f"occupation_rules or educations_by_age name values not in the lists: {', '.join(sorted(unknown))}")
    table = {}
    for occupation in occupations:
        rule = rules[occupation]
        ages = rule.get("ages", values["ages"])
        table[occupation] = {age: [e for e in values["educations"]
                                   if e in rule["educations"] and e in by_age.get(age, values["educations"])]
                             for age in values["ages"] if age in ages}
        empty = [age for age, educations in table[occupation].items() if not educations]
        if empty or not table[occupation]:
            raise ValueError(f"occupation_rules: {occupation} has no education allowed at {', '.join(empty) or 'any age'}")
    return table


def _quantiles(lengths: dict, key: str, platform: str) -> list[tuple[float, float]]:
    """The platform's (quantile, value) points under lengths[key], sorted by quantile."""
    table = lengths[key].get(platform)
    if table is None:
        raise ValueError(f"platform_lengths.json has no {key} quantiles for {platform} (null below 50 chats), "
                         "and every cell needs all four platforms")
    points = sorted((float(q), float(value)) for q, value in table.items())
    if len(points) < 2 or points[0][0] > _U_RANGE[0] or points[-1][0] < _U_RANGE[1]:
        raise ValueError(f"platform_lengths.json: the {key} quantiles for {platform} do not span "
                         f"{_U_RANGE[0]} to {_U_RANGE[1]}")
    return points


def _draw(rng: random.Random, points: list[tuple[float, float]], low: int, high: int) -> int:
    u = rng.uniform(*_U_RANGE)
    qs = [q for q, _ in points]
    k = min(max(bisect.bisect_right(qs, u) - 1, 0), len(points) - 2)    # points[k] and points[k + 1] bracket u
    (q0, v0), (q1, v1) = points[k], points[k + 1]
    return min(max(round(v0 + (v1 - v0) * (u - q0) / (q1 - q0)), low), high)


def _weighted(rng: random.Random, names: Sequence[str], weights: dict[str, float]) -> str:
    # The names' order, not the file's key order, fixes which draw gives which name.
    return rng.choices(names, weights=[weights[name] for name in names])[0]


def _test_category(rng: random.Random, group_weights: dict[str, float]) -> str:
    group = _weighted(rng, TOPIC_GROUPS, group_weights)
    return rng.choice([category for category in TOPIC_CATEGORIES if GROUP_OF[category] == group])


def _train_categories(n: int, rng: random.Random) -> list[str]:
    """Shuffled rounds of the 24 categories, cut to n. Any prefix of the cells is as balanced as it
    can be, so stopping generation early still covers every category evenly."""
    categories: list[str] = []
    while len(categories) < n:
        one_round = list(TOPIC_CATEGORIES)
        rng.shuffle(one_round)
        categories += one_round
    return categories[:n]


def render_cell(cell: Cell) -> str:
    """The cell as its five lines, with no final newline."""
    person, need = cell.person, cell.need
    lengths = "; ".join(_length(platform, *cell.messages[platform]) for platform in PLATFORMS)
    return "\n".join([
        f"CELL {cell.cell_id}",
        f"person: {person.age}, {person.occupation}, {person.education}, lives in {person.region}, "
        f"comfort with technology: {person.tech}",
        f"need: purpose {_PURPOSE_WORD[need.purpose]}; intent {need.intent}; category {need.category}; "
        f"life area: {need.life_area}",
        f"style: {cell.style}",
        f"messages: {lengths}",
    ])


def _length(platform: str, messages: int, words: int) -> str:
    return f"{platform} {messages} (about {words} words{'' if messages == 1 else ' each'})"


def build_gen_batch(batch_id: str, cells: Sequence[Cell], template: str, max_cells: int = GEN_CELLS_PER_BATCH) -> str:
    """The paste for a generator batch: the template with the batch id and the cells, a blank line apart.

    Raises ValueError for no cells, more than max_cells, a cell id given twice, or a template without
    {{BATCH_ID}} and exactly one {{CELLS}}. The paste loop passes max_cells from batching.json.
    """
    if not 1 <= len(cells) <= max_cells:
        raise ValueError(f"a generator batch holds 1 to {max_cells} cells, not {len(cells)}")
    ids = [cell.cell_id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a cell appears twice in the batch: {', '.join(ids)}")
    if "{{BATCH_ID}}" not in template or template.count("{{CELLS}}") != 1:
        raise ValueError("the template needs {{BATCH_ID}} and exactly one {{CELLS}}")
    # The batch id goes in first and the cells last, so a cell that quotes a placeholder is pasted as
    # written. taxonomy/generate-batch-smoke-test.txt was made the same way.
    head, tail = template.replace("{{BATCH_ID}}", batch_id).split("{{CELLS}}")
    return head + "\n\n".join(render_cell(cell) for cell in cells) + tail
