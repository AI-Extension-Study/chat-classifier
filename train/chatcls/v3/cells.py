"""v3's synthetic cells, and the generator pastes that show them to the model that writes the chats.

A cell is v1's made-up person, a v3 need (the main label and the Commercial flag the person's last message should have,
and a life area), a style, and for each platform the number of user messages and words per message. Each cell is
written once on each of the four platforms, so the platforms' chats share their needs (design: the synthetic test is
matched, and splits go by need).

The needs are balanced over the labels and the flag: STRATA_FILE (train/config/v3_cells.json) gives each (main label,
commercial) stratum its weight, slots turns the weights into the fewest whole slots (20), and make_cells deals the cells
shuffled rounds of the slots, so every 20 cells hold each stratum exactly as often as its weight says. Everything else
in a cell is drawn as v1's make_cells draws it (chatcls/cells.py): the person from the split's occupations and v1's
persona table, the life area and the style from the split's own lists in cell_values.json, and the lengths from each
platform's quantiles in platform_lengths.json. render_cell writes the format of taxonomy/v3-generate-smoke-test.txt.
"""

import math
import random
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Sequence

from chatcls import cells as v1
from chatcls.taxonomy import PLATFORMS, REPO_ROOT
from chatcls.v3.labels import MAIN_LABELS

STRATA_FILE = REPO_ROOT / "train" / "config" / "v3_cells.json"
CELLS_PER_PASTE = 8
_ID_PREFIX = {"train": "v3tr", "test": "v3te"}
_STRATUM_KEYS = {"main", "commercial", "weight"}


@dataclass(frozen=True)
class Need:
    main: str           # one of labels.MAIN_LABELS: what the last message should be
    commercial: bool    # whether the last message should be commercial
    life_area: str


@dataclass(frozen=True)
class Cell:
    cell_id: str                            # v3tr00001, ... or v3te00001, ...
    split: str                              # "train" or "test"
    person: v1.Person
    need: Need
    style: str
    messages: dict[str, tuple[int, int]]    # platform -> (user messages, words per user message)


def cell_to_dict(cell: Cell) -> dict:
    return {"cell_id": cell.cell_id, "split": cell.split, "person": asdict(cell.person), "need": asdict(cell.need),
            "style": cell.style, "messages": {platform: list(pair) for platform, pair in cell.messages.items()}}


def cell_from_dict(d: dict) -> Cell:
    return Cell(d["cell_id"], d["split"], v1.Person(**d["person"]), Need(**d["need"]), d["style"],
                {platform: (n, words) for platform, (n, words) in d["messages"].items()})


def slots(strata: list[dict]) -> list[tuple[str, bool]]:
    """The strata as the fewest slots that give each a whole number: each (main, commercial) pair, in the strata's
    order, as many times as its weight takes of them. v3_cells.json's weights make 20 slots: 4, 3, 1, then six 2s.

    The weights are read as the decimals written, so 0.15 is 3/20 exactly. Raises ValueError for no strata, a stratum
    that is not exactly {main, commercial, weight}, a main label outside MAIN_LABELS, a commercial value that is not
    true or false, a pair given twice, a weight that is not a number above 0, or weights that do not add up to 1.
    """
    if not isinstance(strata, list) or not strata:
        raise ValueError("strata: give a list of {main, commercial, weight}")
    pairs, weights = [], []
    for stratum in strata:
        if not isinstance(stratum, dict) or set(stratum) != _STRATUM_KEYS:
            raise ValueError(f"stratum {stratum!r}: give exactly main, commercial and weight")
        main, commercial, weight = stratum["main"], stratum["commercial"], stratum["weight"]
        if main not in MAIN_LABELS:
            raise ValueError(f"stratum {stratum!r}: main is not one of {', '.join(MAIN_LABELS)}")
        if not isinstance(commercial, bool):
            raise ValueError(f"stratum {stratum!r}: commercial is true or false")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError(f"stratum {stratum!r}: weight is a number above 0")
        if (main, commercial) in pairs:
            raise ValueError(f"stratum {main}, commercial {str(commercial).lower()} is given twice")
        pairs.append((main, commercial))
        weights.append(Fraction(str(weight)))
    if sum(weights) != 1:
        raise ValueError(f"the strata's weights add up to {float(sum(weights))}, not 1")
    n = math.lcm(*(weight.denominator for weight in weights))
    return [pair for pair, weight in zip(pairs, weights) for _ in range(int(weight * n))]


def make_cells(n: int, split: str, seed: int, values: dict, lengths: dict, strata: list[dict]) -> list[Cell]:
    """n cells for split ("train" or "test"), drawn by random.Random(seed), with ids v3tr00001, ... or v3te00001, ....

    values is v1's cell_values.json, lengths platform_lengths.json and strata v3_cells.json's strata, all parsed. The
    needs' main labels and flags come first, as shuffled rounds of slots(strata), so every 20 cells (one round) are
    exact and a run that stops early still has balanced cells. Then, per cell, as v1's make_cells draws them: the
    occupation from the split's list, the age and the education from v1's persona table, the region and the comfort
    with technology; the life area and the style from the split's lists; and each platform's user messages and words
    from its quantiles, rounded and clamped to 1-6 messages and 2-300 words. Raises ValueError for another split,
    strata slots refuses, a platform with null or missing quantiles, or a persona table with a gap.
    """
    if split not in _ID_PREFIX:
        raise ValueError(f"split {split!r} is not train or test")
    one_round = slots(strata)
    quantiles = {platform: (v1._quantiles(lengths, "user_messages_per_chat", platform),
                            v1._quantiles(lengths, "words_per_user_message", platform)) for platform in PLATFORMS}
    personas = v1._persona_table(values)
    rng = random.Random(seed)
    needs: list[tuple[str, bool]] = []
    while len(needs) < n:
        shuffled = list(one_round)
        rng.shuffle(shuffled)
        needs += shuffled
    cells = []
    for k, (main, commercial) in enumerate(needs[:n]):
        occupation = rng.choice(values["occupations"][split])
        age = rng.choice(list(personas[occupation]))
        education = rng.choice(personas[occupation][age])
        person = v1.Person(age, occupation, education, rng.choice(values["regions"]), rng.choice(values["techs"]))
        need = Need(main, commercial, rng.choice(values["life_areas"][split]))
        style = rng.choice(values["styles"][split])
        messages = {platform: (v1._draw(rng, per_chat, *v1._MESSAGES), v1._draw(rng, per_message, *v1._WORDS))
                    for platform, (per_chat, per_message) in quantiles.items()}
        cells.append(Cell(f"{_ID_PREFIX[split]}{k + 1:05d}", split, person, need, style, messages))
    return cells


def render_cell(cell: Cell) -> str:
    """The cell as its five lines, with no final newline. The person and messages lines are v1's."""
    person, need = cell.person, cell.need
    lengths = "; ".join(v1._length(platform, *cell.messages[platform]) for platform in PLATFORMS)
    return "\n".join([
        f"CELL {cell.cell_id}",
        f"person: {person.age}, {person.occupation}, {person.education}, lives in {person.region}, "
        f"comfort with technology: {person.tech}",
        f"need: kind {need.main}; commercial {'yes' if need.commercial else 'no'}; life area: {need.life_area}",
        f"style: {cell.style}",
        f"messages: {lengths}",
    ])


def build_gen_paste(batch_id: str, cells: Sequence[Cell], template: str) -> str:
    """The paste for a generator request: the template with the batch id and the cells, a blank line apart.

    Raises ValueError for no cells, more than CELLS_PER_PASTE, a cell id given twice, or a template without
    {{BATCH_ID}} and exactly one {{CELLS}}.
    """
    if not 1 <= len(cells) <= CELLS_PER_PASTE:
        raise ValueError(f"a generator paste holds 1 to {CELLS_PER_PASTE} cells, not {len(cells)}")
    ids = [cell.cell_id for cell in cells]
    if len(set(ids)) != len(ids):
        raise ValueError(f"a cell appears twice in the paste: {', '.join(ids)}")
    if "{{BATCH_ID}}" not in template or template.count("{{CELLS}}") != 1:
        raise ValueError("the template needs {{BATCH_ID}} and exactly one {{CELLS}}")
    # The batch id goes in first and the cells last, so a cell that quotes a placeholder is pasted as written, as in
    # v1's build_gen_batch. taxonomy/v3-generate-smoke-test.txt was made the same way.
    head, tail = template.replace("{{BATCH_ID}}", batch_id).split("{{CELLS}}")
    return head + "\n\n".join(render_cell(cell) for cell in cells) + tail
