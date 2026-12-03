"""v3's test site core: a pasted chat as an Item, the committed model file checked against v3's record, and its labels.

The site is for judging by hand what the evaluation measured. So it labels with the code the evaluation ran
(ModelFile.predict), and it serves the model file only when its sha256 is the one v3's record names
(store.recorded_sha256(3): reports/v3/metrics.json, which v3-eval wrote for the file it evaluated). MODEL_PATH is a
byte copy of that file, candidate B, committed because git ignores data/. site_app.py adds the page and the endpoints.

parse_chat and _PREFIX are the earlier test site's (branch test-site, train/chatcls/site.py), copied as reviewed.
"""

import hashlib
import re
from pathlib import Path

from chatcls import store
from chatcls.items import Item, Turn
from chatcls.taxonomy import REPO_ROOT
from chatcls.v3.labels import MAIN_LABELS
from chatcls.v3.model_file import ModelFile, read_model

MAX_CHARS = 20_000
VERSION = 3
MODEL_PATH = REPO_ROOT / "model" / "v3-candidate-B.bin"
# The file v3's record names (its model.path), relative to the repo. The refusals say to copy it.
_EVALUATED = "data/models/v3-candidate-B.bin"

# re.ASCII keeps IGNORECASE to ASCII letters: without it, "uſer:" (with a long s) would start a user turn.
_PREFIX = re.compile("(user|assistant) *:", re.IGNORECASE | re.ASCII)


def parse_chat(text: str) -> Item:
    """The chat as an Item. A line that starts with user: or assistant: (any case, spaces allowed before the colon)
    starts a turn holding the rest of that line, and the lines after it join that turn with newlines. Text before
    the first such line, or with none, is a user turn. Each turn is stripped of the blank space around it, and a turn
    left empty is dropped. The item's id, source and platform are "site", none of the study's: the models read only
    the turns.

    Raises ValueError, with a message for the tester, for text over MAX_CHARS characters, for text that leaves no
    turn, and for a last turn that is not the user's, since the last turn is the message labelled.
    """
    if len(text) > MAX_CHARS:
        raise ValueError(f"The chat is {len(text):,} characters; the limit is {MAX_CHARS:,}.")
    parts = [("user", [])]
    # Split at "\n" alone: str.splitlines() also splits at U+2028, U+0085 and others, and joining the lines with
    # "\n" would then change the text typed. A turn's text is what was typed between its prefix and the next.
    for line in text.split("\n"):
        prefix = _PREFIX.match(line)
        if prefix:
            parts.append((prefix.group(1).lower(), [line[prefix.end():]]))
        else:
            parts[-1][1].append(line)
    stripped = [(role, "\n".join(lines).strip()) for role, lines in parts]
    turns = tuple(Turn(role, body) for role, body in stripped if body)
    if not turns:
        raise ValueError("Type a chat to label.")
    if turns[-1].role != "user":
        raise ValueError("The last turn must be the user's message to label.")
    return Item("site", "site", "site", turns)


def load_model(path: Path = MODEL_PATH) -> ModelFile:
    """The model file at path, read with read_model, which checks its sha256 trailer and its header.

    Raises ValueError, naming what to fix, for a missing file, a missing record, and a file whose sha256 is not the one
    v3's record names: the site would show labels from a model the reports do not describe. The file is hashed before
    read_model parses it, so that any other file, a damaged one included, is refused with both sha256 values; and the
    model read_model returns is checked too, since it reads the file again.

    The default is MODEL_PATH as it was when this module loaded: to read another path, pass it.
    """
    path = Path(path)
    record = store.reports_dir() / f"v{VERSION}" / "metrics.json"
    if not path.is_file():
        raise ValueError(f"There is no model file at {path}: copy {_EVALUATED} there, the file v3's evaluation read.")
    recorded = store.recorded_sha256(VERSION)
    if recorded is None:
        raise ValueError(f"{path} cannot be checked: v3's record, {record}, is missing; restore it from git "
                         "(reports/v3/metrics.json).")
    found = hashlib.sha256(path.read_bytes()).hexdigest()
    if found != recorded:
        raise ValueError(_not_v3s(path, found, recorded, record))
    model = read_model(path)
    if model.sha256 != recorded:
        raise ValueError(_not_v3s(path, model.sha256, recorded, record))
    return model


def _not_v3s(path: Path, found: str, recorded: str, record: Path) -> str:
    return (f"{path} has sha256 {found}, but v3's record, {record}, names {recorded}: the site serves only the file "
            f"v3's evaluation read. Copy {_EVALUATED} over it.")


def label_chat(model: ModelFile, text: str) -> dict:
    """v3's labels for the chat: ModelFile.predict's for parse_chat(text), as plain floats.

        {"main": {"label": str, "probabilities": {label: float}}, "commercial": {"label": "yes" | "no",
         "probability": float}}

    The main probabilities are by label in MAIN_LABELS order, the decision order, and the Commercial probability is
    that of yes. Raises ValueError, before the model runs: first for text that is not valid Unicode (JSON can carry
    half of a character, a lone surrogate such as "\\ud800", which the tokenizer refuses with a TypeError), then with
    parse_chat's message for a chat it refuses.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as error:
        code = ord(text[error.start])
        raise ValueError(f"The text has a broken character at position {error.start + 1:,} (U+{code:04X}, often half "
                         "of an emoji): delete it and send again.") from None
    item = parse_chat(text)
    (predicted,) = model.predict([item])
    # read_model refuses a file whose labels are not MAIN_LABELS in that order, so main_probs lines up with them.
    return {"main": {"label": predicted.main,
                     "probabilities": dict(zip(MAIN_LABELS, predicted.main_probs.tolist(), strict=True))},
            "commercial": {"label": "yes" if predicted.commercial else "no",
                           "probability": float(predicted.commercial_prob)}}
