"""Test helpers shared by the generator tests and the paste-loop tests."""

import json
import os
import subprocess
from pathlib import Path

from chatcls import taxonomy as t
from chatcls.cells import Cell, Need, Person

FIX = t.REPO_ROOT / "train" / "tests" / "fixtures"

# The two cells of taxonomy/generate-batch-smoke-test.txt. c0002's purpose is the taxonomy value
# non_work, which the paste shows as "personal".
SMOKE_CELLS = [
    Cell("c0001", "train",
         Person("45-54", "office manager at a small construction company", "high school diploma", "the South", "medium"),
         Need("work", "doing", "personal_writing_or_communication", "job"),
         "polite, full sentences, a few typos",
         {"chatgpt": (2, 25), "gemini": (1, 30), "claude": (2, 35), "ai_mode": (1, 10)}),
    Cell("c0002", "train",
         Person("18-24", "nursing student", "some college", "the West", "high"),
         Need("non_work", "asking", "health_fitness_beauty_or_self_care", "sleep"),
         "all lowercase, abbreviations, fragments",
         {"chatgpt": (3, 12), "gemini": (2, 10), "claude": (1, 25), "ai_mode": (2, 6)}),
]

# ChatGPT's reply to that paste: 8 conversations, batch gen-smoke-test-1.
SMOKE_GEN_REPLY = (t.REPO_ROOT / "taxonomy" / "generate-batch-smoke-test.reply.txt").read_text(encoding="utf-8")


def cut_block(text: str, cell: str, platform: str) -> str:
    """text without the <<<CHAT cell platform>>> block, its two marker lines included."""
    start = text.index(f"<<<CHAT {cell} {platform}>>>\n")
    end_line = f"<<<END {cell} {platform}>>>\n"
    end = text.index(end_line, start) + len(end_line)
    return text[:start] + text[end:]


def load_lengths() -> dict:
    """A made-up platform_lengths.json, shaped like the real one. A fresh dict on every call."""
    return json.loads((FIX / "platform_lengths.json").read_text(encoding="utf-8"))


# The batch sizes the tests were written for, train/config/batching.json's first values. conftest.py points
# $CHATCLS_BATCHING at them in every test, so tuning the committed file changes no test.
BATCHING = {"max_label_items": 40, "max_paste_chars": 60000, "gen_cells_per_batch": 5, "max_open_batches": 3}


def use_batching(path, monkeypatch, **changes) -> None:
    """Write BATCHING with changes to path and point $CHATCLS_BATCHING at it. A change to None drops its key."""
    values = {key: value for key, value in {**BATCHING, **changes}.items() if value is not None}
    path.write_text(json.dumps(values), encoding="utf-8")
    monkeypatch.setenv("CHATCLS_BATCHING", str(path))


RUN_SH = t.REPO_ROOT / "train" / "config" / "round-run.sh"


class Runner:
    """Runs a round folder's run.sh with pbcopy and pbpaste faked by a file, the clipboard. broken_copy makes
    pbcopy lose what it is given, as a clipboard that refuses the text would."""

    def __init__(self, folder: Path, scratch: Path, broken_copy: bool = False):
        self.folder, self.clip = folder, scratch / "clipboard"
        fake = scratch / "fakebin"
        fake.mkdir(exist_ok=True)
        copy = "cat > /dev/null\n" if broken_copy else 'cat > "$FAKE_CLIPBOARD"\n'
        for name, body in (("pbcopy", copy), ("pbpaste", 'cat "$FAKE_CLIPBOARD" 2>/dev/null\nexit 0\n')):
            (fake / name).write_text("#!/bin/bash\n" + body)
            (fake / name).chmod(0o755)
        self.env = {**os.environ, "PATH": f"{fake}:{os.environ['PATH']}", "FAKE_CLIPBOARD": str(self.clip)}

    def __call__(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run([str(self.folder / "run.sh"), *args], env=self.env, capture_output=True, text=True)

    def put(self, text: str) -> None:
        """Put text on the clipboard, as ChatGPT's copy button would."""
        self.clip.write_bytes(text.encode("utf-8"))

    def held(self) -> bytes:
        return self.clip.read_bytes() if self.clip.exists() else b""
