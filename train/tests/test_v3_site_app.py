"""v3's test site app (chatcls/v3/site_app.py): the page, POST /label and the start.

The app runs in FastAPI's TestClient, started on test_v3_site.py's toy model file through site.MODEL_PATH, which the app
reads at start, with v3's record faked in conftest.py's reports folder. The page holds only the text box, the Classify
button and the labels (user, 2026-12-03): its label names are checked against the v3 design's labels section, and the
earlier page's notes, legend and footer, taken from that section and from v3's committed record, are checked gone.
These tests only read the design and the record."""

import json
import os
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from importlib import metadata

import anyio
import pytest
from fastapi.testclient import TestClient
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from chatcls.taxonomy import REPO_ROOT
from chatcls.v3 import model_file, site, site_app
from chatcls.v3.labels import MAIN_LABELS
# toy and toy_onnx are test_v3_site.py's fixtures: imported here, pytest finds them for this module too.
from test_v3_site import BROKEN_CHARACTER, CHAT, EMPTY, LAST, MESSAGE, sha256_of, toy, toy_onnx, write_record

TITLE = "Chat classifier"
# The page's one line of guidance. "participant" is the study's privacy safeguard: no participant's chat goes in.
PLACEHOLDER = "Type a message to classify… (no participant chats please)"
# Every word on the page, in page order: the button's two states (the second only while a request waits), the line
# shown when one waits over about 3 seconds, and the rows' names. Errors and percentages come from the script.
WORDS = [TITLE, "Classify", "Thinking…", "Waking up the server… (up to a minute)", "Social / other", "Make / change",
         "Navigational", "Fact lookup", "Explanation / advice", "Commercial"]
TOO_LARGE = "The request is over 200,000 bytes; a chat to label has at most 20,000 characters."
NOT_A_CHAT = 'Send the chat as JSON: {"text": "..."}.'
MAX_BODY = 200_000
DESIGN = REPO_ROOT / "docs" / "superpowers" / "specs" / "2026-12-02-classifier-v3-design.md"
# v3's committed record, read by path: conftest.py points store.reports_dir() at an empty folder.
RECORD = REPO_ROOT / "reports" / "v3" / "metrics.json"


@pytest.fixture
def served(toy, monkeypatch):
    """The app started in a TestClient on the toy model file, through site.MODEL_PATH, and the calls to
    site.load_model as (args, kwargs)."""
    monkeypatch.setattr(site, "MODEL_PATH", toy)
    asked, load = [], site.load_model

    def counted(*args, **kwargs):
        asked.append((args, kwargs))
        return load(*args, **kwargs)

    monkeypatch.setattr(site, "load_model", counted)
    with TestClient(site_app.app) as client:
        yield client, asked


# The page

_VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}


class _Element:
    def __init__(self, tag: str, attrs: dict):
        self.tag, self.attrs, self.chunks = tag, attrs, []

    @property
    def text(self) -> str:
        """The text inside the element, entities read, script and style left out, each run of blank space one
        space."""
        return " ".join(" ".join(self.chunks).split())


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.elements, self.open, self.words = [], [], []

    def handle_starttag(self, tag, attrs):
        element = _Element(tag, dict(attrs))
        self.elements.append(element)
        if tag not in _VOID:
            self.open.append(element)

    def handle_endtag(self, tag):
        if tag in _VOID or all(element.tag != tag for element in self.open):
            return
        while self.open.pop().tag != tag:
            pass

    def handle_data(self, data):
        if not any(element.tag in ("script", "style") for element in self.open):
            for element in self.open:
                element.chunks.append(data)
            if any(element.tag == "body" for element in self.open) and data.split():
                self.words.append(" ".join(data.split()))


def parse(page: str) -> list[_Element]:
    """Every element of the page, in page order, with the text inside it."""
    parser = _Page()
    parser.feed(page)
    parser.close()
    return parser.elements


def words(page: str) -> list[str]:
    """Each run of text in the page's body, in page order, script and style left out, each run of blank space one
    space."""
    parser = _Page()
    parser.feed(page)
    parser.close()
    return parser.words


def one(elements):
    (element,) = list(elements)
    return element


def design_labels():
    """The v3 design's labels section: its five rules as (number, definition, name, examples), the Commercial flag's
    (yes, its examples, no, its examples), and its sentence on which rule labels a message. Examples are as the design
    lists them, each in its quotes."""
    text = DESIGN.read_text(encoding="utf-8")
    section = text.split("\n## The labels\n", 1)[1].split("\n## ", 1)[0]
    rules = re.findall(r"^([0-9])\. (.+): \*\*(.+?)\*\* \((.+)\)\.$", section, re.M)
    (commercial,) = re.findall(r"^\*\*Commercial:\*\* (yes when .+?) \((.+?)\); (no otherwise) \((.+?)\)\.$", section,
                               re.M)
    (first_rule,) = re.findall("A message is labelled by the first rule that matches", section)
    return rules, commercial, first_rule


def test_the_page_is_the_text_box_the_button_and_the_labels(served):
    client, _ = served
    page = client.get("/")
    assert page.status_code == 200
    assert page.headers["content-type"] == "text/html; charset=utf-8"
    elements = parse(page.text)
    assert [element.text for element in elements if element.tag in ("title", "h1")] == [TITLE, TITLE]
    # Kept out of search engines, by header and by meta tag: the page is public, and its only use is typing text in.
    assert page.headers["x-robots-tag"] == "noindex"
    robots = [element.attrs for element in elements if element.tag == "meta" and element.attrs.get("name") == "robots"]
    assert robots == [{"name": "robots", "content": "noindex"}]
    # One text box, whose placeholder is the only guidance, and one button.
    assert [element.tag for element in elements if element.tag in ("input", "select", "textarea", "button", "a")] == [
        "textarea", "button"]
    box = one(element for element in elements if element.tag == "textarea")
    assert (box.attrs["id"], box.attrs["placeholder"]) == ("chat", PLACEHOLDER)
    button = one(element for element in elements if element.tag == "button")
    assert (button.attrs["id"], button.attrs["type"], button.text) == ("classify", "submit", "Classify Thinking…")
    # A row per main label in decision order, each named as the v3 design's labels section names it, then the flag's.
    rules, _, _ = design_labels()
    names = [name for _, _, name, _ in rules] + ["Commercial"]
    rows = [(element.attrs["data-code"], element.text) for element in elements if "data-code" in element.attrs]
    assert rows == list(zip([*MAIN_LABELS, "commercial"], names, strict=True))
    # And no other words.
    assert words(page.text) == WORDS


def test_the_page_has_no_emoji(served):
    # The user, 2026-12-03: "by fun i did not mean emojis. pls no emojis." Checked over the whole page, script and
    # style included, so that no error line or comment brings one back: the emoji blocks from U+1F000 up, the
    # pictographs and dingbats (U+2600 to U+27BF), the stars and arrows (U+2B00 to U+2BFF), and the selector that turns
    # a character into an emoji (U+FE0F).
    client, _ = served
    page = client.get("/").text
    found = sorted({f"U+{ord(c):04X}" for c in page if ord(c) >= 0x1F000 or 0x2600 <= ord(c) <= 0x27BF
                    or 0x2B00 <= ord(c) <= 0x2BFF or ord(c) == 0xFE0F})
    assert found == []


def test_the_notes_the_legend_and_the_footer_are_gone(served):
    client, _ = served
    page = client.get("/").text
    body = one(element for element in parse(page) if element.tag == "body").text
    rules, (yes, yes_examples, no, no_examples), first_rule = design_labels()
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    rule1 = record["rules"][0]
    gone = [
        # The privacy note (now the placeholder's few words) and the v3 status note, with the record's numbers.
        "Don't paste participants' chats", "is not kept", "failed its bar", f"{rule1['model_kappa']:.3f}",
        f"{rule1['needs']:.3f}", "single label is rough", "label shares", "reports/v3/report.md",
        # The lead, the chat format's hint and the busy hint.
        "how classifier v3 labels it", "start each turn on a new line", "160 tokens", "after a quiet spell",
        # The legend: its opening, each rule's definition and examples, and the Commercial flag's.
        "one main label and a yes or no Commercial flag", first_rule,
        *(part for _, definition, _, examples in rules for part in (definition, examples)),
        yes, yes_examples, no, no_examples,
        # The result card's headings, and the footer, which named the model.
        "Each label's probability", "Not labelled", "BERT-Mini", "candidate B", record["model"]["sha256"][:12]]
    assert [part for part in gone if part in page or part in body] == []


def test_the_page_loads_nothing_from_other_sites(served):
    client, _ = served
    page = client.get("/")
    # No element names a file to load or a place to go, and no style imports one.
    named = [(element.tag, name) for element in parse(page.text) for name in element.attrs
             if name in ("src", "srcset", "href", "data", "poster", "background", "action", "formaction")]
    assert named == []
    assert "@import" not in page.text and "url(" not in page.text
    # The script's one request is POST /label, on the page's own site, and the browser holds the page to that.
    assert re.findall(r"fetch\(([^,)]*)", page.text) == ['"/label"']
    policy = page.headers["content-security-policy"]
    assert "default-src 'none'" in policy and "connect-src 'self'" in policy
    # Results are built as text: what the server sends never becomes markup.
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert sink not in page.text, sink
    # The page refuses a chat over the server's limit itself instead of sending it.
    assert re.findall(r"const MAX_CHARS = ([0-9]+);", page.text) == [str(site.MAX_CHARS)]
    # FastAPI's own pages, which load their scripts from a CDN, are off.
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404, path


NODE = shutil.which("node")


@pytest.mark.skipif(NODE is None or not os.environ.get("CHATCLS_PLAYWRIGHT"),
                    reason="needs node, Chrome, and CHATCLS_PLAYWRIGHT set to the absolute path of "
                           "train/bench/package.json (npm install in train/bench first)")
def test_the_page_works_in_a_browser(served, tmp_path):
    """tests/site_browser_check.mjs, in the installed Chrome, on the page as GET / serves it, under its
    Content-Security-Policy, with each POST /label answered by the script: only the title and the button before an
    answer; Ctrl or Cmd+Enter; the answer as one row per label, highest first, the top one highlighted, the bars at
    their probabilities, then the Commercial row; only the busy state while a request waits, and the waking line after
    about 3 seconds; one short line for each error; the page's own refusals; a phone's width; no animation under
    reduced motion; and no page error."""
    client, _ = served
    page = client.get("/")
    (tmp_path / "page.html").write_bytes(page.content)
    (tmp_path / "policy.txt").write_text(page.headers["content-security-policy"], encoding="utf-8")
    (tmp_path / "answer.json").write_bytes(client.post("/label", json={"text": CHAT}).content)
    done = subprocess.run([NODE, str(REPO_ROOT / "train" / "tests" / "site_browser_check.mjs"),
                           *(str(tmp_path / name) for name in ("page.html", "policy.txt", "answer.json"))],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout + done.stderr


# POST /label

def test_label_returns_label_chats_answer(served, toy):
    client, asked = served
    # The model loaded once, at start, from site.MODEL_PATH as it was then: load_model's default was fixed at import.
    assert asked == [((toy,), {})]
    model = model_file.read_model(toy)
    for text in (MESSAGE, CHAT):
        answer = client.post("/label", json={"text": text})
        assert answer.status_code == 200
        assert answer.headers["content-type"] == "application/json"
        assert answer.json() == site.label_chat(model, text)
        # In decision order, as label_chat gives them: the page draws its bars in this order.
        assert list(answer.json()["main"]["probabilities"]) == list(MAIN_LABELS)
    assert asked == [((toy,), {})]


@pytest.mark.parametrize("text, message", [
    ("", EMPTY),
    (" \n\t ", EMPTY),
    ("a" * (20_000 + 1), "The chat is 20,001 characters; the limit is 20,000."),
    ("user: hi\nassistant: hello", LAST),
    ("hi \ud800 there", BROKEN_CHARACTER.format(4, "D800")),
], ids=["empty", "blank", "too long", "assistant last", "half a character"])
def test_a_bad_chat_is_a_400_with_the_message(served, text, message):
    client, _ = served
    # json.dumps writes the lone surrogate as the escape \ud800, as a browser's JSON.stringify does.
    answer = client.post("/label", content=json.dumps({"text": text}), headers={"content-type": "application/json"})
    assert (answer.status_code, answer.json()) == (400, {"detail": message})


@pytest.mark.parametrize("body", [b"", b"hello", b"[1, 2]", b'"hi"', b'{"text": 5}', b'{"text": null}',
                                  b'{"chat": "hi"}', b'{"text": "hi"', b"\x80 not UTF-8", b"[" * 100_000],
                         ids=["empty", "not JSON", "a list", "a string", "a number", "null", "no text",
                              "cut short", "not UTF-8", "nested too deep"])
def test_a_body_that_is_not_a_chat_is_a_400(served, body):
    client, _ = served
    answer = client.post("/label", content=body, headers={"content-type": "application/json"})
    assert (answer.status_code, answer.json()) == (400, {"detail": NOT_A_CHAT})


def post_in_chunks(chunks: list[bytes], content_length: int | None = None) -> tuple[int, str, int]:
    """POST /label straight to the app's ASGI interface, with no client between, the body in chunks: the status, the
    detail, and how many chunks the app read."""
    read, sent = [], []

    async def receive():
        if len(read) == len(chunks):
            return {"type": "http.disconnect"}
        read.append(chunks[len(read)])
        return {"type": "http.request", "body": read[-1], "more_body": len(read) < len(chunks)}

    async def send(message):
        sent.append(message)

    async def call():
        await site_app.app(scope, receive, send)

    headers = [] if content_length is None else [(b"content-length", str(content_length).encode())]
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "scheme": "http",
             "path": "/label", "raw_path": b"/label", "root_path": "", "query_string": b"", "headers": headers,
             "client": ("127.0.0.1", 50000), "server": ("testserver", 80)}
    anyio.run(call)
    start = one(message for message in sent if message["type"] == "http.response.start")
    body = b"".join(message.get("body", b"") for message in sent if message["type"] == "http.response.body")
    return start["status"], json.loads(body)["detail"], len(read)


def test_a_body_over_200000_bytes_is_a_413(served):
    client, _ = served
    # A body of exactly 200,000 bytes is read and parsed: this one holds a chat over MAX_CHARS, so it gets that 400.
    body = json.dumps({"text": "a" * (MAX_BODY - 12)}).encode()
    assert len(body) == MAX_BODY
    answer = client.post("/label", content=body)
    assert (answer.status_code, answer.json()) == (
        400, {"detail": "The chat is 199,988 characters; the limit is 20,000."})
    # One byte more is refused before any parsing: a body that is not even JSON gets the 413, not a 400.
    for over in (body + b" ", b"x" * (MAX_BODY + 1)):
        answer = client.post("/label", content=over)
        assert (answer.status_code, answer.json()) == (413, {"detail": TOO_LARGE})
    # Sent without a Content-Length (chunked), the body is counted as it is read.
    answer = client.post("/label", content=iter([b"x" * 150_000, b"x" * 50_001]))
    assert "content-length" not in answer.request.headers
    assert (answer.status_code, answer.json()) == (413, {"detail": TOO_LARGE})
    # And it is read only until it passes the limit: three of ten 100,000-byte chunks, or none when its Content-Length
    # says it is too large, so a huge body is never held whole.
    assert post_in_chunks([b"x" * 100_000] * 10) == (413, TOO_LARGE, 3)
    assert post_in_chunks([b"x" * 100_000] * 10, content_length=1_000_000) == (413, TOO_LARGE, 0)
    assert post_in_chunks([b"x" * 100_000, b"x" * 100_000]) == (400, NOT_A_CHAT, 2)


# The start

def _record_names_another(toy):
    write_record("ab" * 32)
    return toy, [str(toy), sha256_of(toy), "ab" * 32]


def _no_model_file(toy):
    missing = toy.with_name("missing.bin")
    return missing, [str(missing), "copy data/models/v3-candidate-B.bin"]


@pytest.mark.parametrize("case", [_record_names_another, _no_model_file],
                         ids=["the record names another sha256", "no model file"])
def test_a_refused_model_file_stops_the_start(toy, monkeypatch, case):
    path, named = case(toy)
    monkeypatch.setattr(site, "MODEL_PATH", path)
    with pytest.raises(ValueError) as refused:
        with TestClient(site_app.app):
            pytest.fail("the app started")
    missing = [part for part in named if part not in str(refused.value)]
    assert not missing, f"{refused.value!r} does not name {missing}"


# Packages the conda env has and Render does not install.
ENV_ONLY = ("torch", "transformers", "pandas", "pyarrow", "sklearn", "safetensors", "anthropic", "onnxscript", "httpx")


def test_the_app_imports_no_package_render_does_not_install():
    # The site's modules (store, items, taxonomy, label_batches through v3.labels, v3.inputs, v3.model_file) are the
    # labelling pipeline's too. One of the env's other packages imported at the top of any of them would pass every
    # test here and break Render's next build, so the app is imported in a fresh interpreter, which loads only what
    # the import pulls in.
    code = ("import json, sys; import chatcls.v3.site_app; "
            "print(json.dumps([m for m in sys.argv[1:] if m in sys.modules]))")
    done = subprocess.run([sys.executable, "-c", code, *ENV_ONLY], cwd=REPO_ROOT / "train", capture_output=True,
                          text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == []


# web/requirements.txt: the site's own packages, then every package they pull in on Render, as a Linux x86_64 Python
# 3.12 install resolved them on 2026-12-03 (final review).
SITE_PACKAGES = ("numpy", "tokenizers", "onnx", "onnxruntime", "protobuf", "fastapi", "starlette", "pydantic",
                 "pydantic-core", "uvicorn")
PULLED_IN = ("annotated-doc", "annotated-types", "anyio", "click", "filelock", "flatbuffers", "fsspec", "h11", "hf-xet",
             "httpcore2", "httpx2", "huggingface-hub", "idna", "ml-dtypes", "opentelemetry-api", "packaging", "pyyaml",
             "tqdm", "truststore", "typing-inspection", "typing-extensions")
# The four pins that are not the env's version, as (pinned, the env's): ml_dtypes, which onnx imports, gave the same
# answers at 0.7.0 in the fresh venv; pyyaml, httpx2 and httpcore2 are huggingface_hub's, which the site never imports.
# The env's version is here too, so that a change to the env shows.
NOT_THE_ENVS = {"ml-dtypes": ("0.7.0", "0.6.0"), "pyyaml": ("6.0.4", "6.0.3"), "httpx2": ("2.17.1", "2.16.2"),
                "httpcore2": ("2.17.1", "2.16.2")}
# Render's platform, for the markers on a package's requirements. No extras are installed.
RENDER = {"sys_platform": "linux", "platform_system": "Linux", "platform_machine": "x86_64", "os_name": "posix",
          "implementation_name": "cpython", "platform_python_implementation": "CPython", "python_version": "3.12",
          "extra": ""}


def test_render_builds_from_web_requirements_with_every_package_pinned():
    # Render installs web/requirements.txt alone, under .python-version's Python, then runs render.yaml's start
    # command. The file pins every package that install takes, so a deploy resolves no version of its own.
    lines = (REPO_ROOT / "web" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    pairs = [line.split("==") for line in lines if line and not line.startswith("#")]
    assert [name for name, _ in pairs] == [*SITE_PACKAGES, *PULLED_IN]
    pins = dict(pairs)
    # Each is the version installed where these tests run, but for the four the Linux resolution put elsewhere.
    for name, version in pins.items():
        assert (version, metadata.version(name)) == NOT_THE_ENVS.get(name, (version, version)), name
    # And nothing else gets installed: on Render's platform, every requirement of a pinned package names a pinned
    # package. (The requirements are read from the env's copies, so for the four above they are the env's version's.)
    unpinned = []
    for name in pins:
        for line in metadata.requires(name) or []:
            requirement = Requirement(line)
            if requirement.marker is None or requirement.marker.evaluate(RENDER):
                if canonicalize_name(requirement.name) not in pins:
                    unpinned.append(f"{name} requires {line}")
    assert unpinned == []
    assert (REPO_ROOT / ".python-version").read_text(encoding="utf-8") == "{}.{}\n".format(*sys.version_info[:2])
    service = (REPO_ROOT / "render.yaml").read_text(encoding="utf-8").split("\n  - ", 1)[1]
    assert [line.strip() for line in service.splitlines() if line.strip()] == [
        "type: web", "name: chat-classifier-v3", "runtime: python", "plan: free",
        "buildCommand: pip install -r web/requirements.txt",
        "startCommand: uvicorn chatcls.v3.site_app:app --app-dir train --host 0.0.0.0 --port $PORT"]


def test_a_model_that_cannot_label_stops_the_start(monkeypatch):
    # The start labels one message, so a model that loads but cannot run fails the start (on Render, the deploy)
    # instead of every request.
    class Broken:
        def predict(self, items, batch_size=64):
            raise RuntimeError("the session cannot run")

    monkeypatch.setattr(site, "load_model", lambda path: Broken())
    with pytest.raises(RuntimeError, match="^the session cannot run$"):
        with TestClient(site_app.app):
            pytest.fail("the app started")
