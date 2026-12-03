# v3 test site design

2026-12-03. A web page on Render where the research team types a message, or a short chat, and sees how v3 labels it: the main label, each label's probability and the Commercial flag, beside a legend of every label. It replaces the earlier test-site design for v1 and v2 (`docs/superpowers/specs/2026-12-02-test-site-design.md` on branch `test-site`), whose approach the user approved; v3 changed the labels and the model.

## What it does

- One text box. Plain text is one user message. For context, a line that starts with `user:` or `assistant:` (any case) starts a turn and the lines after it join that turn; text before the first such line is a user turn. The last turn must be the user's: it is the message labelled. The model reads it with the user's previous message and the end of the assistant's previous reply, at most 160 tokens, as in the evaluation.
- One model, v3's pick, candidate B (user, 2026-12-03): the main label, the probability of each of the five labels in decision order, and the Commercial flag with its probability.
- A legend of the five main labels in decision order and the Commercial flag, with the v3 design's definitions and examples.
- The page says plainly that v3 failed its bar on rule 1 (per-message agreement with Opus), so a single label is rough, while label shares over many messages held (rule 2); and that participants' chats must not be pasted, since the text goes to the server to be labelled and is not kept.

Changed (user, 2026-12-03, after seeing it deployed): the page shows only the text box, the Classify button and the labels with their probabilities, sorted, with the Commercial flag; the notes and the legend are gone, the privacy line lives in the text box's placeholder, and the look is lighter. No emojis anywhere on the page (user, the same day).

## Approaches

- **A Python service (approved for the earlier test site, 2026-12-02; kept).** Labels come from `chatcls.v3.model_file`, the code the evaluation ran, so the site shows what was measured.
- **The model in the tester's browser (onnxruntime-web).** Nothing typed would leave the browser, but it needs the TypeScript tokenizer and input rule, which are the later TypeScript plan's work.
- **B and C side by side.** The user chose B alone (2026-12-03).

## How

- FastAPI and uvicorn. `GET /` serves one static HTML page with plain JavaScript and CSS, and nothing loaded from other sites (my call). `POST /label` takes `{"text": ...}` and returns the labels; it answers 400 with a message a tester can act on for an empty text, a text over 20,000 characters, or a last turn that is not the user's, and 413 for a body over 200,000 bytes, before parsing. No request body is logged or stored.
- The model file is committed at `model/v3-candidate-B.bin` (11,734,125 bytes, sha256 `d0eaa49c521a9d5ca8e93a2a918ac3f65c99cf9c28511161a951bc5e860aa3c9`), the folder the main design reserves for released weights; only labels leave the server. At start the server reads it with `read_model`, which checks its SHA-256 trailer, and refuses to start unless its sha256 equals v3's record in `reports/v3/metrics.json`.
- Render: a `render.yaml` blueprint for one free web service. Build `pip install -r web/requirements.txt`; start `uvicorn chatcls.v3.site_app:app --app-dir train --host 0.0.0.0 --port $PORT`; Python 3.12 from `.python-version`. `web/requirements.txt` pins the env's versions, each on PyPI with a Linux wheel for Python 3.12 (checked 2026-12-03): numpy 2.5.5, tokenizers 0.23.3, onnx 1.23.2, onnxruntime 1.32.0, protobuf 7.35.1, fastapi 0.165.0, uvicorn 0.55.0; and, after the task review, starlette 1.10.0, pydantic 2.14.4 and pydantic-core 2.50.5, since FastAPI sets no upper bound on starlette (2026-12-03). After the final review, every package the build installs is pinned (2026-12-03): the 21 these pull in too, at the versions a Linux x86_64 Python 3.12 install resolved that day, so a deploy resolves no version of its own; four are not the env's versions (ml-dtypes 0.7.0, and pyyaml, httpx2 and httpcore2, which the site never imports). The free tier sleeps after 15 minutes without traffic, and the first request after that takes about a minute. Anyone with the link can use it.
- Deploy: the code goes to GitHub's `main` (user, 2026-12-03), and the user creates the service from the blueprint in their Render account.

## Not doing

Marking labels wrong and downloading them as a CSV (the earlier design's; dropped to keep the page simple, my call), accounts or passwords, storage, a platform field (the model does not read the platform), several messages at once, the TypeScript port.

## Constraints

Nothing reads the home's `data/raw/`, and the site never touches participant data. No Claude attribution. Docs plain, no em dashes. Tests never touch the network. The endpoint's labels equal `read_model(path).predict` on the same parsed chat; parsing keeps each turn's text; the refusals above give clear messages; a model file other than v3's recorded one stops the start; the legend's text is the v3 design's; and a fresh virtual environment built from `web/requirements.txt` alone starts the app and labels a chat as the `chat-classifier` env does, which is the check that Render's build will work.

## Left to the plan

The page's layout and styles, the file layout, and the tests' names.
