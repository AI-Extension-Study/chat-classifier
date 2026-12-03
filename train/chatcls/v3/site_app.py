"""v3's test site, served by FastAPI: one page and POST /label (design:
docs/superpowers/specs/2026-12-03-v3-test-site-design.md).

GET / is site_static/index.html. Its style and script are inline, and its Content-Security-Policy lets it load nothing
else and fetch only from its own site. POST /label takes {"text": "..."} and answers with site.label_chat's labels;
400 with {"detail": <message>} for a chat label_chat refuses, or for a body that is not such JSON; and 413 for a body
over MAX_BODY bytes, counted as it is read, so that a larger one is neither held whole nor parsed. No request body is
logged or stored.

The model loads once, when the app starts, from site.MODEL_PATH as it is then (load_model's default was fixed when site
was imported), and labels one message there: a model file other than the one v3's record names, or a model that cannot
run, stops the start instead of failing each request. Requests are labelled one at a time, on the event loop: enough
for a test page, and the model never runs in two threads at once.
"""

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse

from chatcls.v3 import site

# Bytes. The page's JSON for a chat of MAX_CHARS characters takes at most 6 bytes a character (an escape such as
# \u0001), so no chat within the limit comes near this.
MAX_BODY = 200_000
PAGE = (Path(__file__).parent / "site_static" / "index.html").read_text(encoding="utf-8")
POLICY = ("default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; "
          "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
TOO_LARGE = f"The request is over {MAX_BODY:,} bytes; a chat to label has at most {site.MAX_CHARS:,} characters."
NOT_A_CHAT = 'Send the chat as JSON: {"text": "..."}.'


@asynccontextmanager
async def _lifespan(app: FastAPI):
    model = site.load_model(site.MODEL_PATH)
    # The first predict builds onnxruntime's session, so a model that cannot run fails here, at start.
    site.label_chat(model, "hi")
    yield {"model": model}


app = FastAPI(lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)


@app.get("/")
async def page() -> HTMLResponse:
    # noindex: the page is public on a guessable onrender.com name, and a search listing would bring strangers to it.
    return HTMLResponse(PAGE, headers={"Content-Security-Policy": POLICY, "X-Robots-Tag": "noindex"})


@app.post("/label")
async def label(request: Request):
    declared = request.headers.get("content-length", "")
    if declared.isascii() and declared.isdigit() and int(declared) > MAX_BODY:
        return _refused(413, TOO_LARGE)
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_BODY:
            return _refused(413, TOO_LARGE)
    try:
        chat = json.loads(body)
    except (ValueError, RecursionError):    # not JSON, not UTF-8, or nested deeper than Python's recursion limit
        chat = None
    text = chat.get("text") if isinstance(chat, dict) else None
    if not isinstance(text, str):
        return _refused(400, NOT_A_CHAT)
    try:
        return site.label_chat(request.state.model, text)
    except ValueError as error:
        return _refused(400, str(error))


def _refused(status: int, message: str) -> JSONResponse:
    return JSONResponse({"detail": message}, status_code=status)
