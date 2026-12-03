// server.test.mjs: the bench's server, on a folder of its own in the system's temporary folder. Run with
// `node --test train/bench/`. It listens on 127.0.0.1 only.
import test from "node:test";
import assert from "node:assert/strict";
import http from "node:http";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { serve } from "./server.mjs";

const MODEL = Buffer.from([0x08, 0x07, 0x00, 0xff, 0x42]);

function folders() {
  const top = mkdtempSync(path.join(tmpdir(), "chatcls-bench-server-"));
  const root = path.join(top, "bench");
  const outside = path.join(top, "outside");
  mkdirSync(path.join(root, "dist"), { recursive: true });
  mkdirSync(outside);
  writeFileSync(path.join(root, "page.html"), "<!doctype html><title>bench</title>");
  writeFileSync(path.join(root, "page.mjs"), "export const x = 1;");
  writeFileSync(path.join(root, "dist", "runtime.wasm"), Buffer.from([0, 0x61, 0x73, 0x6d]));
  writeFileSync(path.join(outside, "secret.txt"), "not served");
  writeFileSync(path.join(outside, "linked.mjs"), "export const y = 2;");
  symlinkSync(outside, path.join(root, "packages"));     // as train/bench/node_modules is in a worktree
  return { top, root };
}

// A request with its path sent as written: fetch would resolve "..", and these tests need it to reach the server.
function get(url, rawPath, method = "GET") {
  return new Promise((resolve, reject) => {
    const { hostname, port } = new URL(url);
    const request = http.request({ hostname, port, path: rawPath, method }, (response) => {
      const chunks = [];
      response.on("data", (chunk) => chunks.push(chunk));
      response.on("end", () => resolve({ status: response.statusCode, headers: response.headers,
        body: Buffer.concat(chunks) }));
    });
    request.on("error", reject);
    request.end();
  });
}

async function withServer(check) {
  const { top, root } = folders();
  const server = await serve({ root, model: MODEL });
  try {
    await check(server);
  } finally {
    await server.close();
    rmSync(top, { recursive: true, force: true });
  }
}

test("it listens on 127.0.0.1 only", () => withServer(async ({ url }) => {
  assert.match(url, /^http:\/\/127\.0\.0\.1:\d+\/$/);
}));

test("every answer carries the headers that make the page cross-origin isolated", () => withServer(async ({ url }) => {
  for (const file of ["/page.html", "/page.mjs", "/model.onnx", "/dist/runtime.wasm", "/missing.txt"]) {
    const { headers } = await get(url, file);
    assert.equal(headers["cross-origin-opener-policy"], "same-origin", file);
    assert.equal(headers["cross-origin-embedder-policy"], "require-corp", file);
    assert.equal(headers["cross-origin-resource-policy"], "same-origin", file);
  }
}));

test("files of the folder are served with their types, and the model at /model.onnx", () => withServer(async ({
  url,
}) => {
  const page = await get(url, "/page.html");
  assert.equal(page.status, 200);
  assert.equal(page.headers["content-type"], "text/html; charset=utf-8");
  assert.equal(page.body.toString(), "<!doctype html><title>bench</title>");
  assert.equal((await get(url, "/page.mjs")).headers["content-type"], "text/javascript; charset=utf-8");
  const wasm = await get(url, "/dist/runtime.wasm");
  assert.equal(wasm.headers["content-type"], "application/wasm");
  assert.deepEqual(wasm.body, Buffer.from([0, 0x61, 0x73, 0x6d]));
  const model = await get(url, "/model.onnx");
  assert.equal(model.status, 200);
  assert.equal(model.headers["content-type"], "application/octet-stream");
  assert.deepEqual(model.body, MODEL);
  const head = await get(url, "/model.onnx", "HEAD");
  assert.equal(head.status, 200);
  assert.equal(head.headers["content-length"], String(MODEL.length));
  assert.equal(head.body.length, 0);
}));

test("a path that leaves the folder, a folder and a missing file are not found", () => withServer(async ({ url }) => {
  for (const rawPath of ["/../outside/secret.txt", "/dist/../../outside/secret.txt", "/%2e%2e/outside/secret.txt",
    "/..%2foutside%2fsecret.txt", "/dist", "/dist/", "/missing.txt", "/page.html%00.txt", "/%E0%A4%A"]) {
    const { status, body } = await get(url, rawPath);
    assert.equal(status, 404, rawPath);
    assert.ok(!body.toString().includes("not served"), rawPath);
  }
}));

test("a link inside the folder is followed, as the worktree's node_modules link is", () => withServer(async ({
  url,
}) => {
  const linked = await get(url, "/packages/linked.mjs");
  assert.equal(linked.status, 200);
  assert.equal(linked.body.toString(), "export const y = 2;");
}));

test("only GET and HEAD are answered", () => withServer(async ({ url }) => {
  for (const method of ["POST", "PUT", "DELETE"]) {
    const { status, headers } = await get(url, "/page.html", method);
    assert.equal(status, 405, method);
    assert.equal(headers.allow, "GET, HEAD");
  }
}));

test("close stops the server", async () => {
  const { top, root } = folders();
  const { url, close } = await serve({ root, model: MODEL });
  await close();
  await assert.rejects(get(url, "/page.html"), /ECONNREFUSED/);
  rmSync(top, { recursive: true, force: true });
});
