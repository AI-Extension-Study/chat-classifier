// server.mjs: serves the bench folder (train/bench/: page.html, page.mjs, stats.mjs and onnxruntime-web under
// node_modules/) and one model's bytes at /model.onnx, on 127.0.0.1 only, for bench.mjs's page. Every answer carries
// Cross-Origin-Opener-Policy: same-origin and Cross-Origin-Embedder-Policy: require-corp, which make the page
// cross-origin isolated: performance.measureUserAgentSpecificMemory works only there. Tested by server.test.mjs.
import http from "node:http";
import { readFile, stat } from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

export const BENCH_DIR = path.dirname(fileURLToPath(import.meta.url));
export const MODEL_PATH = "/model.onnx";
const TYPES = {
  ".html": "text/html; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
  ".js": "text/javascript; charset=utf-8", ".json": "application/json", ".wasm": "application/wasm",
  ".onnx": "application/octet-stream",
};
const ISOLATED = {
  "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Embedder-Policy": "require-corp",
  "Cross-Origin-Resource-Policy": "same-origin", "Cache-Control": "no-store",
};

/** The file a request path names under root, or null when it names none: a path that decodes badly, holds a NUL, or
 * leaves root once its ".." are resolved. Checked on the path as written, not on where links lead, so a link inside
 * root is followed: in a worktree, train/bench/node_modules is a link to the main checkout's packages. */
function fileFor(root, requestPath) {
  let decoded;
  try {
    decoded = decodeURIComponent(requestPath);
  } catch {
    return null;
  }
  if (decoded.includes("\0")) return null;
  const file = path.resolve(root, `.${path.posix.normalize(`/${decoded}`)}`);
  return file.startsWith(root + path.sep) ? file : null;
}

async function body(root, model, requestPath) {
  if (requestPath === MODEL_PATH) return { data: model, type: TYPES[".onnx"] };
  const file = fileFor(root, requestPath);
  if (file === null) return null;
  try {
    if (!(await stat(file)).isFile()) return null;
    return { data: await readFile(file), type: TYPES[path.extname(file)] ?? "application/octet-stream" };
  } catch {
    return null;
  }
}

/** Serve root and model (the model's bytes) on 127.0.0.1, on a port the system picks. Resolves to { url, close }:
 * url ends with "/", and close() stops the server. */
export async function serve({ root = BENCH_DIR, model }) {
  const top = path.resolve(root);
  const server = http.createServer(async (request, response) => {
    if (request.method !== "GET" && request.method !== "HEAD") {
      response.writeHead(405, { ...ISOLATED, Allow: "GET, HEAD" });
      response.end();
      return;
    }
    const found = await body(top, model, new URL(request.url, "http://127.0.0.1").pathname);
    if (found === null) {
      response.writeHead(404, { ...ISOLATED, "Content-Type": "text/plain; charset=utf-8" });
      response.end(request.method === "HEAD" ? undefined : "not found");
      return;
    }
    response.writeHead(200, { ...ISOLATED, "Content-Type": found.type, "Content-Length": found.data.length });
    response.end(request.method === "HEAD" ? undefined : found.data);
  });
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  const { address, port } = server.address();      // the address bound, so that the url shows where it listens
  return {
    url: `http://${address}:${port}/`,
    close: () => new Promise((resolve) => {
      server.closeAllConnections();
      server.close(() => resolve());
    }),
  };
}
