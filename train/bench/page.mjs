// page.mjs: the bench page's code, which bench.mjs drives in headless Chrome (window.bench.run and .selfCheck).
// Everything runs on the page's main thread: onnxruntime-web's wasm build, one thread, no proxy worker, the wasm
// execution provider. The build is the one package.json's exports name for "onnxruntime-web/wasm" when the wasm files
// are served apart from it (dist/ort.wasm.min.mjs); wasmPaths points at the served dist/ folder for them.
import * as ort from "./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs";
import { SELF_CHECK_BYTES, softmax } from "./stats.mjs";

const INPUTS = ["input_ids", "attention_mask", "token_type_ids"];
const OUTPUTS = { main_logits: 5, commercial_logits: 2 };     // each output's width
const WASM_PATHS = new URL("node_modules/onnxruntime-web/dist/", import.meta.url).href;
// The wasm provider, and basic graph optimization, the level Python's model files run at (chatcls/v3/model_file.py's
// GRAPH_OPTIMIZATION; design: Basic graph optimization). onnxruntime-web's default is "all".
const SESSION_OPTIONS = { executionProviders: ["wasm"], graphOptimizationLevel: "basic" };

// What the runtime makes, seen through the constructors: its wasm heap (onnxruntime-web makes one WebAssembly.Memory)
// and any worker. The page refuses a memory rise smaller than the heap, and any worker.
const memories = [];
let workers = 0;
WebAssembly.Memory = new Proxy(WebAssembly.Memory, {
  construct(target, args, newTarget) {
    const memory = Reflect.construct(target, args, newTarget);
    memories.push(memory);
    return memory;
  },
});
globalThis.Worker = new Proxy(globalThis.Worker, {
  construct(target, args, newTarget) {
    workers += 1;
    return Reflect.construct(target, args, newTarget);
  },
});

function ready() {
  if (!self.crossOriginIsolated) {
    throw new Error("the page is not cross-origin isolated, so performance.measureUserAgentSpecificMemory cannot run");
  }
  if (typeof globalThis.gc !== "function") throw new Error("gc() is not exposed: Chrome needs --js-flags=--expose-gc");
}

/** The bytes in use, as Chrome measures them after a garbage collection, so that garbage does not count. */
async function measure() {
  globalThis.gc();
  return (await performance.measureUserAgentSpecificMemory()).bytes;
}

/** The model's bytes as served, and their sha256: the bytes InferenceSession.create gets. */
async function model() {
  const response = await fetch(new URL("model.onnx", location.href));
  if (!response.ok) throw new Error(`model.onnx: HTTP ${response.status}`);
  const bytes = new Uint8Array(await response.arrayBuffer());
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return { bytes, sha256: Array.from(digest, (byte) => byte.toString(16).padStart(2, "0")).join("") };
}

/** One message's feeds: int64 tensors [1, n] by input name. */
function feeds(row) {
  const n = row.input_ids.length;
  return Object.fromEntries(INPUTS.map((name) => {
    if (!Array.isArray(row[name]) || row[name].length !== n) throw new Error(`an input row's ${name} is not ${n} long`);
    return [name, new ort.Tensor("int64", BigInt64Array.from(row[name], BigInt), [1, n])];
  }));
}

/** The probabilities of one run's outputs, each checked to be [1, its width]. */
function probabilities(outputs) {
  const [main, commercial] = Object.entries(OUTPUTS).map(([name, width]) => {
    const tensor = outputs[name];
    if (!tensor || tensor.dims.length !== 2 || tensor.dims[0] !== 1 || tensor.dims[1] !== width) {
      throw new Error(`the output ${name} is not [1, ${width}]: ${tensor ? JSON.stringify(tensor.dims) : "missing"}`);
    }
    return softmax(tensor.data);
  });
  return { main, commercial };
}

/** Load the model, time its runs, measure its memory, then run the agreement items one message per run. */
async function run({ rows, agreement, runs, warmup }) {
  ready();
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = WASM_PATHS;
  const timed = rows.map(feeds);
  const tokens = timed[0].input_ids.dims[1];
  if (timed.some((feed) => feed.input_ids.dims[1] !== tokens)) throw new Error("the timed messages differ in length");
  const checked = agreement.map(feeds);

  const before = await measure();
  let { bytes, sha256 } = await model();
  const start = performance.now();
  const session = await ort.InferenceSession.create(bytes, SESSION_OPTIONS);
  await session.run(timed[0]);
  const loadMs = performance.now() - start;
  bytes = null;     // the runtime holds its own copy; the page's goes before the second measurement
  for (let k = 0; k < warmup; k += 1) await session.run(timed[k % timed.length]);
  const times = [];
  for (let k = 0; k < runs; k += 1) {
    const feed = timed[k % timed.length];
    const begin = performance.now();
    await session.run(feed);
    times.push(performance.now() - begin);
  }
  const after = await measure();

  const heap = memories.reduce((sum, memory) => sum + memory.buffer.byteLength, 0);
  if (memories.length === 0) throw new Error("the runtime made no WebAssembly.Memory the page could see");
  if (after - before < heap) {
    throw new Error(`the measured memory rose by ${after - before} bytes, less than the wasm heap's ${heap}: the ` +
      "measurement missed the heap");
  }
  if (workers !== 0) throw new Error(`${workers} worker(s) started; the bench runs on the page's main thread only`);
  if (JSON.stringify(session.inputNames) !== JSON.stringify(INPUTS) ||
      JSON.stringify(session.outputNames) !== JSON.stringify(Object.keys(OUTPUTS))) {
    throw new Error(`the model's inputs and outputs are ${session.inputNames} and ${session.outputNames}`);
  }
  const outputs = [];
  for (const feed of checked) outputs.push(probabilities(await session.run(feed)));
  await session.release();
  return {
    model_sha256: sha256, ort_version: ort.env.versions.web, threads: ort.env.wasm.numThreads, tokens,
    runs: times.length, warmup, graph_optimization: SESSION_OPTIONS.graphOptimizationLevel, load_ms: loadMs, times,
    memory_bytes: after - before, wasm_memory_bytes: heap, outputs,
  };
}

/** No model runs: the rise in measured memory across a filled SELF_CHECK_BYTES ArrayBuffer. */
async function selfCheck() {
  ready();
  const { sha256 } = await model();
  const before = await measure();
  const buffer = new ArrayBuffer(SELF_CHECK_BYTES);
  new Uint8Array(buffer).fill(1);
  const after = await measure();
  // Read after the measurement, so that the buffer is alive through it.
  if (new Uint8Array(buffer)[SELF_CHECK_BYTES - 1] !== 1) throw new Error("the self-check's buffer lost its bytes");
  return { model_sha256: sha256, ort_version: ort.env.versions.web, memory_bytes: after - before,
    allocated_bytes: SELF_CHECK_BYTES };
}

window.bench = { run, selfCheck };
