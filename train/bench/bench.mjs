// bench.mjs: times one v3 model (an ONNX file) in the installed Chrome, under the design's conditions (design: Speed
// budgets for the extension), and writes the result as JSON. chatcls/v3/bench.py runs it for each candidate.
//
//   node train/bench/bench.mjs --model M.onnx --inputs I.json --runs 200 --warmup 20 --throttle 4 --out R.json
//                              [--self-check]
//
// I.json (bench.py's inputs_for, plus agreement): tokens; input_ids, attention_mask and token_type_ids, one row of
// exactly `tokens` ids per timed message; agreement, the messages run once each, unpadded, for their probabilities.
// It serves this folder and the model on 127.0.0.1 (server.mjs), launches Chrome headless through Playwright
// (channel "chrome", a fresh profile), throttles its CPU over a CDP session before the page loads, and runs page.mjs.
// R.json holds stats.mjs's RESULT_KEYS, warmup, graph_optimization, wasm_memory_bytes and outputs; with
// --self-check, SELF_CHECK_KEYS.
// On any failure it prints one line on stderr and exits 1, the self-check failing included.
import { createHash } from "node:crypto";
import { readFileSync, writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { chromium } from "playwright";
import { serve } from "./server.mjs";
import { SELF_CHECK_BYTES, SELF_CHECK_RISE, checkResult, checkSelfCheck, perMessage } from "./stats.mjs";

const INPUTS = ["input_ids", "attention_mask", "token_type_ids"];
const CHROME_FLAGS = [
  // Measure memory at once; otherwise each measurement waits for a garbage collection, about 15 s in Chrome 158.
  "--enable-blink-features=ForceEagerMeasureMemory",
  // gc() before each measurement, so that only live memory counts.
  "--js-flags=--expose-gc",
];

function options(argv) {
  const { values } = parseArgs({
    args: argv, strict: true, allowPositionals: false,
    options: { model: { type: "string" }, inputs: { type: "string" }, runs: { type: "string" },
      warmup: { type: "string" }, throttle: { type: "string" }, out: { type: "string" },
      "self-check": { type: "boolean", default: false } },
  });
  for (const name of ["model", "inputs", "runs", "warmup", "throttle", "out"]) {
    if (values[name] === undefined) throw new Error(`--${name} is required`);
  }
  const whole = (name, least) => {
    const value = Number(values[name]);
    if (!Number.isInteger(value) || value < least) {
      throw new Error(`--${name} ${values[name]}: a whole number from ${least}`);
    }
    return value;
  };
  return { model: values.model, inputs: values.inputs, out: values.out, selfCheck: values["self-check"],
    runs: whole("runs", 1), warmup: whole("warmup", 0), throttle: whole("throttle", 1) };
}

/** The timed messages as rows of the three inputs, each exactly `tokens` long, and the agreement messages. */
function readInputs(path, selfCheck) {
  const inputs = JSON.parse(readFileSync(path, "utf8"));
  const { tokens } = inputs;
  if (!Number.isInteger(tokens) || tokens < 1) throw new Error(`the inputs' tokens is ${tokens}, not a whole number`);
  const count = Array.isArray(inputs.input_ids) ? inputs.input_ids.length : 0;
  for (const name of INPUTS) {
    if (!Array.isArray(inputs[name]) || inputs[name].length !== count || count === 0) {
      throw new Error(`the inputs' ${name} is not one row per timed message`);
    }
    if (inputs[name].some((row) => !Array.isArray(row) || row.length !== tokens)) {
      throw new Error(`a row of the inputs' ${name} is not exactly ${tokens} tokens`);
    }
  }
  const rows = inputs.input_ids.map((_, k) => Object.fromEntries(INPUTS.map((name) => [name, inputs[name][k]])));
  const agreement = inputs.agreement ?? [];
  if (!Array.isArray(agreement) || (!selfCheck && agreement.length === 0)) {
    throw new Error("the inputs hold no agreement messages to compare with Python's");
  }
  return { rows, agreement };
}

async function main() {
  const opts = options(process.argv.slice(2));
  const model = readFileSync(opts.model);
  const sha256 = createHash("sha256").update(model).digest("hex");
  const { rows, agreement } = readInputs(opts.inputs, opts.selfCheck);
  const server = await serve({ model });
  let browser;
  try {
    browser = await chromium.launch({ channel: "chrome", headless: true, args: CHROME_FLAGS });
    const context = await browser.newContext();
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (error) => errors.push(String(error)));
    page.on("console", (message) => {
      if (message.type() === "error") errors.push(message.text());
    });
    const cdp = await context.newCDPSession(page);
    await cdp.send("Emulation.setCPUThrottlingRate", { rate: opts.throttle });
    await page.goto(new URL("page.html", server.url).href);
    await page.waitForFunction(() => window.bench !== undefined, null, { timeout: 60_000 }).catch((error) => {
      throw new Error(`the page did not load: ${errors.join("; ") || error.message}`);
    });
    const raw = opts.selfCheck
      ? await page.evaluate(() => window.bench.selfCheck())
      : await page.evaluate((args) => window.bench.run(args),
        { rows, agreement, runs: opts.runs, warmup: opts.warmup });
    if (errors.length) throw new Error(`the page reported errors: ${errors.join("; ")}`);
    if (raw.model_sha256 !== sha256) {
      throw new Error(`the page ran bytes with sha256 ${raw.model_sha256}, not ${sha256}`);
    }
    const common = { model_sha256: sha256, ort_version: raw.ort_version, chrome_version: browser.version(),
      throttle: opts.throttle };
    if (opts.selfCheck) {
      const passed = raw.memory_bytes >= SELF_CHECK_RISE;
      writeFileSync(opts.out, `${JSON.stringify(checkSelfCheck({ ...common, memory_bytes: raw.memory_bytes,
        self_check: { allocated_bytes: raw.allocated_bytes, required_bytes: SELF_CHECK_RISE, passed } }), null, 2)}\n`);
      if (!passed) {
        throw new Error(`the self-check failed: a filled ${SELF_CHECK_BYTES}-byte ArrayBuffer raised the measured ` +
          `memory by ${raw.memory_bytes} bytes, under ${SELF_CHECK_RISE}`);
      }
      return;
    }
    const result = checkResult({ ...common, threads: raw.threads, tokens: raw.tokens, runs: raw.runs,
      warmup: raw.warmup, graph_optimization: raw.graph_optimization, load_ms: raw.load_ms,
      per_message_ms: perMessage(raw.times), memory_bytes: raw.memory_bytes, wasm_memory_bytes: raw.wasm_memory_bytes,
      outputs: raw.outputs });
    writeFileSync(opts.out, `${JSON.stringify(result, null, 2)}\n`);
  } finally {
    await browser?.close();
    await server.close();
  }
}

main().catch((error) => {
  console.error(`bench.mjs: ${error.message.split("\n")[0]}`);
  process.exitCode = 1;
});
