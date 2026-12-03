// stats.mjs: the numbers bench.mjs reports from the page's timed runs, the shape of its result file, and the softmax
// the page applies to the agreement items' outputs. Shared by bench.mjs (node) and page.mjs (the browser), so it
// imports nothing. Tested by stats.test.mjs.

// The result of a model run, as chatcls/v3/bench.py reads it. bench.mjs also writes warmup, wasm_memory_bytes and
// the agreement items' probabilities (outputs), which bench.py replaces with its runtime_agreement.
export const RESULT_KEYS = Object.freeze(["model_sha256", "ort_version", "chrome_version", "throttle", "threads",
  "tokens", "runs", "load_ms", "per_message_ms", "memory_bytes"]);
export const PER_MESSAGE_KEYS = Object.freeze(["median", "mean", "p95"]);
// The result of --self-check, which runs no model: the measured rise in memory across a filled buffer.
export const SELF_CHECK_KEYS = Object.freeze(["model_sha256", "ort_version", "chrome_version", "throttle",
  "memory_bytes", "self_check"]);
export const SELF_CHECK_BYTES = 32 * 1024 * 1024;
export const SELF_CHECK_RISE = 30_000_000;
const NUMBERS = ["throttle", "threads", "tokens", "runs", "load_ms", "memory_bytes"];

function sorted(values) {
  if (values.length === 0) throw new Error("no timed runs to summarize");
  for (const value of values) {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      throw new Error(`a run's time ${value} is not a finite number`);
    }
  }
  return [...values].sort((a, b) => a - b);     // a copy: the caller's runs keep their order
}

/** The middle value, or the mean of the two middle values for an even count. */
export function median(values) {
  const ordered = sorted(values);
  const half = Math.floor(ordered.length / 2);
  return ordered.length % 2 ? ordered[half] : (ordered[half - 1] + ordered[half]) / 2;
}

export function mean(values) {
  return sorted(values).reduce((sum, value) => sum + value, 0) / values.length;
}

/** The 95th percentile, interpolated between the two nearest ranks as numpy's percentile does by default. */
export function p95(values) {
  const ordered = sorted(values);
  const rank = 0.95 * (ordered.length - 1);
  const below = Math.floor(rank);
  const above = Math.min(below + 1, ordered.length - 1);
  return ordered[below] + (rank - below) * (ordered[above] - ordered[below]);
}

/** per_message_ms: the median, mean and 95th percentile of the timed runs, in milliseconds. */
export function perMessage(values) {
  return { median: median(values), mean: mean(values), p95: p95(values) };
}

function missing(result, keys, prefix = "") {
  const gone = keys.filter((key) => !(result !== null && typeof result === "object" && key in result));
  if (gone.length) throw new Error(`the bench result is missing ${gone.map((key) => prefix + key).join(", ")}`);
}

function finite(value, name) {
  if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`${name} is not a finite number: ${value}`);
}

/** result, if it holds every key of RESULT_KEYS and per_message_ms its three numbers; else throws, naming what is
 * missing or not a number. */
export function checkResult(result) {
  missing(result, RESULT_KEYS);
  missing(result.per_message_ms, PER_MESSAGE_KEYS, "per_message_ms.");
  for (const key of NUMBERS) finite(result[key], key);
  for (const key of PER_MESSAGE_KEYS) finite(result.per_message_ms[key], `per_message_ms.${key}`);
  return result;
}

/** result, if it holds every key of SELF_CHECK_KEYS; else throws. */
export function checkSelfCheck(result) {
  missing(result, SELF_CHECK_KEYS);
  finite(result.memory_bytes, "memory_bytes");
  return result;
}

/** The probabilities of logits (an array or a typed array), in float64, the largest logit taken off first so that
 * large logits do not overflow; as chatcls/v3/model_file.py's _softmax. */
export function softmax(logits) {
  const values = Array.from(logits, Number);
  const top = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - top));
  const sum = exps.reduce((total, value) => total + value, 0);
  return exps.map((value) => value / sum);
}
