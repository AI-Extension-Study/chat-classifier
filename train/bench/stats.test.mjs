// stats.test.mjs: the numbers bench.mjs reports, the shape of its results, and the softmax the page applies. Run with
// `node --test train/bench/` (no browser needed).
import test from "node:test";
import assert from "node:assert/strict";
import * as stats from "./stats.mjs";

const close = (actual, expected, tolerance = 1e-12) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, `${actual} is not ${expected}`);

function result() {
  return {
    model_sha256: "ab".repeat(32), ort_version: "1.31.1", chrome_version: "158.0.8127.91", throttle: 4, threads: 1,
    tokens: 160, runs: 200, load_ms: 512.5, per_message_ms: { median: 2.1, mean: 2.2, p95: 3.1 },
    memory_bytes: 18879591,
  };
}

function selfCheck() {
  return {
    model_sha256: "ab".repeat(32), ort_version: "1.31.1", chrome_version: "158.0.8127.91", throttle: 4,
    memory_bytes: 33562402, self_check: { allocated_bytes: 33554432, required_bytes: 30000000, passed: true },
  };
}

test("the median of an odd and an even count, and of one value", () => {
  assert.equal(stats.median([3, 1, 2]), 2);
  assert.equal(stats.median([4, 1, 3, 2]), 2.5);
  assert.equal(stats.median([7.25]), 7.25);
});

test("the mean", () => {
  assert.equal(stats.mean([1, 2, 3, 4]), 2.5);
  assert.equal(stats.mean([5]), 5);
});

test("p95 interpolates between the two nearest ranks, as numpy's percentile does", () => {
  const twenty = Array.from({ length: 20 }, (_, k) => k + 1);
  close(stats.p95(twenty), 19.05);                      // numpy.percentile(range(1, 21), 95)
  close(stats.p95(Array.from({ length: 200 }, (_, k) => 200 - k)), 190.05);    // unsorted input, 200 runs
  close(stats.p95([1, 2]), 1.95);
  assert.equal(stats.p95([9]), 9);
});

test("the stats sort a copy, so the runs keep their order", () => {
  const times = [5, 1, 4, 2, 3];
  assert.deepEqual(stats.perMessage(times), { median: 3, mean: 3, p95: 4.8 });
  assert.deepEqual(times, [5, 1, 4, 2, 3]);
});

test("no runs, or a run that is not a finite number, is refused", () => {
  for (const f of [stats.median, stats.mean, stats.p95, stats.perMessage]) {
    assert.throws(() => f([]), /no timed runs/);
    assert.throws(() => f([1, Number.NaN]), /not a finite number/);
    assert.throws(() => f([1, Infinity]), /not a finite number/);
  }
});

test("a whole result passes the check and comes back as it was", () => {
  const whole = result();
  assert.equal(stats.checkResult(whole), whole);
  assert.deepEqual(stats.RESULT_KEYS, ["model_sha256", "ort_version", "chrome_version", "throttle", "threads", "tokens",
    "runs", "load_ms", "per_message_ms", "memory_bytes"]);
});

test("a result missing a key is refused, naming the key", () => {
  for (const key of stats.RESULT_KEYS) {
    const broken = result();
    delete broken[key];
    assert.throws(() => stats.checkResult(broken), new RegExp(`missing ${key}`));
  }
  for (const key of ["median", "mean", "p95"]) {
    const broken = result();
    delete broken.per_message_ms[key];
    assert.throws(() => stats.checkResult(broken), new RegExp(`missing per_message_ms.${key}`));
  }
});

test("a result whose numbers are not finite is refused", () => {
  for (const [key, value] of [["load_ms", Number.NaN], ["memory_bytes", null], ["threads", "1"], ["runs", Infinity]]) {
    const broken = result();
    broken[key] = value;
    assert.throws(() => stats.checkResult(broken), new RegExp(`${key} is not a finite number`));
  }
  const broken = result();
  broken.per_message_ms.p95 = Number.NaN;
  assert.throws(() => stats.checkResult(broken), /per_message_ms.p95 is not a finite number/);
});

test("a self-check result has its own keys, and one missing is refused", () => {
  const whole = selfCheck();
  assert.equal(stats.checkSelfCheck(whole), whole);
  for (const key of stats.SELF_CHECK_KEYS) {
    const broken = selfCheck();
    delete broken[key];
    assert.throws(() => stats.checkSelfCheck(broken), new RegExp(`missing ${key}`));
  }
  assert.throws(() => stats.checkResult(whole), /missing threads/);
});

test("the self-check allocates 32 MB and needs a rise of 30,000,000 bytes", () => {
  assert.equal(stats.SELF_CHECK_BYTES, 32 * 1024 * 1024);
  assert.equal(stats.SELF_CHECK_RISE, 30_000_000);
});

test("softmax: known values, a tie, and large logits without overflow", () => {
  const [a, b, c] = stats.softmax([1, 2, 3]);
  const sum = Math.exp(1) + Math.exp(2) + Math.exp(3);
  close(a, Math.exp(1) / sum, 1e-15);
  close(b, Math.exp(2) / sum, 1e-15);
  close(c, Math.exp(3) / sum, 1e-15);
  assert.deepEqual(stats.softmax([0, 0]), [0.5, 0.5]);
  assert.deepEqual(stats.softmax([1000, 1000]), [0.5, 0.5]);
  assert.deepEqual(stats.softmax(new Float32Array([0, 0, 0, 0])), [0.25, 0.25, 0.25, 0.25]);
});
