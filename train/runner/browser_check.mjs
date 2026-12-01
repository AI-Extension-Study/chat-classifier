// browser_check.mjs: drives a round's RUN.html in headless Chromium and prints one PASS or FAIL line per check.
// node browser_check.mjs RUN.html OUTDIR, with CHATCLS_PLAYWRIGHT naming a package.json whose node_modules hold
// playwright (this repo has no node packages; the AI-Extension testing suite has them). It uses its own
// browser profile, so it changes nothing in the user's Chrome. test_rounds.py runs it when the variable is set.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const { chromium } = createRequire(process.env.CHATCLS_PLAYWRIGHT)("playwright");
const [pagePath, outDir] = process.argv.slice(2);
const html = readFileSync(pagePath, "utf8");
const block = (id) => JSON.parse(new RegExp(`<script type="application/json" id="${id}">([\\s\\S]*?)</script>`).exec(html)[1]);
const batches = block("round-data");
const data = Object.fromEntries(batches.map((b) => [b.id, b]));
const PLATFORMS = ["chatgpt", "gemini", "claude", "ai_mode"];
const results = [];
const check = (name, ok, extra = "") => results.push(`${ok ? "PASS" : "FAIL"} ${name}${extra ? `: ${extra}` : ""}`);

function reply(b) {
  if (b.kind === "label") {
    return [`BATCH,${b.id}`, ...Array.from({ length: b.n }, (_, k) => `${k + 1},0,asking,specific_info`), `END,${b.n}`].join("\n");
  }
  const cells = [...b.text.matchAll(/^CELL (\S+)$/gm)].map((m) => m[1]);
  const lines = [`BATCH,${b.id}`];
  for (const c of cells) for (const p of PLATFORMS) lines.push(`<<<CHAT ${c} ${p}>>>`, `[user]: a question from ${c} on ${p}`, `<<<END ${c} ${p}>>>`);
  return [...lines, `END,${4 * cells.length}`].join("\n");
}

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({ acceptDownloads: true, permissions: ["clipboard-read", "clipboard-write"] });
const errors = [];
async function open() {
  const page = await context.newPage();
  page.on("pageerror", (e) => errors.push(String(e)));
  page.on("console", (m) => { if (m.type() === "error") errors.push(m.text()); });
  await page.goto(pathToFileURL(pagePath).href);
  await page.waitForFunction(() => document.getElementById("status").dataset.code);
  return page;
}
const status = (page) => page.textContent("#status");
const code = (page) => page.getAttribute("#status", "data-code");
const clip = (page) => page.evaluate(() => navigator.clipboard.readText());
async function settle(page, before) {        // the handlers are async: wait until the status changes
  await page.waitForFunction((b) => document.getElementById("status").textContent !== b, before, { timeout: 5000 }).catch(() => {});
}
async function click(page, selector) {
  const before = await status(page);
  await page.click(selector);
  await settle(page, before);
}
async function pasteInto(page, selector, text) {
  await page.evaluate((t) => navigator.clipboard.writeText(t), text);
  const before = await status(page);
  await page.click(selector);
  await page.keyboard.press("ControlOrMeta+V");
  await settle(page, before);
}

const a = await open();
check("loads READY", (await code(a)) === "READY", await status(a));
check("the batch data is gone from the page once read", await a.evaluate(() => document.getElementById("round-data") === null));
const again = await open();
check("a second open of a fresh page is READY too", (await code(again)) === "READY", await status(again));
await again.close();

await a.fill("#model", "chatgpt.com Test Instant");
await click(a, "#set-model");
check("model set", (await status(a)).startsWith("MODEL: chatgpt.com Test Instant"), await status(a));
await click(a, "#copy-probe");
check("test question copied", (await clip(a)) === "Reply with only the number you get from 4417 times 2, and nothing else.");
await pasteInto(a, "#probe-paste", "8,834");
check("test answer pasted with a real Cmd+V", (await status(a)).startsWith("OK:"), await status(a));

await click(a, "#next");
const first = (await status(a)).match(/^COPIED (\w+)/)?.[1];
const largest = batches.filter((b) => b.kind === "label").reduce((x, y) => (y.text.length > x.text.length ? y : x));
check("Copy next batch: the largest label batch, exactly", first === largest.id && (await clip(a)) === data[first].text, first);
check("one batch at a time", await a.isDisabled("#next"));

await pasteInto(a, "#reply-paste", "```\n" + reply(data[first]) + "\n```\n");
const after = await status(a);
const second = after.match(/\nNEXT: (\w+) \(try 1 of 2\) is on the clipboard/)?.[1];
check("a stored reply puts the next batch on the clipboard", after.startsWith(`STORED ${first}: `) && second && (await clip(a)) === data[second].text,
  after.split("\n").map((l) => l.slice(0, 50)).join(" / "));
check("the reply box stays empty", (await a.inputValue("#reply-paste")) === "");
check("a generator batch's row has no item box", data[second].kind !== "gen" || (await a.locator("#flight input").count()) === 0);
await pasteInto(a, "#reply-paste", data[second].text);
check("pasting the batch itself is caught", (await code(a)) === "STILL_PROMPT", (await status(a)).slice(0, 60));
const shown = await a.evaluate(() => document.body.innerText);
check("no batch text on the page", !shown.includes("<<<ITEM") && !shown.includes(data[second].text.slice(0, 200)));

// A second runner tab stores the next reply; the first tab, now behind, must not undo it.
const b = await open();
check("a second tab sees the run", (await code(b)) === "RESUMED" && (await status(b)).includes(`${second} was in flight`), await status(b));
await pasteInto(b, "#reply-paste", reply(data[second]));
check("the second tab stores a reply", (await status(b)).startsWith(`STORED ${second}: `), (await status(b)).slice(0, 60));
await click(a, "#release-all");
const c = await open();
check("the first tab took up the second tab's work instead of undoing it",
  (await c.textContent("#progress")).startsWith("stored 2 · refused 0 · in flight 1"), await c.textContent("#progress"));
await c.close();
await b.close();

await a.reload();
await a.waitForFunction(() => document.getElementById("status").dataset.code);
check("state kept across a reload", (await code(a)) === "RESUMED" && (await status(a)).includes("stored 2"), await status(a));
await click(a, "#release-all");
check("release all", (await status(a)).startsWith("RELEASED "), await status(a));

const [download] = await Promise.all([a.waitForEvent("download"), a.click("#download")]);
const saved = `${outDir}/${download.suggestedFilename()}`;
await download.saveAs(saved);
check("download", download.suggestedFilename() === `round-${block("round-meta").round}-replies-2-of-${batches.length}.md` &&
  readFileSync(saved, "utf8") === `MODEL: chatgpt.com Test Instant\n\n${reply(data[first])}\n\n${reply(data[second])}\n\n`,
  download.suggestedFilename());
check("no page errors", errors.length === 0, errors.join(" | "));
await browser.close();
console.log(results.join("\n"));
process.exitCode = results.every((r) => r.startsWith("PASS")) ? 0 : 1;
