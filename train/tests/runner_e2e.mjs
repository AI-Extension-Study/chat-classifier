// runner_e2e.mjs: runs the batches inside a round's RUN.html through the runner's core with a good reply
// for each, as the page would, and writes the replies file: node runner_e2e.mjs RUN.html OUT.md MODEL.
// test_rounds.py imports OUT.md, so the page's file is shown to import whole.
import { readFileSync, writeFileSync } from "node:fs";
import * as core from "../runner/core.mjs";

const [page, out, model] = process.argv.slice(2);
const html = readFileSync(page, "utf8");
const block = (id) => JSON.parse(new RegExp(`<script type="application/json" id="${id}">([\\s\\S]*?)</script>`).exec(html)[1]);
const meta = block("round-meta");
const batches = block("round-data");
const data = Object.fromEntries(batches.map((b) => [b.id, b]));
const PLATFORMS = ["chatgpt", "gemini", "claude", "ai_mode"];

function reply(b) {
  if (b.kind === "label") {
    return [`BATCH,${b.id}`, ...Array.from({ length: b.n }, (_, k) => `${k + 1},0,asking,specific_info`), `END,${b.n}`].join("\n");
  }
  const cells = [...b.text.matchAll(/^CELL (\S+)$/gm)].map((m) => m[1]);
  if (cells.length !== b.n) throw new Error(`${b.id}: ${cells.length} CELL lines, n is ${b.n}`);
  const lines = [`BATCH,${b.id}`];
  for (const c of cells) for (const p of PLATFORMS) lines.push(`<<<CHAT ${c} ${p}>>>`, `[user]: a question from ${c} on ${p}`, `<<<END ${c} ${p}>>>`);
  return [...lines, `END,${4 * cells.length}`].join("\n");
}

const state = core.newState(meta, batches);
core.setModel(state, model);
for (;;) {
  const r = core.next(state, data);
  if (r.code === "DONE") break;
  if (r.code !== "COPIED") throw new Error(r.message);
  const p = core.paste(state, data, "Here it is.\n```\n" + reply(data[r.id]) + "\n```\n");
  if (p.code !== "STORED" || !p.good) throw new Error(p.message);
}
writeFileSync(out, core.buildOutput(state));
process.stdout.write(state.order.join(" ") + "\n");
