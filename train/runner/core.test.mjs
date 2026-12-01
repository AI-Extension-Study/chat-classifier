// core.test.mjs: the runner page's logic. Run with `node --test train/runner/` (no packages needed).
import test from "node:test";
import assert from "node:assert/strict";
import * as core from "./core.mjs";

const MODEL = "chatgpt.com GPT-5.2 Instant";
const LABEL_1 = "I need you to label a batch.\n\nBATCH ID: L0001\n\n<<<ITEM 1>>>\n[user]: café 😀\n<<<END 1>>>\n\n" +
  "<<<ITEM 2>>>\n[user]: hi\n<<<END 2>>>\n\nReply with a single code block.\n- the first line is: BATCH,L0001\n\n" +
  "For example:\nBATCH,example\n1,0,asking,how_to_advice\nEND,2\n";
const LABEL_2 = LABEL_1.replaceAll("L0001", "L0002").replace("<<<END 2>>>\n", "<<<END 2>>>\n\n<<<ITEM 3>>>\n[user]: " +
  "a longer question ".repeat(30) + "\n<<<END 3>>>\n");
const GEN_1 = "Write example chats.\n\nBATCH ID: G0001\n\nCELL c0001\nperson: a nurse\n\nCELL c0002\nperson: a cook\n\n" +
  "- the first line is: BATCH,G0001\n- other: If the capability requested doesn't fit.\n";
const BATCHES = [{ id: "G0001", kind: "gen", n: 2, text: GEN_1 }, { id: "L0001", kind: "label", n: 2, text: LABEL_1 },
  { id: "L0002", kind: "label", n: 3, text: LABEL_2 }];
const DATA = Object.fromEntries(BATCHES.map((b) => [b.id, b]));
const PLATFORMS = ["chatgpt", "gemini", "claude", "ai_mode"];

function fresh() {
  const state = core.newState({ round: 1, created_at: "2026-12-01T00:00:00+00:00" }, BATCHES);
  assert.equal(core.setModel(state, MODEL).code, "MODEL");
  return state;
}
function send(state, id) {     // next() until it hands out id, as a run that sent it would have
  const r = core.next(state, DATA);
  assert.equal(r.code, "COPIED", r.message);
  assert.equal(r.id, id);
  return r;
}
function sendFirst(state, id) {  // put id first in the queue, then send it
  state.order = [id, ...state.order.filter((i) => i !== id)];
  return send(state, id);
}
const labelReply = (id, rows, end = rows) =>
  [`BATCH,${id}`, ...Array.from({ length: rows }, (_, k) => `${k + 1},0,asking,specific_info`), `END,${end}`].join("\n") + "\n";
function genReply({ cells = ["c0001", "c0002"], skip = [] } = {}) {
  const lines = ["BATCH,G0001"];
  let chats = 0;
  for (const cell of cells) for (const p of PLATFORMS) {
    if (skip.includes(`${cell} ${p}`)) { lines.push(`SKIP ${cell} ${p}`); continue; }
    lines.push(`<<<CHAT ${cell} ${p}>>>`, `[user]: hello from ${cell} on ${p}`, "[assistant]: hi", `<<<END ${cell} ${p}>>>`);
    chats += 1;
  }
  return [...lines, `END,${chats}`].join("\n") + "\n";
}
const stored = (state, id) => state.batches[id].status === "stored";

test("the largest label batch goes first, then the generator batches, then the other label batches", () => {
  assert.deepEqual(fresh().order, ["L0002", "G0001", "L0001"]);
});

test("the model is set once, and a run with no model or another model is refused", () => {
  const state = core.newState({ round: 1, created_at: "t" }, BATCHES);
  assert.equal(core.next(state, DATA).code, "NO_MODEL");
  assert.equal(core.setModel(state, "  ").code, "USAGE");
  assert.equal(core.setModel(state, ` ${MODEL} `).code, "MODEL");
  assert.equal(state.model, MODEL);
  assert.equal(core.setModel(state, MODEL).code, "MODEL");
  assert.equal(core.setModel(state, "chatgpt.com GPT-5.2 Thinking").code, "MODEL_CHANGED");
  assert.equal(state.model, MODEL);
});

test("a page opened before, with no model set, is READY; one with a model is RESUMED", () => {
  const state = core.newState({ round: 1, created_at: "t" }, BATCHES);
  assert.equal(core.opening(state).code, "READY");
  core.setModel(state, MODEL);
  assert.equal(core.opening(state).message, `RESUMED: model ${MODEL}; stored 0, refused 0, left 3. Carry on with Copy next batch.`);
  send(state, "L0002");
  assert.ok(core.opening(state).message.endsWith("L0002 was in flight: if its chat is gone, click Release all in flight, then Copy next batch."));
});

test("next hands out one batch at a time, in order, and says what the message box should hold", () => {
  const state = fresh();
  const r = send(state, "L0002");
  const chars = LABEL_2.replace(/\n/g, "").length;      // JavaScript's length: the emoji counts 2
  assert.ok(r.message.startsWith(`COPIED L0002 (try 1 of 2) is on the clipboard: ${chars.toLocaleString("en-US")} characters`), r.message);
  assert.ok(r.message.endsWith("end with: END,2"), r.message);
  assert.equal(core.next(state, DATA).code, "FULL");
  assert.equal(core.paste(state, DATA, labelReply("L0002", 3)).code, "STORED");
  send(state, "G0001");
  assert.equal(core.paste(state, DATA, genReply()).code, "STORED");
  send(state, "L0001");
  assert.equal(core.next(state, DATA).code, "WAIT");
  assert.equal(core.paste(state, DATA, labelReply("L0001", 2)).code, "STORED");
  assert.equal(core.next(state, DATA).code, "DONE");
  assert.deepEqual(core.counts(state), { total: 3, stored: 3, refused: 0, inflight: [], left: 0, twice: 0 });
});

test("a reply copied with prose, fences and CRLF is stored as the import reads it", () => {
  const state = fresh();
  sendFirst(state, "L0001");
  const r = core.paste(state, DATA,
    "Here you go.\r\n```text\r\nBATCH,L0001\r\n1,0,asking,how_to_advice\r\n2,1,doing,edit_or_critique_provided_text\r\nEND,2\r\n```\r\n");
  assert.ok(r.message.startsWith("STORED L0001: rows 2 of 2, END,2."), r.message);
  assert.equal(core.buildOutput(state), `MODEL: ${MODEL}\n\n` +
    "BATCH,L0001\n1,0,asking,how_to_advice\n2,1,doing,edit_or_critique_provided_text\nEND,2\n\n");
});

test("BATCH and END lines with a space after the comma, and indented lines, read as the import reads them", () => {
  const state = fresh();
  send(state, "L0002");
  const r = core.paste(state, DATA, "\t`BATCH, L0002`\n1,0,asking,a\n  2,1,doing,b\n3 ,0,asking,c\nEND, 3\n");
  assert.ok(r.message.startsWith("STORED L0002: rows 3 of 3, END,3."), r.message);
  assert.ok(state.entries[0].text.startsWith("BATCH,L0002\n"), "the BATCH line is written as the import's split reads it");
});

test("a BATCH line wrapped in characters the import does not strip is still filed, and written plainly", () => {
  const state = fresh();
  send(state, "L0002");
  const r = core.paste(state, DATA, "\ufeff\u00a0BATCH,L0002\u00a0\n1,0,asking,a\n2,0,asking,b\n3,0,asking,c\nEND,3\n");
  assert.equal(r.code, "STORED", r.message);
  assert.equal(state.entries[0].text, "BATCH,L0002\n1,0,asking,a\n2,0,asking,b\n3,0,asking,c\nEND,3\n");
});

for (const [name, clipboard, code] of [
  ["an empty clipboard", " \n ", "EMPTY"],
  ["the batch itself, still on the clipboard", LABEL_2, "STILL_PROMPT"],
  ["the batch, with Windows line ends", LABEL_2.replace(/\n/g, "\r\n"), "STILL_PROMPT"],
  ["the test question", core.PROBE, "STILL_PROMPT"],
  ["a reply to another batch", labelReply("L0001", 2), "NOT_IN_FLIGHT"],
  ["replies to two batches in one paste", labelReply("L0002", 3) + genReply(), "TWO_REPLIES"],
  ["a refusal", "I can't help with labelling these conversations.", "NO_BATCH_LINE"],
  ["only the prompt's example", "BATCH,example\n1,0,asking,how_to_advice\nEND,2\n", "NO_BATCH_LINE"],
]) {
  test(`a paste of ${name} stores nothing`, () => {
    const state = fresh();
    send(state, "L0002");
    const r = core.paste(state, DATA, clipboard);
    assert.equal(r.code, code, r.message);
    assert.deepEqual(state.entries, []);
    assert.equal(state.batches.L0002.status, "inflight");
    assert.deepEqual(state.batches.L0002.parts, []);
  });
}

test("a paste with no batch in flight stores nothing", () => {
  const state = fresh();
  assert.equal(core.paste(state, DATA, labelReply("L0002", 3)).code, "NOT_SENT");
  assert.deepEqual(state.entries, []);
});

test("a batch released after its copy is still recognised on the clipboard", () => {
  const state = fresh();
  send(state, "L0002");
  core.release(state, "L0002");
  assert.equal(core.paste(state, DATA, LABEL_2).code, "STILL_PROMPT");
});

test("a reply in parts is joined, without its repeated BATCH line or its fences", () => {
  const state = fresh();
  send(state, "L0002");
  const part1 = "BATCH,L0002\n1,0,asking,specific_info\n2,0,asking,specific_info\n";
  let r = core.paste(state, DATA, part1);
  assert.equal(r.code, "PARTIAL");
  assert.ok(r.message.startsWith("PARTIAL L0002: part 1 kept"), r.message);
  assert.equal(core.paste(state, DATA, part1).code, "DUPLICATE");
  r = core.paste(state, DATA, "```\nBATCH,L0002\n3,1,doing,specific_info\nEND,3\n```\n");
  assert.ok(r.message.startsWith("STORED L0002: rows 3 of 3, END,3."), r.message);
  assert.equal(core.buildOutput(state), `MODEL: ${MODEL}\n\nBATCH,L0002\n1,0,asking,specific_info\n2,0,asking,specific_info\n` +
    "3,1,doing,specific_info\nEND,3\n\n");
});

test("a later part with no BATCH line goes to the batch in flight", () => {
  const state = fresh();
  send(state, "L0002");
  assert.equal(core.paste(state, DATA, "BATCH,L0002\n1,0,asking,a\n").code, "PARTIAL");
  assert.equal(core.paste(state, DATA, "2,0,asking,b\n3,0,asking,c\nEND,3\n").code, "STORED");
  assert.equal(state.entries[0].text, "BATCH,L0002\n1,0,asking,a\n2,0,asking,b\n3,0,asking,c\nEND,3\n");
});

test("label rows must be numbered 1 to n once each, as the import requires", () => {
  for (const rows of [["0", "1", "2"], ["1", "1", "2"], ["1", "2", "4"]]) {
    const state = fresh();
    send(state, "L0002");
    const r = core.paste(state, DATA, ["BATCH,L0002", ...rows.map((n) => `${n},0,asking,a`), "END,3"].join("\n"));
    assert.ok(r.message.startsWith("STORED L0002: rows 3 of 3 (numbered wrong), END,3.") && r.message.includes("back in the queue"),
      r.message);
  }
});

test("a label reply ends at any END line, as the parser reads it, and an unreadable count asks for another try", () => {
  const state = fresh();
  send(state, "L0002");
  const r = core.paste(state, DATA, "BATCH,L0002\n1,0,asking,a\n2,0,asking,b\n3,0,asking,c\nEND,3 items\n");
  assert.ok(r.message.startsWith("STORED L0002: rows 3 of 3, END,?.") && r.message.includes("back in the queue"), r.message);
});

test("inside a generator chat, SKIP is chat text and only END,<digits> ends the reply", () => {
  const state = fresh();
  sendFirst(state, "G0001");
  const reply = genReply().replace("[assistant]: hi\n<<<END c0001 chatgpt>>>",
    "[assistant]: hi\nSKIP the intro please\nEND, of story\n<<<END c0001 chatgpt>>>");
  const r = core.paste(state, DATA, reply);
  assert.ok(r.message.startsWith("STORED G0001: 8 chats and 0 skipped of 8 versions, END,8."), r.message);
  assert.ok(stored(state, "G0001"));
});

test("a generator reply is counted against four versions a cell, skips included", () => {
  const state = fresh();
  sendFirst(state, "G0001");
  const r = core.paste(state, DATA, genReply({ skip: ["c0002 ai_mode"] }));
  assert.ok(r.message.startsWith("STORED G0001: 7 chats and 1 skipped of 8 versions, END,7."), r.message);
  assert.ok(stored(state, "G0001"));
});

test("a generator reply without a cell goes back in the queue, though its END line agrees", () => {
  const state = fresh();
  sendFirst(state, "G0001");
  const r = core.paste(state, DATA, genReply({ cells: ["c0001"] }));
  assert.ok(r.message.startsWith("STORED G0001: 4 chats and 0 skipped of 8 versions, END,4."), r.message);
  assert.ok(r.message.includes("back in the queue"), r.message);
  assert.equal(state.batches.G0001.status, "todo");
});

test("a miscounted reply goes back once, and both copies stay for the import to choose from", () => {
  const state = fresh();
  send(state, "L0002");
  let r = core.paste(state, DATA, labelReply("L0002", 2));
  assert.ok(r.message.startsWith("STORED L0002: rows 2 of 3, END,2.") && r.message.includes("back in the queue"), r.message);
  const again = send(state, "L0002");
  assert.ok(again.message.startsWith("COPIED L0002 (try 2 of 2)"), again.message);
  r = core.paste(state, DATA, labelReply("L0002", 3, 2));
  assert.ok(r.message.includes("last try"), r.message);
  assert.ok(stored(state, "L0002"));
  assert.equal(core.buildOutput(state).split("BATCH,L0002\n").length, 3);
  assert.equal(core.counts(state).twice, 1);
});

test("refused records the line, with a label batch's item number", () => {
  const state = fresh();
  send(state, "L0002");
  for (const bad of ["two", "0", "4"]) assert.equal(core.refuse(state, DATA, "L0002", bad).code, "USAGE", bad);
  assert.equal(core.refuse(state, DATA, "L0002", "2").code, "REFUSED");
  assert.equal(core.refuse(state, DATA, "L0002", "").code, "DONE_ALREADY");
  send(state, "G0001");
  assert.equal(core.refuse(state, DATA, "G0001", "1").code, "USAGE", "a generator batch takes no number");
  assert.equal(core.refuse(state, DATA, "G0001", "").code, "REFUSED");
  assert.equal(core.refuse(state, DATA, "L0001", "").code, "NOT_IN_FLIGHT");
  assert.equal(core.buildOutput(state), `MODEL: ${MODEL}\n\nREFUSED,L0002,2\n\nREFUSED,G0001\n\n`);
});

test("drop sends a batch back once, then records it refused", () => {
  const state = fresh();
  send(state, "L0002");
  let r = core.drop(state, "L0002");
  assert.ok(r.message.includes("back in the queue"), r.message);
  assert.equal(core.buildOutput(state), `MODEL: ${MODEL}\n\n`);
  send(state, "L0002");
  assert.equal(core.paste(state, DATA, "BATCH,L0002\n1,0,asking,a\n").code, "PARTIAL");   // cut off
  r = core.drop(state, "L0002");
  assert.equal(r.code, "DROPPED");
  assert.equal(core.buildOutput(state), `MODEL: ${MODEL}\n\nREFUSED,L0002\n\n`);
  assert.equal(state.batches.L0002.status, "refused");
  assert.equal(core.drop(state, "G0001").code, "NOT_IN_FLIGHT");
});

test("a drop at the last try keeps an earlier copy instead of refusing", () => {
  const state = fresh();
  send(state, "L0002");
  core.paste(state, DATA, labelReply("L0002", 2));           // miscounted: one more try
  send(state, "L0002");
  core.drop(state, "L0002");
  assert.ok(stored(state, "L0002"));
  assert.ok(!core.buildOutput(state).includes("REFUSED"));
});

test("release frees a batch without using up a try, and release-all frees the batch in flight", () => {
  const state = fresh();
  send(state, "L0002");
  for (let k = 0; k < 2; k += 1) {
    assert.equal(core.release(state, "L0002").code, "RELEASED");
    const r = send(state, "L0002");
    assert.ok(r.message.startsWith("COPIED L0002 (try 1 of 2)"), r.message);
  }
  assert.deepEqual(core.releaseAll(state), ["L0002"]);
  assert.deepEqual(core.counts(state).inflight, []);
  assert.equal(core.release(state, "L0002").code, "NOT_IN_FLIGHT");
});

test("copy-again puts the batch in flight back on the clipboard without using a try", () => {
  const state = fresh();
  send(state, "L0002");
  const r = core.copyAgain(state, DATA, "L0002");
  assert.ok(r.message.startsWith("COPIED L0002 (try 1 of 2)"), r.message);
  assert.equal(state.lastCopied, "L0002");
  assert.equal(core.copyAgain(state, DATA, "G0001").code, "NOT_IN_FLIGHT");
});

test("the test question's answer is recognised, and no other text is shown", () => {
  assert.equal(core.checkProbe(core.PROBE).code, "STILL_PROMPT");
  for (const answer of ["8834", "**8834**\n", "8,834", "4417 times 2 is 8834."]) assert.equal(core.checkProbe(answer).code, "OK", answer);
  const r = core.checkProbe("BATCH,L0001\n1,0,asking,private words");
  assert.equal(r.code, "UNEXPECTED");
  assert.ok(!r.message.includes("private words"), r.message);
  assert.equal(core.checkProbe("").code, "EMPTY");
});

test("the file is named for how far the run got", () => {
  const state = fresh();
  assert.equal(core.fileName(state), "round-1-replies-0-of-3.md");
  send(state, "L0002");
  core.refuse(state, DATA, "L0002", "");
  assert.equal(core.fileName(state), "round-1-replies-1-of-3.md");
});
