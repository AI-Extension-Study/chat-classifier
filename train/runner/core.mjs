// core.mjs: the logic of a round's runner page (RUN.html), apart from the page so node can test it. Every
// function takes the state, a plain object the page keeps in IndexedDB, and changes it in place. The page
// holds the batch texts (data: id -> {id, kind, n, text}, n being the label batch's items or the generator
// batch's cells); the state holds only progress, and the replies file's entries. A reply is read the way
// `./bin/paste import` and its parsers read it: the BATCH line after stripping spaces and backticks, rows
// and END,<n> after stripping spaces. Each result is {code, message, ...}: code is one word in capitals.

export const TRIES = 2;            // sends of a batch; after the last, a cut-off or miscounted reply is final
export const MAX_IN_FLIGHT = 2;    // batches sent and waiting for their reply at the same time
export const PROBE = "Reply with only the number you get from 4417 times 2, and nothing else.";
export const ANSWER = "8834";
const VERSIONS_PER_CELL = 4;       // a generator cell gets one chat, or a SKIP line, per platform

const result = (code, message, extra = {}) => ({ code, message, ...extra });

export function sendOrder(batches) {
  // The largest label batch goes first, so that the run finds out at once whether ChatGPT takes a paste
  // that long. The rest keep the export's order: generator batches, then label batches.
  const labels = batches.filter((b) => b.kind === "label");
  const largest = labels.reduce((a, b) => (b.text.length > a.text.length ? b : a), labels[0]);
  return [...(largest ? [largest] : []), ...batches.filter((b) => b !== largest)].map((b) => b.id);
}

export function newState(meta, batches) {
  const state = { round: meta.round, createdAt: meta.created_at, model: null, order: sendOrder(batches), batches: {},
    entries: [], log: [], lastCopied: null };
  for (const b of batches) state.batches[b.id] = { status: "todo", tries: 0, copies: 0, parts: [], lastPart: null };
  return state;
}

function log(state, id, event, detail = "") {
  state.log.push({ t: Date.now(), id, event, detail });
}

export function counts(state) {
  const c = { total: state.order.length, stored: 0, refused: 0, inflight: [], left: 0, twice: 0 };
  for (const id of state.order) {
    const b = state.batches[id];
    if (b.status === "stored") c.stored += 1;
    else if (b.status === "refused") c.refused += 1;
    else if (b.status === "inflight") c.inflight.push(id);
    else c.left += 1;
    if (b.tries >= 2) c.twice += 1;
  }
  return c;
}

export function fileName(state) {
  const c = counts(state);
  return `round-${state.round}-replies-${c.stored + c.refused}-of-${c.total}.md`;
}

export function setModel(state, name) {
  const clean = String(name ?? "").trim();
  if (!clean) return result("USAGE", "Type the model's name in the Model box: chatgpt.com, then the name ChatGPT's model menu shows.");
  if (state.model && state.model !== clean) {
    return result("MODEL_CHANGED", `MODEL_CHANGED: this run started with ${state.model}, not ${clean}. One run keeps one model: stop and tell the user.`);
  }
  if (!state.model) log(state, "-", "model", clean);
  state.model = clean;
  return result("MODEL", `Model: ${clean}.`);
}

function copied(state, data, id) {
  const text = data[id].text;
  const lines = text.split("\n").filter((line) => line.trim());
  const chars = text.replace(/[\r\n]/g, "").length;
  return result("COPIED", `COPIED ${id} (try ${state.batches[id].tries} of ${TRIES}): ${chars.toLocaleString("en-US")} ` +
    `characters with newlines left out; the message box should end with: ${lines[lines.length - 1].trim()}`, { id });
}

export function next(state, data) {
  if (!state.model) return result("NO_MODEL", "NO_MODEL: set the model first.");
  const c = counts(state);
  const id = state.order.find((i) => state.batches[i].status === "todo");
  if (!id) {
    return c.inflight.length
      ? result("WAIT", `WAIT: no batch is left to send; ${c.inflight.join(" and ")} still wait for a reply.`)
      : result("DONE", "DONE: every batch is stored or refused. Download the replies.");
  }
  if (c.inflight.length >= MAX_IN_FLIGHT) {
    return result("FULL", `FULL: ${c.inflight.join(" and ")} are in flight; paste a reply before sending another batch.`);
  }
  const b = state.batches[id];
  Object.assign(b, { status: "inflight", tries: b.tries + 1, parts: [], lastPart: null });
  state.lastCopied = id;
  log(state, id, "copy", `try ${b.tries}`);
  return copied(state, data, id);
}

function inFlight(state, id) {
  return Boolean(state.batches[id]) && state.batches[id].status === "inflight";
}

const notInFlight = (id) => result("NOT_IN_FLIGHT", `NOT_IN_FLIGHT: ${id} is not in flight.`);

export function copyAgain(state, data, id) {
  if (!inFlight(state, id)) return notInFlight(id);
  state.lastCopied = id;
  log(state, id, "recopy");
  return copied(state, data, id);
}

export function release(state, id) {
  if (!inFlight(state, id)) return notInFlight(id);
  const b = state.batches[id];
  Object.assign(b, { status: "todo", tries: b.tries - 1, parts: [], lastPart: null });
  log(state, id, "release");
  return result("RELEASED", `RELEASED ${id}: back in the queue, with no try used.`);
}

export function releaseAll(state) {
  const ids = counts(state).inflight;
  for (const id of ids) release(state, id);
  return ids;
}

export function drop(state, id) {
  if (!inFlight(state, id)) return notInFlight(id);
  const b = state.batches[id];
  Object.assign(b, { parts: [], lastPart: null });
  if (b.tries < TRIES) {
    b.status = "todo";
    log(state, id, "drop");
    return result("DROPPED", `DROPPED ${id}: it goes back in the queue for a new chat.`);
  }
  if (b.copies > 0) {
    b.status = "stored";
    log(state, id, "drop", "last try; an earlier copy stays");
    return result("DROPPED", `DROPPED ${id}: that was its last try, and the copy stored earlier stays for the import.`);
  }
  b.status = "refused";
  state.entries.push({ id, refused: null });
  log(state, id, "drop", "last try; REFUSED");
  return result("DROPPED", `DROPPED ${id}: that was its last try, so it is recorded as REFUSED,${id} and comes back in the next round.`);
}

export function refuse(state, id, number) {
  const b = state.batches[id];
  if (b && (b.status === "stored" || b.status === "refused")) return result("DONE_ALREADY", `DONE_ALREADY: ${id} is ${b.status} already.`);
  if (!inFlight(state, id)) return notInFlight(id);
  const n = String(number ?? "").trim();
  if (n && !/^[1-9][0-9]*$/.test(n)) return result("USAGE", `USAGE: the item or chat number must be a whole number from 1, not "${n}".`);
  Object.assign(b, { status: "refused", parts: [], lastPart: null });
  state.entries.push({ id, refused: n ? Number(n) : null });
  log(state, id, "refused", n);
  return result("REFUSED", `REFUSED,${id}${n ? `,${n}` : ""} recorded.`);
}

// Reading a reply

const bare = (line) => line.replace(/^[\s`]+|[\s`]+$/g, "");
const FENCE = /^\s*```[A-Za-z0-9_+.-]*\s*$/;
export function batchIdOf(line) {
  const m = /^BATCH,\s*(\S+)$/.exec(bare(line));
  return m ? m[1] : null;
}
const sameText = (a, b) => a.replace(/\s+$/, "") === b.replace(/\r\n?/g, "\n").replace(/\s+$/, "");

function scan(text, id) {
  // From the batch's BATCH line to the first END,<digits> line, as the parsers read it.
  let on = false;
  const s = { ended: false, end: null, rows: 0, chats: 0, skips: 0 };
  for (const line of text.split("\n")) {
    if (!on) { on = batchIdOf(line) === id; continue; }
    const t = line.trim();
    const end = /^END,\s*([0-9]+)$/.exec(t);
    if (end) { s.ended = true; s.end = Number(end[1]); break; }
    if (/^[0-9]+\s*,/.test(t)) s.rows += 1;
    if (/^<<<CHAT\s+\S+\s+\S+\s*>>>$/.test(t)) s.chats += 1;
    if (/^SKIP\s+\S+\s+\S+$/.test(t)) s.skips += 1;
  }
  return s;
}

function judge(batch, s) {
  if (batch.kind === "gen") {
    const want = VERSIONS_PER_CELL * batch.n;
    return { detail: `${s.chats} chats and ${s.skips} skipped of ${want} versions, END,${s.end}`,
      good: s.chats + s.skips === want && s.end === s.chats };
  }
  return { detail: `rows ${s.rows} of ${batch.n}, END,${s.end}`, good: s.rows === batch.n && s.end === batch.n };
}

function cleanPart(text, id, first) {
  // Code fences go (no reply has one inside its block). A first part starts at its BATCH line; a later
  // part loses a repeat of it.
  let lines = text.split("\n");
  if (first) lines = lines.slice(lines.findIndex((line) => batchIdOf(line) === id));
  else lines = lines.filter((line) => batchIdOf(line) !== id);
  lines = lines.filter((line) => !FENCE.test(line));
  while (lines.length && !lines[lines.length - 1].trim()) lines.pop();
  return lines.join("\n") + "\n";
}

export function paste(state, data, raw, chosen = null) {
  const text = String(raw ?? "").replace(/\r\n?/g, "\n");
  if (!/\S/.test(text)) return result("EMPTY", "EMPTY: the clipboard held no text. Click the copy button in ChatGPT again, then paste again.");
  const flying = counts(state).inflight;
  for (const id of new Set([...flying, state.lastCopied].filter(Boolean))) {
    if (sameText(text, data[id].text)) {
      return result("STILL_PROMPT", `STILL_PROMPT: the clipboard still holds batch ${id}, so the copy button in ChatGPT did nothing. Click it again, then paste again.`);
    }
  }
  if (sameText(text, PROBE)) return result("STILL_PROMPT", "STILL_PROMPT: the clipboard still holds the test question.");
  const named = [...new Set(text.split("\n").map(batchIdOf).filter((id) => id && data[id]))];
  const namedFlying = named.filter((id) => flying.includes(id));
  const noLine = () => result("NO_BATCH_LINE", "NO_BATCH_LINE: the paste has no line BATCH,<id> for a batch in flight. If ChatGPT " +
    "refused, or answered without a code block, click Refused for that batch (with the item or chat number if it names one). If " +
    "the copy missed, copy again. If the reply looks right but does not start with BATCH,<id>, click Drop.");
  let id;
  if (chosen) {
    if (!flying.includes(chosen)) return notInFlight(chosen);
    id = chosen;
  } else if (namedFlying.length > 1) {
    return result("TWO_REPLIES", `TWO_REPLIES: the paste holds replies to ${namedFlying.join(" and ")}. Paste one reply at a time.`);
  } else if (namedFlying.length === 1) {
    id = namedFlying[0];
  } else if (named.length) {
    return result("NOT_IN_FLIGHT", `NOT_IN_FLIGHT: the paste is a reply to ${named.join(" and ")}, which is not in flight, so it is an old reply or the wrong one. Nothing was stored.`);
  } else {
    const waiting = flying.filter((i) => state.batches[i].parts.length);
    if (waiting.length > 1) {
      return result("WHICH", `WHICH: this part names no batch, and ${waiting.join(" and ")} both wait for more. Click the batch it belongs to.`,
        { choices: waiting });
    }
    if (!waiting.length) return noLine();
    id = waiting[0];
  }
  const b = state.batches[id];
  const first = b.parts.length === 0;
  if (first && !named.includes(id)) return noLine();
  if (!first && b.lastPart !== null && sameText(text, b.lastPart)) {
    return result("DUPLICATE", `DUPLICATE: this is the part of ${id} pasted last, so the copy missed. Click the copy button of the newest code block, then paste.`);
  }
  b.parts.push(cleanPart(text, id, first));
  b.lastPart = text;
  const joined = b.parts.join("");
  const s = scan(joined, id);
  if (!s.ended) {
    log(state, id, "part", String(b.parts.length));
    return result("PARTIAL", `PARTIAL ${id}: part ${b.parts.length} kept, with no END line yet. If the reply has another code block, ` +
      "copy it and paste it here. If ChatGPT stopped partway or asks whether to go on, send continue in the same chat, then copy " +
      "and paste the new block. If the reply is finished and has no END line, it was cut off: click Drop.", { id });
  }
  const { detail, good } = judge(data[id], s);
  state.entries.push({ id, text: joined });
  const last = b.tries >= TRIES;
  Object.assign(b, { copies: b.copies + 1, parts: [], lastPart: null, status: good || last ? "stored" : "todo" });
  log(state, id, "stored", detail);
  const why = good ? "" : last ? " The counts do not match, and that was its last try, so the import decides."
    : " The counts do not match, so it goes back in the queue for one more try in a new chat.";
  return result("STORED", `STORED ${id}: ${detail}.${why}`, { id, good });
}

export function buildOutput(state) {
  let out = `MODEL: ${state.model}\n\n`;
  for (const e of state.entries) out += e.text !== undefined ? `${e.text}\n` : `REFUSED,${e.id}${e.refused ? `,${e.refused}` : ""}\n\n`;
  return out;
}

export function checkProbe(raw) {
  const text = String(raw ?? "").trim();
  if (!text) return result("EMPTY", "EMPTY: the clipboard held no text.");
  if (text === PROBE) return result("STILL_PROMPT", "STILL_PROMPT: the clipboard still holds the test question, so the copy button did nothing.");
  return text.includes(ANSWER) ? result("OK", "OK: copying ChatGPT's answer works.")
    : result("UNEXPECTED", `UNEXPECTED: the clipboard holds something else: ${text.slice(0, 80)}`);
}

export function timing(state, data) {
  // Seconds from a batch's last copy to its reply being stored, on average, by kind.
  const start = {};
  const sum = { gen: 0, label: 0 };
  const n = { gen: 0, label: 0 };
  for (const e of state.log) {
    if (e.event === "copy" || e.event === "recopy") start[e.id] = e.t;
    if (e.event === "stored" && start[e.id] !== undefined) {
      const kind = data[e.id].kind === "gen" ? "gen" : "label";
      sum[kind] += (e.t - start[e.id]) / 1000;
      n[kind] += 1;
    }
  }
  const part = (kind, name) => (n[kind] ? `${name} ${Math.round(sum[kind] / n[kind])} s (${n[kind]})` : null);
  const parts = [part("gen", "generator"), part("label", "label")].filter(Boolean);
  const span = state.log.length ? Math.round((state.log[state.log.length - 1].t - state.log[0].t) / 60000) : 0;
  return `${span} min since the run began${parts.length ? `; from copy to stored, on average: ${parts.join(", ")}` : ""}`;
}
