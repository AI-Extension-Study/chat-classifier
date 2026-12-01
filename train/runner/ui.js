// ui.js: the runner page's buttons and paste boxes, around `core` (core.mjs, which export inlines before
// this file). The state lives in IndexedDB, so a reload or a closed tab loses nothing. Batches and replies
// move only through the clipboard and paste events; the page never shows their text.
(async () => {
  const $ = (id) => document.getElementById(id);
  const meta = JSON.parse($("round-meta").textContent);
  const batches = JSON.parse($("round-data").textContent);
  const data = Object.fromEntries(batches.map((b) => [b.id, b]));
  const KEY = `round-${meta.round}-${meta.created_at}`;
  let state = null;
  let storage = true;
  let waitingPart = null;            // a pasted part that names no batch, until a WHICH choice says whose it is

  function db(mode, act) {
    return new Promise((resolve, reject) => {
      const open = indexedDB.open("chatcls-runner", 1);
      open.onupgradeneeded = () => open.result.createObjectStore("rounds");
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const conn = open.result;
        const tx = conn.transaction("rounds", mode);
        const request = act(tx.objectStore("rounds"));
        tx.oncomplete = () => { conn.close(); resolve(request.result); };
        tx.onerror = tx.onabort = () => { conn.close(); reject(tx.error); };
      };
    });
  }

  async function save() {
    try {
      await db("readwrite", (store) => store.put(state, KEY));
      storage = true;
    } catch (error) {
      storage = false;
    }
    render();
  }

  // Called straight from a click or paste handler, so the browser counts it as the user's own copy.
  async function toClipboard(text) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch (error) { /* try the older way */ }
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.style.cssText = "position:fixed;top:0;left:0;width:1px;height:1px;opacity:0";
    document.body.append(area);
    area.select();
    let done = false;
    try { done = document.execCommand("copy"); } catch (error) { done = false; }
    area.remove();
    return done;
  }

  function show(r) {
    $("status").textContent = r.message;
    $("status").dataset.code = r.code;
    render();
  }

  function button(text, label, onClick) {
    const b = document.createElement("button");
    b.textContent = text;
    b.setAttribute("aria-label", label);
    b.addEventListener("click", onClick);
    return b;
  }

  function render() {
    const c = core.counts(state);
    $("progress").textContent = `stored ${c.stored} · refused ${c.refused} · in flight ${c.inflight.length} · left ${c.left} · ` +
      `sent twice ${c.twice} · ${core.timing(state, data)}` + (storage ? "" : " · THIS PAGE CANNOT SAVE: download the replies often");
    if (state.model) $("model").value = state.model;
    $("model").disabled = $("set-model").disabled = Boolean(state.model);
    $("next").disabled = !state.model || c.left === 0 || c.inflight.length >= core.MAX_IN_FLIGHT;
    const rows = c.inflight.map((id) => {
      const b = state.batches[id];
      const tr = document.createElement("tr");
      const name = document.createElement("td");
      name.textContent = `${id} (${data[id].kind === "gen" ? "writes chats" : "labels"}), try ${b.tries} of ${core.TRIES}` +
        (b.parts.length ? `, ${b.parts.length} part${b.parts.length > 1 ? "s" : ""} kept` : "");
      const actions = document.createElement("td");
      const item = document.createElement("input");
      item.size = 4;
      item.setAttribute("aria-label", `Item or chat number ChatGPT named for ${id}`);
      item.placeholder = "item #";
      actions.append(
        button("Copy again", `Copy ${id} again`, async () => {
          const r = core.copyAgain(state, data, id);
          if (r.code === "COPIED" && !(await toClipboard(data[id].text))) {
            show({ code: "COPY_FAILED", message: `COPY_FAILED: ${id} could not be put on the clipboard. Click Copy again.` });
          } else {
            show(r);
          }
          await save();
        }),
        button("Drop", `Drop ${id}`, () => act(core.drop(state, id))),
        item,
        button("Refused", `Refused ${id}`, () => act(core.refuse(state, id, item.value))),
        button("Release", `Release ${id}`, async () => { show(core.release(state, id)); await save(); }),
      );
      tr.append(name, actions);
      return tr;
    });
    $("flight").replaceChildren(...rows);
    $("saved").textContent = state.saved ? `Last downloaded: ${state.saved}` : "";
    $("log-list").replaceChildren(...state.log.slice(-25).reverse().map((e) => {
      const li = document.createElement("li");
      li.textContent = `${new Date(e.t).toLocaleTimeString()} ${e.id} ${e.event} ${e.detail}`;
      return li;
    }));
  }

  // After a reply is stored, or a batch dropped or refused, the next batch goes on the clipboard at once.
  async function thenNext(r) {
    if (!["STORED", "DROPPED", "REFUSED"].includes(r.code)) return r;
    const n = core.next(state, data);
    if (n.code === "COPIED") {
      if (await toClipboard(data[n.id].text)) return { ...r, message: `${r.message}\nNext on the clipboard: ${n.message}` };
      core.release(state, n.id);
      return { ...r, message: `${r.message}\nThe next batch could not be put on the clipboard: click Copy next batch.` };
    }
    return n.code === "DONE" || n.code === "WAIT" ? { ...r, message: `${r.message}\n${n.message}` } : r;
  }

  async function act(r) {
    show(await thenNext(r));
    await save();
  }

  async function reply(text, chosen) {
    const r = core.paste(state, data, text, chosen);
    if (r.code === "WHICH") {
      waitingPart = text;
      $("choices").replaceChildren(...r.choices.map((id) => button(id, `The part belongs to ${id}`, () => reply(waitingPart, id))));
      show(r);
      return;
    }
    waitingPart = null;
    $("choices").replaceChildren();
    await act(r);
  }

  function pasteBox(box, onText) {
    box.addEventListener("paste", (event) => {
      event.preventDefault();
      onText(event.clipboardData ? event.clipboardData.getData("text/plain") : "");
    });
    box.addEventListener("input", () => {
      box.value = "";
      show({ code: "PASTE_ONLY", message: "PASTE_ONLY: nothing is typed here. Click the box and press Cmd+V." });
    });
  }

  try {
    state = await db("readonly", (store) => store.get(KEY));
  } catch (error) {
    storage = false;
    state = null;
  }
  let opening;
  if (state) {
    const flying = core.counts(state).inflight;
    opening = { code: "RESUMED", message: flying.length
      ? `RESUMED: ${flying.join(" and ")} ${flying.length > 1 ? "were in flight. If their chats are" : "was in flight. If its chat is"} gone, click Release all in flight, then Copy next batch.`
      : "RESUMED: carry on with Copy next batch." };
  } else {
    state = core.newState(meta, batches);
    opening = { code: "READY", message: "READY: set the model, run the clipboard test, then click Copy next batch." };
  }

  $("set-model").addEventListener("click", async () => { show(core.setModel(state, $("model").value)); await save(); });
  $("copy-probe").addEventListener("click", async () => {
    const copied = await toClipboard(core.PROBE);
    show(copied ? { code: "COPIED", message: `COPIED the test question. Paste it in a new temporary chat and send it; the answer should be ${core.ANSWER}.` }
      : { code: "COPY_FAILED", message: "COPY_FAILED: the test question could not be put on the clipboard." });
  });
  pasteBox($("probe-paste"), (text) => {
    const r = core.checkProbe(text);
    $("probe-result").textContent = r.code;
    show(r);
  });
  $("next").addEventListener("click", async () => {
    const r = core.next(state, data);
    if (r.code === "COPIED" && !(await toClipboard(data[r.id].text))) {
      core.release(state, r.id);
      show({ code: "COPY_FAILED", message: `COPY_FAILED: ${r.id} could not be put on the clipboard. Click Copy next batch again.` });
    } else {
      show(r);
    }
    await save();
  });
  pasteBox($("reply-paste"), (text) => reply(text, null));
  $("release-all").addEventListener("click", async () => {
    const freed = core.releaseAll(state);
    show({ code: "RELEASED", message: freed.length ? `RELEASED ${freed.join(" and ")}: back in the queue, with no try used.` : "RELEASED: nothing was in flight." });
    await save();
  });
  $("download").addEventListener("click", async () => {
    if (!state.model) { show({ code: "NO_MODEL", message: "NO_MODEL: set the model first." }); return; }
    const name = core.fileName(state);
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([core.buildOutput(state)], { type: "text/markdown" }));
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    state.saved = name;
    state.log.push({ t: Date.now(), id: "-", event: "download", detail: name });
    show({ code: "SAVED", message: `SAVED ${name} to the Downloads folder.` });
    await save();
  });

  show(opening);
  await save();
})();
