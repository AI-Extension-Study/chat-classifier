// ui.js: the runner page's buttons and paste boxes, around `core` (core.mjs, which export inlines before
// this file). The state lives in IndexedDB, so a reload or a closed tab loses nothing. Every action first
// takes up newer state another tab saved, and each save checks a revision number in the same transaction, so a
// second tab holding older state cannot overwrite newer work. Batches and replies move
// only through the clipboard and paste events; the page never shows their text, and it removes the batch
// data from the page once read, so nothing that reads the page can pick it up.
(async () => {
  const $ = (id) => document.getElementById(id);
  const meta = JSON.parse($("round-meta").textContent);
  const batches = JSON.parse($("round-data").textContent);
  $("round-data").remove();
  const data = Object.fromEntries(batches.map((b) => [b.id, b]));
  const KEY = `round-${meta.round}-${meta.created_at}`;
  let state = null;
  let storage = true;

  function openDb() {
    return new Promise((resolve, reject) => {
      const open = indexedDB.open("chatcls-runner", 1);
      open.onupgradeneeded = () => open.result.createObjectStore("rounds");
      open.onerror = () => reject(open.error);
      open.onsuccess = () => resolve(open.result);
    });
  }

  async function load() {
    const conn = await openDb();
    return new Promise((resolve, reject) => {
      const request = conn.transaction("rounds", "readonly").objectStore("rounds").get(KEY);
      request.onsuccess = () => { conn.close(); resolve(request.result); };
      request.onerror = () => { conn.close(); reject(request.error); };
    });
  }

  // Writes the state unless the stored copy has a higher revision, read in the same transaction.
  async function save() {
    try {
      const conn = await openDb();
      const outcome = await new Promise((resolve, reject) => {
        const tx = conn.transaction("rounds", "readwrite");
        const store = tx.objectStore("rounds");
        let written = "saved";
        const get = store.get(KEY);
        get.onsuccess = () => {
          if (get.result && (get.result.rev ?? 0) > (state.rev ?? 0)) { written = "stale"; return; }
          state.rev = (state.rev ?? 0) + 1;
          store.put(state, KEY);
        };
        tx.oncomplete = () => resolve(written);
        tx.onerror = tx.onabort = () => reject(tx.error);
      });
      conn.close();
      storage = true;
      if (outcome === "stale") {
        await takeNewer();
        show({ code: "OTHER_TAB", message: "OTHER_TAB: another tab had saved newer work, so this action was not saved. The page " +
          "now shows the saved work: check it, and do the action again if it is still needed. Keep one runner tab." });
        return;
      }
    } catch (error) {
      storage = false;
    }
    render();
  }

  // Takes up the stored state if another tab saved a newer one. Returns whether it did.
  async function takeNewer() {
    try {
      const stored = await load();
      if (stored && (stored.rev ?? 0) > (state.rev ?? 0)) {
        state = stored;
        return true;
      }
    } catch (error) {
      storage = false;
    }
    return false;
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
      `sent twice ${c.twice} · ${core.timing(state, data)}` + (storage ? "" : " · NO_STORAGE: this page cannot save, so click Download replies every 10 batches");
    if (state.model) $("model").value = state.model;
    $("model").disabled = $("set-model").disabled = Boolean(state.model);
    $("next").disabled = !state.model || c.left === 0 || c.inflight.length > 0;
    const rows = c.inflight.map((id) => {
      const b = state.batches[id];
      const label = data[id].kind === "label";
      const tr = document.createElement("tr");
      const name = document.createElement("td");
      name.textContent = `${id} (${label ? "labels chats" : "writes chats"}), try ${b.tries} of ${core.TRIES}` +
        (b.parts.length ? `, ${b.parts.length} part${b.parts.length > 1 ? "s" : ""} kept` : "");
      const actions = document.createElement("td");
      const item = document.createElement("input");
      item.size = 4;
      item.setAttribute("aria-label", `Item number ChatGPT named for ${id}`);
      item.placeholder = "item #";
      actions.append(
        button("Copy again", `Copy ${id} again`, async () => {
          if (await takeNewer()) return show(core.opening(state));
          const r = core.copyAgain(state, data, id);
          if (r.code === "COPIED" && !(await toClipboard(data[id].text))) {
            show({ code: "COPY_FAILED", message: `COPY_FAILED: ${id} could not be put on the clipboard. Click Copy again.` });
          } else {
            show(r);
          }
          await save();
        }),
        button("Drop", `Drop ${id}`, () => act(() => core.drop(state, id))),
        ...(label ? [item] : []),
        button("Refused", `Refused ${id}`, () => act(() => core.refuse(state, data, id, label ? item.value : ""))),
        button("Release", `Release ${id}`, async () => {
          if (await takeNewer()) return show(core.opening(state));
          show(core.release(state, id));
          await save();
        }),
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

  // After a stored reply, a Drop or a Refused, the next batch goes on the clipboard at once. The status's
  // second line starts with what happened: NEXT (on the clipboard), DONE, WAIT or COPY_FAILED.
  async function thenNext(r) {
    if (!["STORED", "DROPPED", "REFUSED"].includes(r.code)) return r;
    const n = core.next(state, data);
    if (n.code === "COPIED") {
      if (await toClipboard(data[n.id].text)) return { ...r, message: `${r.message}\nNEXT: ${n.message.replace(/^COPIED /, "")}` };
      core.release(state, n.id);
      return { ...r, message: `${r.message}\nCOPY_FAILED: the next batch could not be put on the clipboard. Click Copy next batch.` };
    }
    return { ...r, message: `${r.message}\n${n.message}` };
  }

  async function act(step) {
    if (await takeNewer()) return show(core.opening(state));
    show(await thenNext(step()));
    await save();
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
    state = await load();
  } catch (error) {
    storage = false;
  }
  if (!state) state = core.newState(meta, batches);

  $("set-model").addEventListener("click", async () => {
    if (await takeNewer()) return show(core.opening(state));
    show(core.setModel(state, $("model").value));
    await save();
  });
  $("copy-probe").addEventListener("click", async () => {
    const copied = await toClipboard(core.PROBE);
    show(copied ? { code: "COPIED", message: `COPIED the test question. Paste it in a new temporary chat and send it; the answer should be ${core.ANSWER}.` }
      : { code: "COPY_FAILED", message: "COPY_FAILED: the test question could not be put on the clipboard. Click the page once, then try again." });
  });
  pasteBox($("probe-paste"), (text) => {
    const r = core.checkProbe(text);
    $("probe-result").textContent = r.code;
    show(r);
  });
  $("next").addEventListener("click", async () => {
    if (await takeNewer()) return show(core.opening(state));
    const r = core.next(state, data);
    if (r.code === "COPIED" && !(await toClipboard(data[r.id].text))) {
      core.release(state, r.id);
      show({ code: "COPY_FAILED", message: `COPY_FAILED: ${r.id} could not be put on the clipboard. Click the page once, then Copy next batch again.` });
    } else {
      show(r);
    }
    await save();
  });
  pasteBox($("reply-paste"), (text) => act(() => core.paste(state, data, text)));
  $("release-all").addEventListener("click", async () => {
    if (await takeNewer()) return show(core.opening(state));
    const freed = core.releaseAll(state);
    show({ code: "RELEASED", message: freed.length ? `RELEASED ${freed.join(" and ")}: back in the queue, with no try used.` : "RELEASED: nothing was in flight." });
    await save();
  });
  $("download").addEventListener("click", async () => {
    await takeNewer();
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

  // A tab that comes back into view takes up what another tab saved meanwhile.
  const onReturn = async () => { if (document.visibilityState === "visible" && (await takeNewer())) show(core.opening(state)); };
  document.addEventListener("visibilitychange", onReturn);
  window.addEventListener("focus", onReturn);

  // Nothing is saved on load: a page that is only opened changes nothing, and stays READY.
  show(core.opening(state));
})();
