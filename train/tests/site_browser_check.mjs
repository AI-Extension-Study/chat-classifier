// site_browser_check.mjs: drives v3's test page in the installed Chrome, headless, and prints one PASS or FAIL line per
// check. node site_browser_check.mjs PAGE.html POLICY.txt ANSWER.json, with CHATCLS_PLAYWRIGHT the absolute path of a
// package.json whose node_modules hold playwright: this repo's is train/bench/package.json (npm install there). It
// launches Chrome as bench.mjs does, so it needs no browser build of Playwright's own, and with a fresh profile, not
// the user's. PAGE.html and POLICY.txt are the app's GET / answer and its Content-Security-Policy, ANSWER.json one of
// its POST /label answers; test_v3_site_app.py writes them and runs this when the variable is set. Playwright's
// routing serves the page at http://site.test/ and the script answers each POST /label itself, so nothing reaches the
// network.
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";

const { chromium } = createRequire(process.env.CHATCLS_PLAYWRIGHT)("playwright");
const [pagePath, policyPath, answerPath] = process.argv.slice(2);
const html = readFileSync(pagePath);
const policy = readFileSync(policyPath, "utf8");
const answer = JSON.parse(readFileSync(answerPath, "utf8"));
const SITE = "http://site.test";
const LIMIT = "The chat is 20,001 characters; the limit is 20,000.";
// Each row's name as the page shows it.
const NAMES = { social_other: "Social / other", make_change: "Make / change", navigational: "Navigational",
  fact_lookup: "Fact lookup", explanation_advice: "Explanation / advice", commercial: "Commercial" };
const results = [];
const check = (name, ok, extra = "") => results.push(`${ok ? "PASS" : "FAIL"} ${name}${ok ? "" : `: ${extra}`}`);
const percent = (p) => Math.round(100 * p) + "%";
const json = (status, body) => ({ status, contentType: "application/json", body: JSON.stringify(body) });
// The main rows an answer should show, as [code, name, percentage, highlighted]: highest probability first, ties in
// decision order (the order the server sends them in), the server's label alone highlighted.
const expected = (reply) => Object.entries(reply.main.probabilities).sort((a, b) => b[1] - a[1])
  .map(([code, p]) => [code, NAMES[code], percent(p), code === reply.main.label]);
const flagRow = (reply) => ["commercial", NAMES.commercial, percent(reply.commercial.probability),
  reply.commercial.label === "yes"];
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const short = (line) => typeof line === "string" && line.length > 0 && line.length <= 80;

const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
  // Routes run newest first: anything the page asks for other than itself and POST /label is refused and counted.
  const others = [];
  await context.route("**/*", (route) => {
    if (!route.request().url().endsWith("/favicon.ico")) others.push(route.request().url());
    return route.abort();
  });
  await context.route(`${SITE}/`, (route) => route.fulfill({
    status: 200, headers: { "content-type": "text/html; charset=utf-8", "content-security-policy": policy }, body: html,
  }));
  let answerLabel = null;     // how the next POST /label is answered: a function of its route
  let posts = 0;
  await context.route(`${SITE}/label`, (route) => {
    posts += 1;
    return answerLabel(route);
  });

  const page = await context.newPage();
  page.setDefaultTimeout(10_000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  // A 400 or 502 answer is logged as a failed resource; anything else in red is the page's own error or a CSP refusal.
  page.on("console", (m) => {
    if (m.type() === "error" && !m.text().startsWith("Failed to load resource")) errors.push(m.text());
  });
  await page.goto(`${SITE}/`);

  // What the page shows, read as a person sees it: an element that is not rendered counts as absent. Built to read
  // any page, the earlier one included, so that each check fails on its own there.
  const shown = () => page.evaluate(() => {
    const $ = (selector) => document.querySelector(selector);
    const seen = (el) => el !== null && el.checkVisibility();
    const text = (el) => (el === null ? null : el.textContent.replace(/\s+/g, " ").trim());
    const row = (el) => [el.dataset.code, text(el.querySelector(".name")), text(el.querySelector(".pct")),
      el.classList.contains("on")];
    const result = $("#result");
    return {
      result: seen(result),
      rows: seen(result) ? [...result.querySelectorAll("#labels > .row")].map(row) : [],
      flag: seen(result) && $("#commercial") !== null ? row($("#commercial")) : null,
      oops: seen($("#oops")) ? text($("#oops")) : null,
      thinking: seen($("#classify .wait")),
      slow: seen($("#slow")) ? text($("#slow")) : null,
      disabled: $("#classify") !== null && $("#classify").disabled,
    };
  });
  // Each bar's width as a share of its track, its colour, its dot's colour and its animation; the background's and
  // the spinner's animations; and how many bars had a grow animation, read once the result's animations had ended
  // (or after 5 s): a reading taken at a set time can catch the last bar still growing.
  const motion = () => page.evaluate(async () => {
    const name = (el, pseudo) => (el === null ? "missing" : getComputedStyle(el, pseudo).animationName);
    const result = document.getElementById("result");
    const running = result === null ? [] : result.getAnimations({ subtree: true });
    const ended = await Promise.race([Promise.all(running.map((a) => a.finished)).then(() => true),
      new Promise((resolve) => setTimeout(() => resolve(false), 5000))]);
    return {
      ended,
      grew: running.filter((a) => a.animationName === "grow").length,
      bars: [...document.querySelectorAll("#result .row")].map((row) => {
        const fill = row.querySelector(".fill");
        const track = row.querySelector(".track");
        const dot = row.querySelector(".dot");
        return fill === null || track === null ? [row.dataset.code, null, null, null, "missing"] : [row.dataset.code,
          fill.getBoundingClientRect().width / track.getBoundingClientRect().width,
          getComputedStyle(fill).backgroundColor, dot === null ? null : getComputedStyle(dot).backgroundColor,
          name(fill)];
      }),
      background: name(document.body, "::before"),
      spinner: name(document.querySelector(".spinner")),
      top: name(document.querySelector("#result .row.on")),
    };
  });
  const atTheirProbabilities = (bars, reply) => {
    const p = { ...reply.main.probabilities, commercial: reply.commercial.probability };
    return bars.length === 6 && bars.every(([code, share]) => share !== null && Math.abs(share - p[code]) < 0.01);
  };
  // Types text, sends it with the button or with keys, and returns what shows once the page is no longer busy.
  async function classify(text, keys = null) {
    await page.fill("#chat", text);
    if (keys) await page.press("#chat", keys);
    else await page.click("#classify");
    await page.locator("#classify .wait").waitFor({ state: "hidden" });
    return shown();
  }

  const before = await page.evaluate(() => ({
    words: document.body.innerText.replace(/\s+/g, " ").trim(),
    placeholder: document.getElementById("chat").placeholder,
  }));
  check("before an answer the page shows its title, the text box and the Classify button, and no other words; the " +
        "placeholder names participants", before.words === "Chat classifier Classify" &&
        before.placeholder.includes("participant"), JSON.stringify(before));

  answerLabel = (route) => route.fulfill(json(200, answer));
  let s = await classify("user: a dog sat\nassistant: the cat sat on a mat\nuser: the dogs sat on the mats",
                         "Control+Enter");
  check("Ctrl+Enter sends the text, and the answer is one row per label with its name and percentage, highest first, " +
        "the top one (the server's label) alone highlighted", posts === 1 && s.result && s.oops === null &&
        expected(answer)[0][0] === answer.main.label && same(s.rows, expected(answer)), JSON.stringify(s));
  const sum = s.rows.reduce((total, [, , pct]) => total + Number.parseInt(pct, 10), 0);
  check("the five percentages sum to about 100", s.rows.length === 5 && Math.abs(sum - 100) <= 2,
        JSON.stringify({ sum, rows: s.rows }));
  check("then the Commercial row, with the probability of yes, highlighted only when the server says yes",
        same(s.flag, flagRow(answer)), JSON.stringify(s.flag));
  let m = await motion();
  check("each bar grows to its probability, in its label's own colour, which its dot shares; the top row pops, and " +
        "the background drifts", m.ended && m.grew === 6 && atTheirProbabilities(m.bars, answer) &&
        new Set(m.bars.map(([, , colour]) => colour)).size === 6 &&
        m.bars.every(([, , colour, dot, name]) => dot === colour && name !== "none" && name !== "missing") &&
        !["none", "missing"].includes(m.top) && m.background !== "none" && m.spinner !== "none" &&
        m.spinner !== "missing", JSON.stringify(m));

  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 800 });
    const fit = await page.evaluate(() => {
      const card = document.querySelector(".card");
      const box = card === null ? null : card.getBoundingClientRect();
      return { scroll: document.documentElement.scrollWidth, inner: innerWidth, left: box && box.left,
               right: box && box.right, rows: [...document.querySelectorAll("#result .row")].map((row) =>
                 Math.round(row.getBoundingClientRect().right)) };
    });
    check(`on a phone ${width} px wide the card and every row fit the screen, with no sideways scroll`,
          fit.right !== null && fit.scroll <= fit.inner && fit.left >= 0 && fit.right <= fit.inner &&
          fit.rows.length === 6 && fit.rows.every((right) => right <= fit.right), JSON.stringify(fit));
  }
  await page.setViewportSize({ width: 1280, height: 900 });

  // A request held back, as a sleeping server holds it: the last answer must not stay on screen as if it were this one.
  let held = null;
  answerLabel = (route) => { held = route; };
  await page.fill("#chat", "how do index funds work");
  await page.click("#classify");
  while (held === null) await page.waitForTimeout(20);
  s = await shown();
  check("while a request waits, the last answer is gone and the disabled button says it is thinking",
        !s.result && s.oops === null && s.thinking && s.disabled && s.slow === null, JSON.stringify(s));
  await page.waitForTimeout(1000);
  const early = await shown();
  await page.waitForTimeout(2600);
  s = await shown();
  check("after about 3 seconds of waiting (not after 1) one line says the server is waking up",
        early.slow === null && s.slow !== null && s.slow.includes("Waking up the server") && !s.result && s.thinking,
        JSON.stringify({ early: early.slow, now: s }));
  const other = { main: { label: "navigational", probabilities: { social_other: 0.05, make_change: 0.1,
    navigational: 0.45, fact_lookup: 0.3, explanation_advice: 0.1 } }, commercial: { label: "yes", probability: 0.7 } };
  await held.fulfill(json(200, other));
  await page.locator("#classify .wait").waitFor({ state: "hidden" });
  s = await shown();
  check("the answer then takes the busy state's place: Navigational first, the tie at 10% in decision order, and " +
        "Commercial highlighted at 70%", s.result && same(s.rows, expected(other)) &&
        same(s.flag, ["commercial", NAMES.commercial, "70%", true]) && s.slow === null && !s.thinking && !s.disabled,
        JSON.stringify(s));

  let sent = posts;
  answerLabel = (route) => route.abort("failed");
  s = await classify("how do index funds work", "Meta+Enter");
  check("Cmd+Enter sends too, and a network failure is one short line saying the server cannot be reached",
        posts === sent + 1 && !s.result && short(s.oops) && s.oops.includes("reach the server"), JSON.stringify(s));

  answerLabel = (route) => route.fulfill({ status: 502, contentType: "text/html", body: "<h1>Bad gateway</h1>" });
  s = await classify("how do index funds work");
  check("a server error is one short line naming its status", !s.result && short(s.oops) && s.oops.includes("502") &&
        !s.oops.includes("reach"), JSON.stringify(s));

  answerLabel = (route) => route.fulfill(json(400, { detail: "The last turn must be the user's message to label." }));
  s = await classify("user: hi\nassistant: hello");
  check("a refusal is one line with the server's message", !s.result && short(s.oops) &&
        s.oops.endsWith("The last turn must be the user's message to label."), JSON.stringify(s));

  for (const [what, reply] of [
    ["an answer without probabilities", json(200, { main: { label: "fact_lookup" }, commercial: answer.commercial })],
    ["an answer with a label the page does not know", json(200, { main: { label: "other", probabilities: { other: 1 } },
      commercial: answer.commercial })],
    ["an answer that is not JSON", { status: 200, contentType: "text/html", body: "<p>not an answer</p>" }],
  ]) {
    answerLabel = (route) => route.fulfill(reply);
    s = await classify("how do index funds work");
    check(`${what} is one short line saying the answer was odd, not that the server is out of reach`,
          !s.result && short(s.oops) && s.oops.includes("odd answer") && !s.oops.includes("reach"), JSON.stringify(s));
  }

  sent = posts;
  s = await classify("a".repeat(20_001));
  check("a chat over 20,000 characters is refused in the page, with no request",
        !s.result && s.oops !== null && s.oops.endsWith(LIMIT) && posts === sent,
        JSON.stringify({ s, posts: posts - sent }));
  s = await classify(" \n\t ");
  check("an empty box is refused in the page, with no request, in one short line",
        !s.result && short(s.oops) && posts === sent, JSON.stringify({ s, posts: posts - sent }));

  await page.emulateMedia({ reducedMotion: "reduce" });
  answerLabel = (route) => route.fulfill(json(200, answer));
  s = await classify("how do index funds work");
  m = await motion();    // with nothing animating, the reading is taken at once
  check("under reduced motion nothing animates: the bars stand at their probabilities at once, the background and " +
        "the spinner are still", s.result && m.grew === 0 && atTheirProbabilities(m.bars, answer) &&
        m.bars.every(([, , , , name]) => name === "none") && m.background === "none" && m.spinner === "none" &&
        m.top === "none", JSON.stringify(m));
  await page.emulateMedia({ reducedMotion: "no-preference" });

  check("no page error, no Content-Security-Policy refusal, and nothing asked of another site or file",
        errors.length === 0 && others.length === 0, JSON.stringify({ errors, others }));
} catch (error) {
  check("the checks ran to the end", false, String(error));
} finally {
  await browser.close();
}
process.stdout.write(results.join("\n") + "\n");
process.exit(results.some((line) => line.startsWith("FAIL")) ? 1 : 0);
