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
const results = [];
const check = (name, ok, extra = "") => results.push(`${ok ? "PASS" : "FAIL"} ${name}${ok ? "" : `: ${extra}`}`);
const percent = (p) => (100 * p).toFixed(1) + "%";
const json = (status, body) => ({ status, contentType: "application/json", body: JSON.stringify(body) });

const browser = await chromium.launch({ channel: "chrome", headless: true });
try {
  const context = await browser.newContext();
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
  const names = await page.evaluate(() => Object.fromEntries([...document.querySelectorAll("#legend .rules > li")]
    .map((li) => [li.dataset.code, li.querySelector(".name").textContent])));

  const shown = () => page.evaluate(() => {
    const result = document.getElementById("result");
    const card = result.querySelector(".card");
    const text = (selector) => (card && card.querySelector(selector) ? card.querySelector(selector).textContent : null);
    return {
      visible: !result.hidden && card !== null,
      error: card !== null && card.classList.contains("error"),
      text: card === null ? "" : card.textContent.replace(/\s+/g, " ").trim(),
      name: text(".top-name"),
      code: text(".top-code"),
      bars: card === null ? [] : [...card.querySelectorAll(".bar")].map((bar) => [
        bar.querySelector(".bar-name").textContent, bar.querySelector(".bar-pct").textContent,
        bar.classList.contains("top-label")]),
      badge: text(".badge"),
      flag: text(".flag-p"),
      busy: !document.getElementById("busy").hidden,
      slow: !document.getElementById("slow").hidden,
      disabled: document.getElementById("classify").disabled,
    };
  });
  // Types text, sends it with the button or with Ctrl+Enter, and returns what shows once the page is no longer busy.
  async function classify(text, keys = false) {
    await page.fill("#chat", text);
    if (keys) await page.press("#chat", "Control+Enter");
    else await page.click("#classify");
    await page.locator("#busy").waitFor({ state: "hidden" });
    return shown();
  }

  answerLabel = (route) => route.fulfill(json(200, answer));
  let s = await classify("user: a dog sat\nassistant: the cat sat on a mat\nuser: the dogs sat on the mats", true);
  const bars = Object.entries(answer.main.probabilities).map(([code, p]) => [names[code], percent(p),
    code === answer.main.label]);
  check("Ctrl+Enter sends the chat, and the answer is one card: the main label, its bars in decision order, the flag",
        posts === 1 && s.visible && !s.error && s.name === names[answer.main.label] && s.code === answer.main.label &&
        JSON.stringify(s.bars) === JSON.stringify(bars) && s.badge === answer.commercial.label &&
        s.flag === `probability of yes ${percent(answer.commercial.probability)}`, JSON.stringify(s));

  // A request held back, as a sleeping server holds it: the last answer must not stay on screen as if it were this one.
  let held = null;
  answerLabel = (route) => { held = route; };
  await page.fill("#chat", "how do index funds work");
  await page.click("#classify");
  while (held === null) await page.waitForTimeout(20);
  s = await shown();
  check("while a request waits, the last answer is gone and only the busy state shows",
        !s.visible && s.text === "" && s.busy && s.disabled && !s.slow, JSON.stringify(s));
  await page.waitForTimeout(1700);
  s = await shown();
  const hint = (await page.textContent("#slow")).replace(/\s+/g, " ");
  check("after 1.5 s the hint says the first request after a quiet spell takes about a minute",
        s.slow && !s.visible && hint.includes("about a minute"), JSON.stringify({ ...s, hint }));
  const other = { main: { label: "navigational", probabilities: { social_other: 0.05, make_change: 0.1,
    navigational: 0.45, fact_lookup: 0.3, explanation_advice: 0.1 } }, commercial: { label: "yes", probability: 0.7 } };
  await held.fulfill(json(200, other));
  await page.locator("#busy").waitFor({ state: "hidden" });
  s = await shown();
  check("the answer then takes the busy state's place", s.visible && s.code === "navigational" && s.badge === "yes" &&
        s.flag === "probability of yes 70.0%" && !s.slow && !s.disabled, JSON.stringify(s));

  answerLabel = (route) => route.abort("failed");
  s = await classify("how do index funds work");
  check("a network failure says the server could not be reached, and that a first request can take a minute",
        s.error && s.text.includes("could not be reached") && s.text.includes("minute"), s.text);

  for (const [what, reply] of [
    ["an answer without probabilities", json(200, { main: { label: "fact_lookup" }, commercial: answer.commercial })],
    ["an answer that is not JSON", { status: 200, contentType: "text/html", body: "<p>not an answer</p>" }],
  ]) {
    answerLabel = (route) => route.fulfill(reply);
    s = await classify("how do index funds work");
    check(`${what} is reported as an answer that could not be shown, not as a server out of reach`,
          s.error && s.text.includes("could not be shown") && !s.text.includes("could not be reached"), s.text);
  }

  answerLabel = (route) => route.fulfill(json(400, { detail: "The last turn must be the user's message to label." }));
  s = await classify("user: hi\nassistant: hello");
  check("a refusal shows the server's message", s.error && s.text.endsWith("The last turn must be the user's message " +
        "to label.") && !s.text.includes("could not"), s.text);

  answerLabel = (route) => route.fulfill({ status: 502, contentType: "text/html", body: "<h1>Bad gateway</h1>" });
  s = await classify("how do index funds work");
  check("an answer with no message names its status", s.error && s.text.includes("502"), s.text);

  const before = posts;
  s = await classify("a".repeat(20_001));
  check("a chat over 20,000 characters is refused in the page, with no request",
        s.error && s.text.endsWith(LIMIT) && posts === before, JSON.stringify({ text: s.text, posts: posts - before }));

  check("no page error, no Content-Security-Policy refusal, and nothing asked of another site or file",
        errors.length === 0 && others.length === 0, JSON.stringify({ errors, others }));
} catch (error) {
  check("the checks ran to the end", false, String(error));
} finally {
  await browser.close();
}
process.stdout.write(results.join("\n") + "\n");
process.exit(results.some((line) => line.startsWith("FAIL")) ? 1 : 0);
