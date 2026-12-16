/**
 * End-to-end checks for the shipped file. Only maintainers need Playwright.
 * Use BEST_CARS_CHROMIUM for an existing local browser executable.
 */
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs/promises");
const path = require("node:path");
const { pathToFileURL } = require("node:url");
const { chromium } = require("playwright");

test("Explore the local snapshot without a network or server", async (t) => {
  const browser = await chromium.launch({
    executablePath: process.env.BEST_CARS_CHROMIUM || undefined,
  });
  t.after(() => browser.close());
  const p = await browser.newPage({
    offline: true,
    viewport: { width: 1440, height: 920 },
    acceptDownloads: true,
  });
  const errors = [],
    network = [];
  p.on("pageerror", (e) => errors.push(e.message));
  p.on("console", (msg) => {
    if (msg.type() === "error") errors.push(msg.text());
  });
  p.on("request", (req) => {
    if (/^https?:/.test(req.url())) network.push(req.url());
  });
  p.setDefaultTimeout(5000);
  await p.goto(pathToFileURL(path.join(__dirname, "Best_Cars.html")).href);
  const find = (selector) => p.locator(selector).first();
  const click = (selector) => find(selector).click();
  const text = (selector) => find(selector).innerText();
  const nav = async (key) => {
    await click('nav a[href="#' + key + '"]');
    await find('nav a.active[href="#' + key + '"]').waitFor();
  };
  const download = async (selector) => {
    const [file] = await Promise.all([p.waitForEvent("download"), click(selector)]);
    return fs.readFile(await file.path(), "utf8");
  };
  const slider = (selector, value) =>
    find(selector).evaluate((el, v) => {
      el.value = v;
      el.dispatchEvent(new Event("input", { bubbles: true }));
    }, String(value));
  const published = await p.evaluate(() =>
    JSON.parse(document.getElementById("snapshot").textContent).sha.startsWith("697037f5b3cf247e"),
  );
  const count = Number(await text("#rankCount"));
  assert.ok(count > 0);
  if (published) assert.equal(count, 143);
  await click('[data-key="adac"]');
  assert.match(await text("#dialog"), /1,000/);
  await p.keyboard.press("Escape");
  await p.fill("#rankQuery", "Corolla");
  await click("#list tr[data-select] .name");
  assert.match(await text("#feature"), /Toyota Corolla/);
  if (published) assert.equal(await text("#featuredScore"), "36.4");
  await slider("#adac", 0);
  if (published) assert.equal(await text("#featuredScore"), "61.7");
  await click('#feature [data-act="detail"]');
  assert.match(await text("#dialog"), /Traficom/);
  await p.keyboard.press("Escape");
  await slider("#traficom", 0);
  await slider("#tuv", 0);
  assert.match(await text("#list"), /All weights are zero/);
  await click('[data-act="reset"]');
  await p.selectOption("#rankShow", "500");
  assert.equal(await p.locator("#list tr[data-select]").count(), count);
  for (const mode of ["risk", "make", "heat"]) await p.selectOption("#chartStyle", mode);
  await click('[data-act="strict"][data-v="1"]');
  if (published) assert.equal(await p.locator("#block option").count(), 7);
  await p.selectOption("#block", { index: 1 });
  assert.match(await text("#featuredRank"), /group 2/);
  await click('[data-act="reset"]');
  await p.check("#cleanBench");
  assert.ok((await p.locator("#list tr[data-select]").count()) > 0);
  await p.uncheck("#cleanBench");
  await click("#lookup");
  await p.fill("#finder", "VW TROC");
  await p.press("#finder", "Enter");
  assert.match(await text("#feature"), /Volkswagen T-Roc/);
  await nav("rates");
  await p.fill("#rateQ", "T-Roc");
  await find("#wilson .rline").press("Enter");
  if (published) assert.match(await text("#dialog"), /11 failures in 746 tests/);
  await p.keyboard.press("Escape");
  await click('[data-key="wilson"]');
  assert.match(await text("#dialog"), /Wilson/);
  await p.keyboard.press("Escape");
  await p.fill("#rateQ", "");
  await p.selectOption("#rateOrder", "upper");
  await p.selectOption("#rateAge", { index: 1 });
  await p.check("#rateMakeColour");
  for (const source of ["tuv", "adac"]) {
    await p.selectOption("#rateSource", source);
    await find("#wilson .rline").press("Enter");
    assert.match(await text("#dialog"), /no interval/);
    await p.keyboard.press("Escape");
  }
  await nav("rank");
  await click('#feature [data-act="profile"]');
  await find('[data-act="restorePicks"]').waitFor();
  assert.equal(await p.locator(".chip").count(), 1);
  await click('[data-act="restorePicks"]');
  assert.equal(await p.locator(".chip").count(), 3);
  await p.check("#common");
  await find("#compare-traficom .point").waitFor();
  await click('[data-act="compareMode"][data-v="peer"]');
  await p.uncheck("#common");
  await p.selectOption("#year-traficom", { index: 1 });
  await p.selectOption("#histMode", "registration");
  await p.selectOption("#histKey", { index: 1 });
  await find("#compare-history").waitFor();
  const svg = await download('[data-act="svg"][data-v="compare-history"]');
  assert.match(svg, /Toyota Corolla/);
  assert.ok(
    await p.evaluate(
      (x) => !new DOMParser().parseFromString(x, "image/svg+xml").querySelector("parsererror"),
      svg,
    ),
  );
  await nav("insights");
  await p.selectOption("#minAges", "1");
  await click("button.tile");
  await find("#dialog").waitFor();
  await p.keyboard.press("Escape");
  await click('[data-act="explore"][data-v="km"]');
  await p.selectOption('[data-zoom="scatter"]', "200");
  assert.ok(
    await find("#scatter").evaluate(
      (el) => el.parentElement.scrollWidth > el.parentElement.clientWidth,
    ),
  );
  await p.selectOption('[data-zoom="scatter"]', "0");
  assert.ok(
    await find("#scatter").evaluate(
      (el) => el.parentElement.scrollWidth === el.parentElement.clientWidth,
    ),
  );
  await p.check("#expSize");
  await p.selectOption("#distance", "mi");
  await p.fill("#expQuery", "Corolla");
  await find("#scatter [data-act]").press("Enter");
  assert.match(await text("#dialog"), /Corolla/i);
  await p.keyboard.press("Escape");
  await click('[data-act="explore"][data-v="gap"]');
  await find("#scatter").waitFor();
  await nav("data");
  const tsv = await download('[data-act="export"]');
  const lines = tsv.trimEnd().split("\n");
  if (published) assert.equal(lines.length, 8925);
  assert.ok(lines.every((s) => s.split("\t").length === lines[0].split("\t").length));
  await p.fill("#dataQ", "T-Roc");
  assert.match(await text("#evidence"), /T-Roc/);
  await p.fill("#dataQ", "");
  await p.selectOption("#dataKind", "total");
  if (published) assert.match(await text("#evidence"), /Cupra/i);
  await nav("guide");
  await click('summary:has-text("repair budget")');
  await p.fill('[data-cost="0"]', "105.35");
  await p.fill('[data-qty="0"]', "3");
  assert.equal(await text("#totalCost"), "Total £316.05");
  await p.setViewportSize({ width: 390, height: 844 });
  for (const key of ["rank", "compare", "rates", "insights", "data", "guide"]) {
    await nav(key);
    assert.ok(
      await p.evaluate(
        () =>
          document.documentElement.scrollWidth <= innerWidth &&
          [...document.querySelectorAll("nav a")].every(
            (x) => x.getBoundingClientRect().right <= innerWidth,
          ),
      ),
      key,
    );
  }
  assert.deepEqual(errors, []);
  assert.deepEqual(network, []);
});
