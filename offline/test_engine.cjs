/** Regression tests for the numerical code inside the distributed HTML file. */
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const read = (name) => fs.readFileSync(path.resolve(__dirname, name), "utf8");
const html = read("Best_Cars.html");
const script = (tag) => html.split(tag)[1].split("</script>")[0];
const data = JSON.parse(script('<script type="application/json" id="snapshot">'));
const e = vm.runInNewContext(script('<script id="engine">') + "\nEngine");
const db = e.unpack({ data });
const options = {
  weights: e.defaults,
  lo: 2,
  hi: 15,
  tests: 100,
  minimum: 2,
  cohorts: 3,
  strict: false,
};
const rank = (updates = {}) => e.rank({ db, options: { ...options, ...updates } });
const published = {
  skip: data.sha !== "697037f5b3cf247eec3a519bf4da7ddc5c2a36bef53a8896c8bfcc4c58e91ffb",
};
const close = (a, b) => {
  assert.ok(Number.isFinite(a) && Math.abs(a - Number(b)) < 1e-8, String(a) + " differs from " + b);
};

/** Read the two repository reference tables, whose fields contain no embedded tabs. */
function reference({ file }) {
  const [first, ...lines] = read("../" + file)
    .trimEnd()
    .split(/\r?\n/);
  const names = first.split("\t");
  return lines.map((line) => {
    const row = line.split("\t");
    assert.equal(row.length, names.length);
    return Object.fromEntries(names.map((k, i) => [k, row[i]]));
  });
}

test(
  "Default scores and missing-source bounds agree with the published Python results",
  published,
  () => {
    const rows = reference({ file: "exploratory_ranking_with_gaps.tsv" });
    const byId = new Map(rank().groups[0].map((p) => [p.m.id, p]));
    assert.equal(byId.size, rows.length);
    for (const r of rows) {
      const p = byId.get(r.model_id);
      assert.ok(p, r.model_id);
      assert.equal(p.rank, +r.rank);
      close(p.score, r.score);
      close(p.low, r.score_lower);
      close(p.high, r.score_upper);
      close(100 * p.coverage, r.weight_coverage);
      assert.equal(p.best, +r.best_missing_evidence_rank);
      assert.equal(p.worst, +r.worst_missing_evidence_rank);
      assert.equal(p.used.length, +r.cohorts);
    }
  },
);

test(
  "Matched rankings have the same competitors as Python; singletons remain unscored",
  published,
  () => {
    const rows = reference({ file: "coverage_matched_preferences.tsv" });
    const matched = rank({ strict: true });
    const byId = new Map(
      [...matched.profiles.values()].filter((p) => p.eligible).map((p) => [p.m.id, p]),
    );
    assert.equal(byId.size, rows.length);
    const blocks = new Map();
    for (const r of rows) {
      const p = byId.get(r.model_id);
      assert.ok(p, r.model_id);
      const key = r.comparison_group_id;
      if (!blocks.has(key)) blocks.set(key, p.signature);
      assert.equal(blocks.get(key), p.signature);
      if (+r.comparison_models === 1) {
        assert.equal(p.rank, null);
        assert.equal(p.score, null);
      } else {
        assert.equal(p.size, +r.comparison_models);
        assert.equal(p.rank, +r.rank);
        close(p.score, r.score);
      }
    }
    assert.equal(new Set(blocks.values()).size, blocks.size);
  },
);

test("Wilson limits require observed counts, protect boundaries and use the unrounded rate", () => {
  assert.equal(e.wilson({ x: null, n: null }), null);
  assert.throws(() => e.wilson({ x: 8, n: 7 }), /counts/);
  assert.throws(() => e.wilson({ x: 0, n: 0 }), /counts/);
  assert.equal(e.wilson({ x: 0, n: 7 })[0], 0);
  assert.equal(e.wilson({ x: 7, n: 7 })[1], 100);
  const [a, b] = e.wilson({ x: 11, n: 746 });
  assert.ok(Math.abs(a - 0.8253) < 0.0001 && Math.abs(b - 2.6209) < 0.0001);
  for (const r of db.rows) {
    if (r.c.s === "traficom") {
      close(r.rate, (100 * r.x) / r.n);
      assert.ok(r.interval[0] <= r.rate && r.interval[1] >= r.rate);
    } else assert.equal(r.interval, null);
  }
});

test("A single comparable peer set underlies search, ties and count filters", () => {
  for (const context of db.contexts) {
    const rows = e.cohort({ context });
    assert.ok(rows.every((r, i) => r.m.kind === "series" && (!i || r.rate >= rows[i - 1].rate)));
    const filtered = e.cohort({ context, minimum: 500, sort: "worst" });
    assert.ok(
      filtered.every((r, i) => (!r.n || r.n >= 500) && (!i || r.rate <= filtered[i - 1].rate)),
    );
    const seen = new Map();
    for (const r of context.rows) {
      if (seen.has(r.value)) assert.equal(r.peer, seen.get(r.value));
      seen.set(r.value, r.peer);
    }
  }
  const t = db.series.find((m) => e.matches(m, "VW T-ROC"));
  const c = db.series.find((m) => m.id === "toyota:corolla");
  const shared = e.aligned({ contexts: db.contexts, ids: [t.i, c.i] });
  assert.ok(shared.length > 0);
  assert.ok(shared.every((k) => t.rows.some((r) => r.c === k) && c.rows.some((r) => r.c === k)));
  assert.equal(e.aligned({ contexts: db.contexts, ids: [] }).length, 0);
  const cleaned = e.unpack({ data, keepTotal: false });
  assert.ok(cleaned.rows.filter((r) => r.m.kind === "total").every((r) => r.peer === null));
  assert.equal(cleaned.series.length, db.series.length);
});

test("Zero weights pause the ranking and a disabled source contributes no imputation", () => {
  assert.equal(rank({ weights: { traficom: 0, adac: 0, tuv: 0 } }).groups.length, 0);
  assert.throws(() => e.shares({ weights: { traficom: 0, adac: -1, tuv: 0 } }), /weights/);
  const result = rank({ weights: { traficom: 1, adac: 0, tuv: 1 } });
  for (const p of result.groups[0]) {
    assert.equal(p.coverage, 1);
    close(p.score, (p.part.traficom.raw + p.part.tuv.raw) / 2);
    assert.ok(!p.used.some((r) => r.c.s === "adac"));
  }
  const older = rank({ lo: 10, hi: 12, minimum: 1, tests: 500 });
  assert.ok(older.groups.length);
  for (const p of older.groups[0])
    assert.ok(p.used.every((r) => r.c.hi >= 10 && r.c.lo <= 12 && (!r.n || r.n >= 500)));
});

test("TSV escapes formula-like labels and retains negative numbers", () => {
  assert.equal(e.tsv({ rows: [["=x", "a\tb", "c\nd", -3, null]] }), "'=x\ta b\tc d\t-3\t\n");
});
