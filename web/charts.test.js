// charts.test.js
// Plain Node test file, no framework needed: `node web/charts.test.js`
// Tests the pure geometry math in charts.js -- the part of the frontend
// that's actually feasible to verify without a browser.

const assert = require("assert");
const {
  scaleLinear,
  niceExtent,
  lineSeriesPoints,
  barLayout,
  histogramLayout,
  tickValues,
} = require("./charts.js");

let passed = 0;
let failed = [];

function test(name, fn) {
  try {
    fn();
    passed++;
    console.log(`  PASS  ${name}`);
  } catch (e) {
    failed.push(name);
    console.log(`  FAIL  ${name}`);
    console.log(e.stack || e);
  }
}

test("scaleLinear maps domain midpoint to range midpoint", () => {
  const result = scaleLinear(5, 0, 10, 100, 200);
  assert.strictEqual(result, 150);
});

test("scaleLinear maps domain endpoints exactly", () => {
  assert.strictEqual(scaleLinear(0, 0, 10, 100, 200), 100);
  assert.strictEqual(scaleLinear(10, 0, 10, 100, 200), 200);
});

test("scaleLinear clamps values outside the domain", () => {
  assert.strictEqual(scaleLinear(-5, 0, 10, 100, 200), 100);
  assert.strictEqual(scaleLinear(15, 0, 10, 100, 200), 200);
});

test("scaleLinear handles a degenerate (zero-width) domain without dividing by zero", () => {
  const result = scaleLinear(5, 5, 5, 100, 200);
  assert.strictEqual(result, 150); // falls back to range midpoint
  assert.ok(Number.isFinite(result));
});

test("niceExtent pads a normal range symmetrically", () => {
  const [min, max] = niceExtent([0, 10], 0.1);
  assert.strictEqual(min, -1);
  assert.strictEqual(max, 11);
});

test("niceExtent handles all-identical values without a zero-width domain", () => {
  const [min, max] = niceExtent([5, 5, 5]);
  assert.ok(max > min);
});

test("lineSeriesPoints produces one coordinate pair per input point", () => {
  const xs = [0, 1, 2, 3];
  const ys = [10, 20, 15, 25];
  const points = lineSeriesPoints(xs, ys, [0, 100, 0, 50], [0, 3], [10, 25]);
  const pairs = points.split(" ");
  assert.strictEqual(pairs.length, 4);
});

test("lineSeriesPoints inverts y correctly (higher value -> smaller svg y)", () => {
  const xs = [0, 1];
  const ys = [0, 100]; // second point has the higher value
  const points = lineSeriesPoints(xs, ys, [0, 100, 0, 200], [0, 1], [0, 100]);
  const [p1, p2] = points.split(" ").map((p) => p.split(",").map(Number));
  assert.ok(p2[1] < p1[1], "higher data value should have a smaller (higher on screen) svg y");
});

test("barLayout returns one bar per value, all within the plot rectangle", () => {
  const values = [1, -2, 3, -0.5];
  const plot = [0, 400, 0, 200]; // x0, x1, y0, y1
  const bars = barLayout(values, plot, [-3, 3]);
  assert.strictEqual(bars.length, 4);
  for (const b of bars) {
    assert.ok(b.x >= 0 && b.x + b.width <= 400.001, `bar x out of bounds: ${JSON.stringify(b)}`);
    assert.ok(b.y >= 0 && b.y + b.height <= 200.001, `bar y out of bounds: ${JSON.stringify(b)}`);
    assert.ok(b.height >= 0);
  }
});

test("barLayout: positive values sit above the zero line, negative below", () => {
  const values = [5, -5];
  const bars = barLayout(values, [0, 100, 0, 100], [-10, 10]);
  // SVG y grows downward, so a positive bar's top should be ABOVE (smaller y than) the zero line,
  // and a negative bar's top should equal the zero line (extending downward).
  assert.ok(bars[0].y < bars[0].zeroY);
  assert.ok(Math.abs(bars[1].y - bars[1].zeroY) < 1e-6);
});

test("histogramLayout produces one bar per count and preserves total bar count", () => {
  const edges = [0, 1, 2, 3, 4];
  const counts = [5, 10, 3, 8];
  const bars = histogramLayout(edges, counts, [0, 400, 0, 100]);
  assert.strictEqual(bars.length, 4);
  assert.strictEqual(bars[0].binStart, 0);
  assert.strictEqual(bars[3].binEnd, 4);
});

test("histogramLayout tallest bar reaches the top of the plot area", () => {
  const edges = [0, 1, 2];
  const counts = [10, 50];
  const bars = histogramLayout(edges, counts, [0, 200, 0, 100]);
  assert.ok(Math.abs(bars[1].y - 0) < 1e-6, "tallest bar should start at plot top (y=0)");
});

test("tickValues returns the requested count, evenly spaced, including both endpoints", () => {
  const ticks = tickValues(0, 100, 5);
  assert.deepStrictEqual(ticks, [0, 25, 50, 75, 100]);
});

console.log(`\n${passed}/${passed + failed.length} passed`);
if (failed.length) {
  console.log("Failed:", failed.join(", "));
  process.exit(1);
}
