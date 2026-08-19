// charts.js
// ---------
// Pure functions that turn data arrays into SVG geometry (path strings,
// rect lists, scale functions). Deliberately has ZERO DOM dependency --
// every function here takes plain data in and returns plain
// strings/numbers/objects out, which is what makes it possible to unit
// test with plain `node charts.test.js`, with no browser or bundler
// required. app.js is the only file that touches the DOM; it calls these
// functions and injects the results as innerHTML.
//
// Wrapped in an IIFE so its internal `const`/`function` declarations don't
// leak into the shared top-level scope that classic <script> tags have in
// browsers (unlike Node's per-file module isolation) -- without this,
// charts.js's `const COLORS` would collide with app.js destructuring
// `COLORS` from window.LOBCharts, which is exactly the bug this caught
// when actually rendered in a browser rather than just syntax-checked.
(function () {

const COLORS = {
  bg: "#0B0E14",
  panel: "#0F1420",
  grid: "#262C3B",
  text: "#E8E6E0",
  muted: "#8A8F98",
  amber: "#E8A33D",
  cyan: "#4FD1C5",
  green: "#3FBF7F",
  red: "#E5484D",
};

/** Linear scale: maps a value from [domainMin, domainMax] to [rangeMin, rangeMax]. Clamped. */
function scaleLinear(value, domainMin, domainMax, rangeMin, rangeMax) {
  if (domainMax === domainMin) return (rangeMin + rangeMax) / 2;
  const t = (value - domainMin) / (domainMax - domainMin);
  const clamped = Math.max(0, Math.min(1, t));
  return rangeMin + clamped * (rangeMax - rangeMin);
}

function niceExtent(values, padFrac = 0.08) {
  let min = Math.min(...values);
  let max = Math.max(...values);
  if (min === max) {
    min -= 1;
    max += 1;
  }
  const pad = (max - min) * padFrac;
  return [min - pad, max + pad];
}

/**
 * Builds an SVG polyline `points` attribute string from parallel x/y arrays,
 * mapped into a plotting rectangle [x0,x1] x [y0,y1] (y0 = top, y1 = bottom,
 * matching SVG's downward y-axis).
 */
function lineSeriesPoints(xs, ys, plot, xDomain, yDomain) {
  const [x0, x1, y0, y1] = plot;
  const [xMin, xMax] = xDomain;
  const [yMin, yMax] = yDomain;
  return xs
    .map((x, i) => {
      const px = scaleLinear(x, xMin, xMax, x0, x1);
      const py = scaleLinear(ys[i], yMin, yMax, y1, y0); // inverted: higher value -> smaller svg y
      return `${px.toFixed(2)},${py.toFixed(2)}`;
    })
    .join(" ");
}

/** Layout for a vertical bar chart: returns [{x, y, width, height, value}] in SVG pixel space. */
function barLayout(values, plot, yDomain, opts = {}) {
  const [x0, x1, y0, y1] = plot;
  const [yMin, yMax] = yDomain;
  const n = values.length;
  const gap = opts.gap ?? 0.22; // fraction of slot width used as inter-bar gap
  const slotWidth = (x1 - x0) / n;
  const barWidth = slotWidth * (1 - gap);
  const zeroY = scaleLinear(0, yMin, yMax, y1, y0);

  return values.map((v, i) => {
    const slotX = x0 + i * slotWidth + (slotWidth - barWidth) / 2;
    const vY = scaleLinear(v, yMin, yMax, y1, y0);
    const top = Math.min(vY, zeroY);
    const height = Math.abs(vY - zeroY);
    return { x: slotX, y: top, width: barWidth, height, value: v, zeroY };
  });
}

/** Histogram bar layout from precomputed bin edges + counts (server already binned the data). */
function histogramLayout(edges, counts, plot) {
  const [x0, x1, y0, y1] = plot;
  const xMin = edges[0];
  const xMax = edges[edges.length - 1];
  const maxCount = Math.max(...counts, 1);
  const gap = 1; // px gap between bars

  return counts.map((c, i) => {
    const left = scaleLinear(edges[i], xMin, xMax, x0, x1);
    const right = scaleLinear(edges[i + 1], xMin, xMax, x0, x1);
    const barTop = scaleLinear(c, 0, maxCount, y1, y0);
    return {
      x: left + gap / 2,
      width: Math.max(0, right - left - gap),
      y: barTop,
      height: y1 - barTop,
      count: c,
      binStart: edges[i],
      binEnd: edges[i + 1],
    };
  });
}

/** Formats an axis tick array evenly spaced across a domain. */
function tickValues(min, max, count = 5) {
  const step = (max - min) / (count - 1);
  return Array.from({ length: count }, (_, i) => min + i * step);
}

const LOBCharts = {
  COLORS,
  scaleLinear,
  niceExtent,
  lineSeriesPoints,
  barLayout,
  histogramLayout,
  tickValues,
};

// Browsers: classic <script> top-level const/let does NOT attach to
// `window` automatically (unlike `var`), so this is explicit -- app.js
// reads window.LOBCharts. Node (charts.test.js): CommonJS export instead.
if (typeof window !== "undefined") {
  window.LOBCharts = LOBCharts;
}
if (typeof module !== "undefined") {
  module.exports = LOBCharts;
}

})();

