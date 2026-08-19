// app.js
// ------
// DOM orchestration: fetch (or fall back to embedded demo data), render
// metric cards, and render every chart by calling the pure functions in
// charts.js and injecting the resulting SVG markup. This file is the only
// one that touches `document` -- everything computable without a DOM lives
// in charts.js so it can be unit-tested with plain Node.

const { COLORS, scaleLinear, niceExtent, lineSeriesPoints, barLayout, histogramLayout, tickValues } = window.LOBCharts;

const els = {
  statusBar: document.getElementById("status-bar"),
  statusDot: document.getElementById("status-dot"),
  statusText: document.getElementById("status-text"),
  errorBox: document.getElementById("error-box"),
  runBtn: document.getElementById("run-btn"),
  nSteps: document.getElementById("n-steps"),
  seed: document.getElementById("seed"),
  horizon: document.getElementById("horizon"),
  quantile: document.getElementById("quantile"),
  apiKey: document.getElementById("api-key"),
  metricsGrid: document.getElementById("metrics-grid"),
  apiDocsLink: document.getElementById("api-docs-link"),
};

function setStatus(kind, text) {
  els.statusDot.className = `dot ${kind}`;
  els.statusText.textContent = text;
}

function showError(msg) {
  els.errorBox.textContent = msg;
  els.errorBox.classList.add("show");
}
function clearError() {
  els.errorBox.classList.remove("show");
  els.errorBox.textContent = "";
}

function fmtPct(x) {
  return `${(x * 100).toFixed(1)}%`;
}
function fmtNum(x, d = 3) {
  return Number(x).toFixed(d);
}

// ---------------------------------------------------------------- fetch --
async function fetchDemo() {
  const res = await fetch(`${window.API_BASE_URL}/api/pipeline/demo`, {
    signal: AbortSignal.timeout(30000),
  });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `API returned ${res.status}`);
  }
  return res.json();
}

async function fetchLive(params) {
  const qs = new URLSearchParams(params).toString();
  const headers = {};
  const key = els.apiKey.value.trim();
  if (key) headers["X-API-Key"] = key;

  const res = await fetch(`${window.API_BASE_URL}/api/pipeline/run?${qs}`, {
    headers,
    signal: AbortSignal.timeout(30000),
  });
  if (res.status === 401) {
    throw new Error("This deployment requires an API key to run custom parameters \u2014 enter it above and try again.");
  }
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `API returned ${res.status}`);
  }
  return res.json();
}

// Initial page load: always the free/open/cached endpoint, so the dashboard
// never requires a key just to show something real on first paint.
async function loadInitial() {
  clearError();
  if (!window.API_BASE_URL) {
    setStatus("demo", "Static snapshot \u2014 no live API configured (see web/config.js). Showing a real, saved pipeline run.");
    return window.DEMO_DATA;
  }
  try {
    setStatus("demo", "Contacting live API\u2026");
    const data = await fetchDemo();
    setStatus("live", `Live \u2014 API run in ${data.meta.runtime_seconds}s (n_steps=${data.config.n_steps}, seed=${data.config.seed})`);
    return data;
  } catch (e) {
    setStatus("demo", "Live API unreachable \u2014 showing a static snapshot (real pipeline output, not recomputed)");
    return window.DEMO_DATA;
  }
}

// Explicit "Run Pipeline" click: the protected, always-fresh endpoint.
// May require an API key depending on how this deployment is configured.
async function loadCustomRun(params) {
  clearError();
  if (!window.API_BASE_URL) {
    showError("No live API configured (set window.API_BASE_URL in web/config.js) \u2014 " +
              "custom runs need a live backend; the static snapshot above is all that's available otherwise.");
    throw new Error("no API configured");
  }
  try {
    setStatus("demo", "Contacting live API\u2026");
    const data = await fetchLive(params);
    setStatus("live", `Live \u2014 API run in ${data.meta.runtime_seconds}s (n_steps=${data.config.n_steps}, seed=${data.config.seed})`);
    return data;
  } catch (e) {
    showError(`Pipeline run failed: ${e.message}`);
    throw e;
  }
}

// ----------------------------------------------------------------- SVG --
function svgOpen(vw, vh) {
  return `<svg viewBox="0 0 ${vw} ${vh}" xmlns="http://www.w3.org/2000/svg">`;
}

function axisLine(x1, y1, x2, y2) {
  return `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="${COLORS.grid}" stroke-width="1"/>`;
}

function gridLines(plot, yDomain, nTicks = 5) {
  const [x0, x1, y0, y1] = plot;
  const ticks = tickValues(yDomain[0], yDomain[1], nTicks);
  return ticks
    .map((t) => {
      const y = scaleLinear(t, yDomain[0], yDomain[1], y1, y0);
      return `<line x1="${x0}" y1="${y.toFixed(1)}" x2="${x1}" y2="${y.toFixed(1)}" stroke="${COLORS.grid}" stroke-width="1" opacity="0.6"/>
              <text x="${x0 - 8}" y="${(y + 3).toFixed(1)}" text-anchor="end" class="axis-label">${fmtNum(t, 1)}</text>`;
    })
    .join("");
}

// ---------------------------------------------------------- chart: equity
function renderEquityChart(data) {
  const el = document.getElementById("chart-equity");
  const aggr = data.backtest.aggressive.equity_curve;
  const pass = data.backtest.passive.equity_curve;
  const vw = 1080, vh = 340;
  const plot = [55, vw - 20, 20, vh - 40];
  const xs = aggr.map((_, i) => i);
  const yDomain = niceExtent([...aggr, ...pass, 0]);

  const aggrPts = lineSeriesPoints(xs, aggr, plot, [0, xs.length - 1], yDomain);
  const passPts = lineSeriesPoints(xs.map((_, i) => i), pass, plot, [0, pass.length - 1], yDomain);
  const zeroY = scaleLinear(0, yDomain[0], yDomain[1], plot[3], plot[2]);

  const aggrStats = data.backtest.aggressive;
  const passStats = data.backtest.passive;

  el.innerHTML = `
    <div class="chart-title">Backtest: Execution Style Comparison</div>
    <div class="chart-subtitle">src/backtest.py :: run_backtest() &mdash; fees + market-impact slippage</div>
    ${svgOpen(vw, vh)}
      ${gridLines(plot, yDomain)}
      <line x1="${plot[0]}" y1="${zeroY.toFixed(1)}" x2="${plot[1]}" y2="${zeroY.toFixed(1)}" stroke="${COLORS.muted}" stroke-width="1" stroke-dasharray="4,3"/>
      <polyline points="${passPts}" fill="none" stroke="${COLORS.green}" stroke-width="2"/>
      <polyline points="${aggrPts}" fill="none" stroke="${COLORS.red}" stroke-width="2"/>
      ${axisLine(plot[0], plot[2], plot[0], plot[3])}
    </svg>
    <div class="legend-row">
      <span><span class="swatch" style="background:${COLORS.red}"></span>Aggressive (taker) &mdash; ${aggrStats.n_trades} trades, ${fmtPct(aggrStats.win_rate)} win rate, PF ${fmtNum(aggrStats.profit_factor ?? 0, 2)}</span>
      <span><span class="swatch" style="background:${COLORS.green}"></span>Passive (maker) &mdash; ${passStats.n_trades} trades, ${fmtPct(passStats.win_rate)} win rate, PF ${fmtNum(passStats.profit_factor ?? 0, 2)}</span>
    </div>`;
}

// ------------------------------------------------------ chart: imbalance
function renderImbalanceChart(data) {
  const el = document.getElementById("chart-imbalance");
  const { bin_centers, bin_mean_bps, bin_sem_bps } = data.imbalance_alpha;
  const vw = 520, vh = 340;
  const plot = [50, vw - 15, 20, vh - 46];
  const yDomain = niceExtent([...bin_mean_bps.map((v, i) => v + bin_sem_bps[i]), ...bin_mean_bps.map((v, i) => v - bin_sem_bps[i]), 0]);
  const bars = barLayout(bin_mean_bps, plot, yDomain);

  const barsSvg = bars
    .map((b, i) => {
      const color = b.value >= 0 ? COLORS.green : COLORS.red;
      const sem = bin_sem_bps[i];
      const cx = b.x + b.width / 2;
      const errTop = scaleLinear(b.value + sem, yDomain[0], yDomain[1], plot[3], plot[2]);
      const errBot = scaleLinear(b.value - sem, yDomain[0], yDomain[1], plot[3], plot[2]);
      return `<rect x="${b.x.toFixed(1)}" y="${b.y.toFixed(1)}" width="${b.width.toFixed(1)}" height="${b.height.toFixed(1)}" fill="${color}"/>
              <line x1="${cx.toFixed(1)}" y1="${errTop.toFixed(1)}" x2="${cx.toFixed(1)}" y2="${errBot.toFixed(1)}" stroke="${COLORS.muted}" stroke-width="1"/>`;
    })
    .join("");

  el.innerHTML = `
    <div class="chart-title">Is the Injected Alpha Learnable?</div>
    <div class="chart-subtitle">order imbalance decile vs. mean fwd. return (bps) &plusmn; SEM</div>
    ${svgOpen(vw, vh)}
      ${gridLines(plot, yDomain, 4)}
      ${barsSvg}
      ${axisLine(plot[0], plot[2], plot[0], plot[3])}
    </svg>`;
}

// ------------------------------------------------- chart: model comparison
function renderModelComparisonChart(data) {
  const el = document.getElementById("chart-model-comparison");
  const sq = data.signal_quality;
  const isDeepSelected = sq.selected_model.startsWith("Deep");
  const vw = 520, vh = 340;
  const plot = [50, vw - 15, 20, vh - 56];

  const groups = [
    { label: "Ridge", val: sq.baseline_val_ic, test: sq.baseline_test_ic, selected: !isDeepSelected },
    { label: "Deep", val: sq.deep_val_ic, test: sq.deep_test_ic, selected: isDeepSelected },
  ];
  const allVals = groups.flatMap((g) => [g.val, g.test]);
  const yDomain = niceExtent([...allVals, 0], 0.18);

  const groupWidth = (plot[1] - plot[0]) / groups.length;
  const barW = groupWidth * 0.32;
  const zeroY = scaleLinear(0, yDomain[0], yDomain[1], plot[3], plot[2]);

  const bars = groups
    .map((g, i) => {
      const gx = plot[0] + i * groupWidth + groupWidth / 2;
      const valColor = g.selected ? COLORS.amber : COLORS.muted;
      const testColor = g.selected ? COLORS.cyan : "#3a4152";
      const valY = scaleLinear(g.val, yDomain[0], yDomain[1], plot[3], plot[2]);
      const testY = scaleLinear(g.test, yDomain[0], yDomain[1], plot[3], plot[2]);
      const label = `<text x="${gx.toFixed(1)}" y="${plot[3] + 18}" text-anchor="middle" class="axis-label">${g.label}</text>`;
      const star = g.selected
        ? `<text x="${gx.toFixed(1)}" y="${Math.min(valY, testY) - 8}" text-anchor="middle" fill="${COLORS.amber}" font-family="var(--mono)" font-size="14">&#9733; selected</text>`
        : "";
      return `<rect x="${(gx - barW - 2).toFixed(1)}" y="${Math.min(valY, zeroY).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.abs(valY - zeroY).toFixed(1)}" fill="${valColor}"/>
              <rect x="${(gx + 2).toFixed(1)}" y="${Math.min(testY, zeroY).toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.abs(testY - zeroY).toFixed(1)}" fill="${testColor}"/>
              ${label}${star}`;
    })
    .join("");

  el.innerHTML = `
    <div class="chart-title">Model Selection: Deep vs. Linear Baseline</div>
    <div class="chart-subtitle">selected by validation IC only, never by test IC</div>
    ${svgOpen(vw, vh)}
      ${gridLines(plot, yDomain, 4)}
      <line x1="${plot[0]}" y1="${zeroY.toFixed(1)}" x2="${plot[1]}" y2="${zeroY.toFixed(1)}" stroke="${COLORS.grid}" stroke-width="1"/>
      ${bars}
    </svg>
    <div class="legend-row">
      <span><span class="swatch" style="background:${COLORS.amber}"></span>Validation IC</span>
      <span><span class="swatch" style="background:${COLORS.cyan}"></span>Test IC (informational only)</span>
    </div>`;
}

// -------------------------------------------------- chart: prediction dist
function renderPredictionChart(data) {
  const el = document.getElementById("chart-prediction");
  const { bin_edges_bps, bin_counts, lo_threshold_bps, hi_threshold_bps } = data.prediction_distribution;
  const vw = 520, vh = 340;
  const plot = [50, vw - 15, 20, vh - 40];
  const xDomain = [bin_edges_bps[0], bin_edges_bps[bin_edges_bps.length - 1]];
  const bars = histogramLayout(bin_edges_bps, bin_counts, plot);

  const barsSvg = bars
    .map((b) => {
      const traded = b.binStart <= lo_threshold_bps || b.binEnd >= hi_threshold_bps;
      return `<rect x="${b.x.toFixed(1)}" y="${b.y.toFixed(1)}" width="${b.width.toFixed(1)}" height="${b.height.toFixed(1)}" fill="${traded ? COLORS.amber : COLORS.cyan}"/>`;
    })
    .join("");
  const loX = scaleLinear(lo_threshold_bps, xDomain[0], xDomain[1], plot[0], plot[1]);
  const hiX = scaleLinear(hi_threshold_bps, xDomain[0], xDomain[1], plot[0], plot[1]);

  el.innerHTML = `
    <div class="chart-title">Prediction Distribution &mdash; IC = ${fmtNum(data.signal_quality.ic, 3)}</div>
    <div class="chart-subtitle">amber = traded (top/bottom ${(data.config.signal_quantile * 100).toFixed(0)}%), cyan = flat</div>
    ${svgOpen(vw, vh)}
      ${barsSvg}
      <line x1="${loX.toFixed(1)}" y1="${plot[2]}" x2="${loX.toFixed(1)}" y2="${plot[3]}" stroke="${COLORS.amber}" stroke-width="1.5" stroke-dasharray="4,3"/>
      <line x1="${hiX.toFixed(1)}" y1="${plot[2]}" x2="${hiX.toFixed(1)}" y2="${plot[3]}" stroke="${COLORS.amber}" stroke-width="1.5" stroke-dasharray="4,3"/>
      ${axisLine(plot[0], plot[2], plot[0], plot[3])}
      ${axisLine(plot[0], plot[3], plot[1], plot[3])}
    </svg>`;
}

// -------------------------------------------------------- chart: LOB book
function renderLobChart(data) {
  const el = document.getElementById("chart-lob");
  const { bid_px, bid_sz, ask_px, ask_sz, step } = data.lob_snapshot;
  const vw = 520, vh = 340;
  const plot = [90, vw - 15, 20, vh - 30];

  const prices = [...[...bid_px].reverse(), ...ask_px];
  const sizes = [...[...bid_sz].reverse().map((s) => -s), ...ask_sz];
  const maxAbs = Math.max(...sizes.map(Math.abs));
  const xDomain = [-maxAbs * 1.05, maxAbs * 1.05];
  const rowH = (plot[3] - plot[2]) / prices.length;
  const zeroX = scaleLinear(0, xDomain[0], xDomain[1], plot[0], plot[1]);

  const rows = prices
    .map((px, i) => {
      const sz = sizes[i];
      const y = plot[2] + i * rowH;
      const x2 = scaleLinear(sz, xDomain[0], xDomain[1], plot[0], plot[1]);
      const barX = Math.min(zeroX, x2);
      const barW = Math.abs(x2 - zeroX);
      const color = sz < 0 ? COLORS.green : COLORS.red;
      return `<rect x="${barX.toFixed(1)}" y="${(y + rowH * 0.15).toFixed(1)}" width="${barW.toFixed(1)}" height="${(rowH * 0.7).toFixed(1)}" fill="${color}"/>
              <text x="${plot[0] - 8}" y="${(y + rowH / 2 + 3).toFixed(1)}" text-anchor="end" class="axis-label">$${px.toFixed(2)}</text>`;
    })
    .join("");

  el.innerHTML = `
    <div class="chart-title">Order Book Depth Ladder</div>
    <div class="chart-subtitle">one live simulated snapshot, t=${step.toLocaleString()}</div>
    ${svgOpen(vw, vh)}
      ${rows}
      <line x1="${zeroX.toFixed(1)}" y1="${plot[2]}" x2="${zeroX.toFixed(1)}" y2="${plot[3]}" stroke="${COLORS.text}" stroke-width="1"/>
    </svg>`;
}

// -------------------------------------------------------------- metrics --
function renderMetrics(data) {
  const sq = data.signal_quality;
  const aggr = data.backtest.aggressive;
  const pass = data.backtest.passive;
  els.metricsGrid.innerHTML = `
    <div class="metric-card">
      <div class="label">Information Coefficient</div>
      <div class="value">${fmtNum(sq.ic, 3)}</div>
      <div class="sub">out-of-sample</div>
    </div>
    <div class="metric-card">
      <div class="label">Model Selected</div>
      <div class="value" style="font-size:16px;">${sq.selected_model}</div>
      <div class="sub">val IC: Ridge ${fmtNum(sq.baseline_val_ic, 3)} vs. Deep ${fmtNum(sq.deep_val_ic, 3)}</div>
    </div>
    <div class="metric-card aggressive">
      <div class="label">Aggressive (taker)</div>
      <div class="value">${aggr.n_trades} trades</div>
      <div class="sub">${fmtPct(aggr.win_rate)} win rate &middot; PF ${fmtNum(aggr.profit_factor ?? 0, 2)}</div>
    </div>
    <div class="metric-card passive">
      <div class="label">Passive (maker)</div>
      <div class="value">${pass.n_trades} trades</div>
      <div class="sub">${fmtPct(pass.win_rate)} win rate &middot; PF ${fmtNum(pass.profit_factor ?? 0, 2)}</div>
    </div>`;
}

// ---------------------------------------------------------------- render --
function renderAll(data) {
  renderMetrics(data);
  renderEquityChart(data);
  renderImbalanceChart(data);
  renderModelComparisonChart(data);
  renderPredictionChart(data);
  renderLobChart(data);
}

// ----------------------------------------------------------------- init --
async function runCustom() {
  const params = {
    n_steps: els.nSteps.value,
    seed: els.seed.value,
    horizon: els.horizon.value,
    signal_quantile: els.quantile.value,
  };
  els.runBtn.disabled = true;
  els.runBtn.textContent = "\u25b6 Running\u2026";
  try {
    const data = await loadCustomRun(params);
    renderAll(data);
  } catch (e) {
    console.error(e);
  } finally {
    els.runBtn.disabled = false;
    els.runBtn.textContent = "\u25b6 Run Pipeline";
  }
}

const API_KEY_SESSION_STORAGE_KEY = "lob-alpha-api-key";

function init() {
  if (window.API_BASE_URL) {
    els.apiDocsLink.href = `${window.API_BASE_URL}/docs`;
  } else {
    els.apiDocsLink.style.display = "none";
  }

  // Restore a previously-entered key for this tab only (sessionStorage, not
  // localStorage) -- convenience across re-runs in one session, cleared on
  // tab close. Never pre-filled from any shipped file.
  const savedKey = sessionStorage.getItem(API_KEY_SESSION_STORAGE_KEY);
  if (savedKey) els.apiKey.value = savedKey;
  els.apiKey.addEventListener("input", () => {
    sessionStorage.setItem(API_KEY_SESSION_STORAGE_KEY, els.apiKey.value);
  });

  els.runBtn.addEventListener("click", runCustom);

  renderAll(window.DEMO_DATA); // paint immediately with embedded data, no flash of empty content
  loadInitial().then(renderAll); // then attempt the free live demo fetch (or confirm the demo data stands)
}

document.addEventListener("DOMContentLoaded", init);
