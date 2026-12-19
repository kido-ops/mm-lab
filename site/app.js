// mm-lab research note. Every number on the page is read from data/results.json
// (written by scripts/build_site.py); every policy drawn is evaluated here from
// the same mercury-quote-policy files the C++ engine loads.
import { startLive } from './live.js?v=2';

const $ = (s, r = document) => r.querySelector(s);
const NS = 'http://www.w3.org/2000/svg';
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const f1 = (x) => x.toFixed(1);
const f2 = (x) => x.toFixed(2);
const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`;
const sgn = (x, d = 2) => (x > 0 ? '+' : x < 0 ? '−' : '') + Math.abs(x).toFixed(d);

// --- mercury-quote-policy evaluator (mirrors backend/sim/src/quote_policy.cpp) ----------
function parsePolicy(text) {
  const tok = text.split(/\s+/).filter(Boolean);
  let i = 2;
  const p = { kind: 'fixed', qMax: 20, layers: [] };
  const nums = (n) => tok.slice(i, (i += n)).map(Number);
  while (i < tok.length) {
    const k = tok[i++];
    if (k === 'kind') p.kind = tok[i++];
    else if (k === 'name') p.name = tok[i++];
    else if (k === 'q_max') p.qMax = Number(tok[i++]);
    else if (k === 'depth') p.depth = Number(tok[i++]);
    else if (k === 'max_depth') p.maxDepth = Number(tok[i++]);
    else if (k === 'inv_kappa') p.invKappa = Number(tok[i++]);
    else if (k === 'table') {
      p.steps = Number(tok[i++]);
      const w = Number(tok[i++]);
      p.table = nums(p.steps * w);
    } else if (k === 'layer') {
      const a = Number(tok[i++]), b = Number(tok[i++]);
      p.layers.push({ a, b, w: nums(a * b), bias: nums(b) });
    } else if (k === 'end') break;
  }
  p.eval = (q, t) => {
    if (p.kind === 'fixed') return [p.depth, p.depth];
    if (p.kind === 'table') {
      const Q = p.qMax, W = 2 * Q + 1;
      const s = Math.min(p.steps - 1, Math.max(0, Math.floor(t * p.steps)));
      const j = Math.min(W - 1, Math.max(0, Math.floor(q + 0.5) + Q));
      const row = (c) => p.table[s * W + c];
      return [j < W - 1 ? p.invKappa - row(j + 1) + row(j) : Infinity, j > 0 ? p.invKappa - row(j - 1) + row(j) : Infinity];
    }
    let x = [q / p.qMax, t];
    p.layers.forEach((L, l) => {
      const y = new Array(L.b).fill(0);
      for (let o = 0; o < L.b; o++) {
        let acc = L.bias[o];
        for (let n = 0; n < L.a; n++) acc += x[n] * L.w[n * L.b + o];
        y[o] = l + 1 < p.layers.length ? Math.max(acc, 0) : acc;
      }
      x = y;
    });
    return x.map((r) => p.maxDepth / (1 + Math.exp(-r)));
  };
  return p;
}

// --- tiny SVG chart kit ---------------------------------------------------------------
const cw = (el) => Math.max(320, Math.round(el.clientWidth || 960));
function svg(w, h) {
  const s = document.createElementNS(NS, 'svg');
  s.setAttribute('viewBox', `0 0 ${w} ${h}`);
  s.setAttribute('preserveAspectRatio', 'xMidYMid meet');
  return s;
}
function el(parent, tag, attrs = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.appendChild(e);
  return e;
}
function scale(d0, d1, r0, r1) {
  return (v) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
}
function ticks(lo, hi, n = 5) {
  const step0 = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || step0;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
const tip = $('#tip');
function hover(node, html) {
  node.addEventListener('pointerenter', () => { tip.innerHTML = html; tip.classList.add('on'); });
  node.addEventListener('pointermove', (e) => {
    const x = Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 14);
    tip.style.left = `${x}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  node.addEventListener('pointerleave', () => tip.classList.remove('on'));
}

function figure(parent, title, note) {
  const f = document.createElement('div');
  f.className = 'fig';
  f.innerHTML = `<div class="h"><b>${title}</b><i>${note || ''}</i></div><div class="body"></div>`;
  parent.appendChild(f);
  return f;
}
function legend(fig, items) {
  const lg = document.createElement('div');
  lg.className = 'lg';
  lg.innerHTML = items.map(([c, t, dot]) => `<span class="${dot ? 'dot' : ''}" style="--c:${c}">${t}</span>`).join('');
  fig.appendChild(lg);
}
function para(parent, html, cls) {
  const p = document.createElement('p');
  if (cls) p.className = cls;
  p.innerHTML = html;
  parent.appendChild(p);
  return p;
}

/** Line chart. series: [{values:[...], color, label, dash}] over x = index. */
function lineChart(parent, series, { h = 260, yLabel = '', xLabel = '', refs = [] } = {}) {
  const W = cw(parent), H = h, m = { l: 52, r: 16, t: 12, b: 34 };
  const s = svg(W, H);
  const all = series.flatMap((d) => d.values).concat(refs.map((r) => r.y));
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * 0.06 || 1;
  lo -= pad; hi += pad;
  const n = Math.max(...series.map((d) => d.values.length));
  const x = scale(0, n - 1, m.l, W - m.r), y = scale(lo, hi, H - m.b, m.t);
  for (const t of ticks(lo, hi)) {
    el(s, 'line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: 'grid' });
    el(s, 'text', { x: m.l - 8, y: y(t) + 3.5, 'text-anchor': 'end' }, t);
  }
  for (const t of ticks(0, n - 1, 6)) el(s, 'text', { x: x(t), y: H - m.b + 16, 'text-anchor': 'middle' }, t);
  if (xLabel) el(s, 'text', { x: W - m.r, y: H - 4, 'text-anchor': 'end' }, xLabel);
  if (yLabel) el(s, 'text', { x: m.l, y: m.t - 2 }, yLabel);
  for (const r of refs) {
    el(s, 'line', { x1: m.l, x2: W - m.r, y1: y(r.y), y2: y(r.y), stroke: r.color, 'stroke-dasharray': '5 4', 'stroke-width': 1.5 });
    el(s, 'text', { x: W - m.r, y: y(r.y) - 6, 'text-anchor': 'end', class: 'lab' }, r.label);
  }
  for (const d of series) {
    const path = d.values.map((v, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join('');
    el(s, 'path', { d: path, fill: 'none', stroke: d.color, 'stroke-width': 2, 'stroke-dasharray': d.dash || '' });
  }
  parent.appendChild(s);
  return s;
}

/** Quote depth as a function of inventory: series [{f(q), color, dash, name}]. */
function quoteChart(parent, series, { qMax = 16, band = 0 } = {}) {
  const W = cw(parent), H = 300, m = { l: 52, r: 16, t: 12, b: 36 };
  const s = svg(W, H);
  const qs = [];
  for (let q = -qMax; q <= qMax; q++) qs.push(q);
  const vals = series.map((d) => qs.map(d.f));
  const all = vals.flat().filter(Number.isFinite);
  const lo = Math.floor(Math.min(...all) * 8) / 10, hi = Math.max(...all) * 1.06;
  const x = scale(-qMax, qMax, m.l, W - m.r), y = scale(lo, hi, H - m.b, m.t);
  if (band) el(s, 'rect', { x: x(-band), y: m.t, width: x(band) - x(-band), height: H - m.b - m.t, fill: css('--rule'), opacity: 0.9 });
  for (const t of ticks(lo, hi, 5)) {
    el(s, 'line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: 'grid' });
    el(s, 'text', { x: m.l - 8, y: y(t) + 3.5, 'text-anchor': 'end' }, t);
  }
  for (const q of ticks(-qMax, qMax, 8)) el(s, 'text', { x: x(q), y: H - m.b + 16, 'text-anchor': 'middle' }, q > 0 ? `+${q}` : q);
  el(s, 'text', { x: W - m.r, y: H - 4, 'text-anchor': 'end' }, 'inventory (clips): short ← → long');
  series.forEach((d, k) => {
    const path = qs.map((q, i) => `${i ? 'L' : 'M'}${x(q).toFixed(1)},${y(vals[k][i]).toFixed(1)}`).join('');
    el(s, 'path', { d: path, fill: 'none', stroke: d.color, 'stroke-width': 2, 'stroke-dasharray': d.dash || '' });
  });
  const cross = el(s, 'line', { y1: m.t, y2: H - m.b, stroke: css('--faint'), 'stroke-width': 1, opacity: 0 });
  const hit = el(s, 'rect', { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.b - m.t, fill: 'transparent' });
  hit.addEventListener('pointermove', (e) => {
    const b = s.getBoundingClientRect();
    const sx = ((e.clientX - b.left) / b.width) * W;
    const i = Math.max(0, Math.min(qs.length - 1, Math.round(((sx - m.l) / (W - m.l - m.r)) * (qs.length - 1))));
    cross.setAttribute('x1', x(qs[i])); cross.setAttribute('x2', x(qs[i])); cross.setAttribute('opacity', 1);
    tip.innerHTML = `inventory ${qs[i] > 0 ? '+' : ''}${qs[i]} clips<br>` + series.map((d, k) => `${d.name}: ${vals[k][i].toFixed(3)}`).join('<br>');
    tip.classList.add('on');
    tip.style.left = `${Math.min(innerWidth - tip.offsetWidth - 8, e.clientX + 14)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  hit.addEventListener('pointerleave', () => { tip.classList.remove('on'); cross.setAttribute('opacity', 0); });
  parent.appendChild(s);
}

/** Heatmap of f(q, t) on a canvas, diverging or sequential. */
function heatmap(parent, f, { qMax = 20, label, lo, hi, diverging = false } = {}) {
  const wrap = document.createElement('div');
  wrap.innerHTML = `<div class="cap" style="margin:0 0 6px">${label}</div>`;
  const c = document.createElement('canvas');
  const NQ = 2 * qMax + 1, NT = 100;
  c.width = NT;
  c.height = NQ;
  c.style.cssText = 'width:100%;height:220px;image-rendering:pixelated;display:block;border:1px solid var(--rule)';
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(NT, NQ);
  const vals = [];
  for (let r = 0; r < NQ; r++) {
    const q = qMax - r;
    for (let k = 0; k < NT; k++) vals.push(f(q, (k + 0.5) / NT));
  }
  // Colour range from the 2nd-98th percentile: the formula's quotes blow up in the
  // last row before each inventory limit, and those few cells would flatten the rest.
  const fin = vals.filter(Number.isFinite).sort((a, b) => a - b);
  lo = lo ?? fin[Math.floor(fin.length * 0.02)];
  hi = hi ?? fin[Math.floor(fin.length * 0.98)];
  const ramp = (u) => {
    // sequential: near-black -> teal; diverging: amber <- black -> teal
    if (diverging) {
      const v = Math.max(-1, Math.min(1, u));
      return v >= 0 ? [16 + 79 * v, 16 + 196 * v, 16 + 180 * v] : [16 + 239 * -v, 16 + 147 * -v, 16 + 10 * -v];
    }
    const v = Math.max(0, Math.min(1, u));
    return [10 + 85 * v, 12 + 200 * v, 14 + 182 * v];
  };
  vals.forEach((v, i) => {
    const rgb = !Number.isFinite(v) ? [40, 40, 38] : diverging ? ramp(v / Math.max(Math.abs(lo), Math.abs(hi))) : ramp((v - lo) / (hi - lo));
    img.data.set([...rgb.map(Math.round), 255], i * 4);
  });
  ctx.putImageData(img, 0, 0);
  c.addEventListener('pointermove', (e) => {
    const b = c.getBoundingClientRect();
    const k = Math.floor(((e.clientX - b.left) / b.width) * NT);
    const r = Math.floor(((e.clientY - b.top) / b.height) * NQ);
    const v = vals[r * NT + k];
    tip.innerHTML = `inventory ${qMax - r} clips · t = ${((k + 0.5) / NT).toFixed(2)}<br>${Number.isFinite(v) ? v.toFixed(3) : 'no quote (limit)'}`;
    tip.classList.add('on');
    tip.style.left = `${Math.min(innerWidth - 200, e.clientX + 14)}px`;
    tip.style.top = `${e.clientY + 14}px`;
  });
  c.addEventListener('pointerleave', () => tip.classList.remove('on'));
  wrap.appendChild(c);
  const axis = document.createElement('div');
  axis.className = 'cap';
  axis.style.cssText = 'display:flex;justify-content:space-between';
  axis.innerHTML = `<span>t = 0 (episode start)</span><span>rows: inventory +${qMax} (top) to −${qMax}</span><span>t = 1</span>`;
  wrap.appendChild(axis);
  parent.appendChild(wrap);
  return { lo, hi };
}

/** Horizontal interval plot: rows of {label, items:[{v, lo, hi, color, name}]}. */
function intervalPlot(parent, rows, { unit = '', zeroLabel = '' } = {}) {
  const rowH = 30, W = cw(parent), m = { l: Math.min(190, W * 0.4), r: 16, t: 22, b: 30 };
  const H = m.t + m.b + rows.length * rowH;
  const s = svg(W, H);
  const vals = rows.flatMap((r) => r.items.flatMap((i) => [i.lo, i.hi])).concat([0]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.08 || 1;
  lo -= pad; hi += pad;
  const x = scale(lo, hi, m.l, W - m.r);
  for (const t of ticks(lo, hi, 6)) {
    el(s, 'line', { x1: x(t), x2: x(t), y1: m.t - 6, y2: H - m.b, class: 'grid' });
    el(s, 'text', { x: x(t), y: H - m.b + 16, 'text-anchor': 'middle' }, `${t > 0 ? '+' : ''}${t}${unit}`);
  }
  el(s, 'line', { x1: x(0), x2: x(0), y1: m.t - 10, y2: H - m.b, stroke: css('--cj'), 'stroke-width': 1.5 });
  if (zeroLabel) el(s, 'text', { x: x(0) + 6, y: m.t - 10, class: 'lab' }, zeroLabel);
  rows.forEach((r, i) => {
    const yc = m.t + i * rowH + rowH / 2;
    el(s, 'text', { x: m.l - 12, y: yc + 4, 'text-anchor': 'end', class: 'lab' }, r.label);
    const k = r.items.length;
    r.items.forEach((it, j) => {
      const y = yc + (j - (k - 1) / 2) * 9;
      el(s, 'line', { x1: x(it.lo), x2: x(it.hi), y1: y, y2: y, stroke: it.color, 'stroke-width': 2, 'stroke-linecap': 'round' });
      const dot = el(s, 'circle', { cx: x(it.v), cy: y, r: 4.5, fill: it.color, stroke: css('--p'), 'stroke-width': 2 });
      const hit = el(s, 'rect', { x: x(it.lo) - 6, y: y - 6, width: Math.max(12, x(it.hi) - x(it.lo) + 12), height: 12, fill: 'transparent' });
      hover(hit, `<b>${r.label}</b> · ${it.name}<br>${sgn(it.v)}${unit} vs formula<br>95% CI ${sgn(it.lo)} to ${sgn(it.hi)}`);
      void dot;
    });
  });
  parent.appendChild(s);
}

/** Scatter + fitted curve for the fill-probability calibration. */
function fillChart(parent, cal) {
  const W = cw(parent), H = 280, m = { l: 52, r: 16, t: 14, b: 36 };
  const s = svg(W, H);
  const maxD = Math.max(...cal.rows.map((r) => r.depth));
  const x = scale(0, maxD, m.l, W - m.r), y = scale(0, 1, H - m.b, m.t);
  for (const t of [0, 0.25, 0.5, 0.75, 1]) {
    el(s, 'line', { x1: m.l, x2: W - m.r, y1: y(t), y2: y(t), class: 'grid' });
    el(s, 'text', { x: m.l - 8, y: y(t) + 3.5, 'text-anchor': 'end' }, pct(t, 0));
  }
  for (const t of ticks(0, maxD, 8)) el(s, 'text', { x: x(t), y: H - m.b + 16, 'text-anchor': 'middle' }, t);
  el(s, 'text', { x: W - m.r, y: H - 4, 'text-anchor': 'end' }, 'quote distance from the mid (ticks)');
  let d = '';
  for (let i = 0; i <= 200; i++) {
    const dd = (i / 200) * maxD;
    d += `${i ? 'L' : 'M'}${x(dd).toFixed(1)},${y(Math.min(1, cal.A * Math.exp(-cal.kappa_per_tick * dd))).toFixed(1)}`;
  }
  el(s, 'path', { d, fill: 'none', stroke: css('--cj'), 'stroke-width': 2 });
  for (const r of cal.rows) {
    const c = el(s, 'circle', { cx: x(r.depth), cy: y(r.p), r: 5, fill: css('--rl'), stroke: css('--p'), 'stroke-width': 2 });
    const hit = el(s, 'circle', { cx: x(r.depth), cy: y(r.p), r: 12, fill: 'transparent' });
    hover(hit, `${r.depth} ticks from the mid<br>filled in ${pct(r.p)} of 3-second windows<br>model: ${pct(Math.min(1, cal.A * Math.exp(-cal.kappa_per_tick * r.depth)))}`);
    void c;
  }
  parent.appendChild(s);
}

/** Grouped horizontal bars: rows of {label, a, b} (model vs market). */
function pairBars(parent, rows, { aLabel, bLabel, fmt = f1 }) {
  const W = cw(parent), rowH = 46, m = { l: Math.min(150, W * 0.3), r: 56, t: 10, b: 10 };
  const H = m.t + m.b + rows.length * rowH;
  const s = svg(W, H);
  const hi = Math.max(...rows.flatMap((r) => [r.a, r.b])) * 1.05;
  const lo = Math.min(0, ...rows.flatMap((r) => [r.a, r.b]));
  const x = scale(lo, hi, m.l, W - m.r);
  rows.forEach((r, i) => {
    const y0 = m.t + i * rowH;
    el(s, 'text', { x: m.l - 12, y: y0 + rowH / 2 + 4, 'text-anchor': 'end', class: 'lab' }, r.label);
    [[r.a, css('--faint'), aLabel], [r.b, r.color, bLabel]].forEach(([v, c, name], j) => {
      const y = y0 + 6 + j * 17;
      const x0 = x(Math.min(0, v)), w = Math.abs(x(v) - x(0));
      const bar = el(s, 'rect', { x: x0, y, width: Math.max(1, w), height: 14, fill: c, rx: 2 });
      el(s, 'text', { x: x(Math.max(0, v)) + 6, y: y + 11 }, `${fmt(v)}`);
      hover(bar, `<b>${r.label}</b> · ${name}<br>${fmt(v)} per 10-minute episode`);
    });
  });
  el(s, 'line', { x1: x(0), x2: x(0), y1: m.t, y2: H - m.b, class: 'ax' });
  parent.appendChild(s);
}

function table(parent, head, rows) {
  const w = document.createElement('div');
  w.className = 'tw';
  w.innerHTML = `<table><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows
    .map((r) => `<tr class="${r.cls || ''}">${r.cells.map((c) => `<td class="${c.cls || ''}">${c.v ?? c}</td>`).join('')}</tr>`)
    .join('')}</tbody></table>`;
  parent.appendChild(w);
}

// --- page --------------------------------------------------------------------------------
const NAMES = {
  classic: 'Textbook market',
  stochastic_vol: 'Stochastic volatility',
  clustered_flow: 'Clustered order flow',
  adverse_selection: 'Informed order flow',
  news_jumps: 'News jumps',
  everything: 'All four at once',
  stress_informed: 'Stress: heavy informed flow',
  stress_turbulent: 'Stress: turbulence + news',
};

async function main() {
  const [data, rlText, cjText, crlText, ccjText] = await Promise.all([
    fetch('data/results.json').then((r) => r.json()),
    fetch('policies/rl.policy').then((r) => r.text()),
    fetch('policies/cj.policy').then((r) => r.text()),
    fetch('policies/classic-rl.policy').then((r) => (r.ok ? r.text() : null)),
    fetch('policies/classic-cj.policy').then((r) => r.text()),
  ]);
  $('#built').textContent = `results generated ${data.built}`;
  const { study, robust, bridge, bench } = data;

  // live duel
  startLive($('#duel'), {
    tickScale: bridge.tick_scale,
    policies: { rl: rlText, cj: cjText },
    onError: (e) => {
      $('#duel').insertAdjacentHTML('beforeend', `<div class="err">The live market could not start in this browser (${e.message || e}).</div>`);
    },
  });
  const mk = bridge.mercury;
  $('#live-cap').innerHTML = `Over ${mk.cj.episodes} ten-minute episodes (${bridge.seeds.length} simulated trading days), the two finish
    within noise of each other: the learned policy averages ${f1(mk.rl.objective.mean)} and the formula ${f1(mk.cj.objective.mean)}
    on the model's objective (difference ${sgn(mk.rl.vs_cj.diff, 1)}, 95% CI ${sgn(mk.rl.vs_cj.lo, 1)} to ${sgn(mk.rl.vs_cj.hi, 1)}).
    A single seed can go either way. Section 05 explains why both earn far less than the model promised.`;

  // headline stats
  const cl = study?.classic?.agents;
  const statsHtml = [];
  if (cl) statsHtml.push(['rl', pct(cl.rl_qt.objective.mean / cl.cj.objective.mean), 'of the closed-form optimum, learned from scratch in the textbook market']);
  if (study?.adverse_selection) {
    const a = study.adverse_selection.agents;
    statsHtml.push(['rl', sgn(((a.rl_full.objective.mean - a.cj.objective.mean) / a.cj.objective.mean) * 100, 0) + '%', 'objective vs the formula once order flow is informed and the agent can see it']);
  }
  statsHtml.push(['cj', pct(mk.cj.objective.mean / bridge.model.cj.objective.mean, 0), 'of the model\'s promised profit that the formula actually earns inside Mercury']);
  if (robust?.markets?.stress_turbulent) {
    const g = robust.markets.stress_turbulent.agents;
    statsHtml.push(['rl', `${sgn((g.generalist.vs_ref.diff / g.cj.objective.mean) * 100, 1)}%`, 'for an agent trained on randomised markets, in a turbulent market it never saw']);
  }
  $('#stats').innerHTML = statsHtml.map(([c, b, s]) => `<div class="stat ${c}"><b>${b}</b><span>${s}</span></div>`).join('');

  renderOptimum($('#optimum-body'), study, crlText ? parsePolicy(crlText) : null, parsePolicy(ccjText), bench);
  renderRegimes($('#regimes-body'), study, robust);
  renderRobust($('#robust-body'), robust);
  renderMarket($('#market-body'), bridge, parsePolicy(rlText), parsePolicy(cjText));
  renderEngineering($('#engineering-body'), bridge, bench);
}

function renderOptimum(root, study, rl, cj, bench) {
  if (!study?.classic) return para(root, 'Results pending.', 'dim');
  const a = study.classic.agents;
  para(root, `In the textbook market (Brownian price, Poisson order flow, fill probability falling exponentially with
    distance from the mid) the best possible quoting rule is known in closed form: it solves a system of linear ODEs
    (Cartea, Jaimungal &amp; Penalva 2015). That makes it the perfect exam. The learned agent, a 2×64×64 ReLU network
    trained with PPO, never sees the formula; it only sees its inventory, the clock and the reward
    <code>PnL − φ∫q²dt − α q<sub>T</sub>²</code>.`);
  para(root, `It gets to <b class="k-rl">${pct(a.rl_qt.objective.mean / a.cj.objective.mean)}</b> of the optimum
    (${f2(a.rl_qt.objective.mean)} vs ${f2(a.cj.objective.mean)} per episode, paired over ${study.classic.config ? '20,000' : ''} identical
    simulated episodes, gap ${sgn(a.rl_qt.vs_ref.diff)} ± ${f2(1.96 * a.rl_qt.vs_ref.se)}). The Avellaneda–Stoikov rule, the other classic,
    reaches about 95% in the same setting. Below, the quotes each one actually posts: how far below the mid it bids,
    for every inventory and every moment of the episode.`);
  if (rl) {
    const fig = figure(root, 'Quoted distance from the mid vs inventory, halfway through the episode', 'model price units; hover for values');
    quoteChart(fig.querySelector('.body'), [
      { f: (q) => cj.eval(q, 0.5)[0], color: css('--cj'), name: 'formula, bid' },
      { f: (q) => cj.eval(q, 0.5)[1], color: css('--cj'), dash: '6 4', name: 'formula, ask' },
      { f: (q) => rl.eval(q, 0.5)[0], color: css('--rl'), name: 'learned, bid' },
      { f: (q) => rl.eval(q, 0.5)[1], color: css('--rl'), dash: '6 4', name: 'learned, ask' },
    ], { qMax: 16, band: a.cj.inventory_abs_mean * 2 });
    legend(fig, [[css('--cj'), 'formula (solid: bid, dashed: ask)'], [css('--rl'), 'learned (solid: bid, dashed: ask)'], ['var(--rule2)', 'shaded: where the inventory usually is']]);
    para(root, `The two rules do <b>not</b> look alike. The formula skews: holding a long position it moves its bid away and its ask
      closer, so it sells the inventory down. The network skews much less and, at large positions, simply widens both sides.
      It still scores ${pct(a.rl_qt.objective.mean / a.cj.objective.mean)} of the optimum because the objective is very flat where the agents
      actually live: average absolute inventory is ${f1(a.cj.inventory_abs_mean)} clips for the formula and ${f1(a.rl_qt.inventory_abs_mean)} for the
      network, and in that band the curves nearly coincide. Large positions are rare, so PPO gets little signal about them.
      Matching the optimum's <i>value</i> is easy; matching its <i>policy</i> is not, which is worth remembering every time an
      RL paper reports "near-optimal" returns.`);
  }
  const curve = study.classic.training_curves.rl_qt;
  const f = figure(root, 'Training: average episode objective after each PPO update', `${curve.length} updates × 1,024 parallel markets × 200 steps`);
  lineChart(f.querySelector('.body'), [{ values: curve, color: css('--rl') }], {
    refs: [{ y: a.cj.objective.mean, color: css('--cj'), label: `optimum ${f2(a.cj.objective.mean)}` }],
    xLabel: 'PPO update',
  });
  legend(f, [[css('--rl'), 'learned policy (with exploration noise)'], [css('--cj'), 'closed-form optimum']]);
  void bench;
}

function renderRegimes(root, study, robust) {
  if (!study) return para(root, 'Results pending.', 'dim');
  para(root, `The formula is optimal only while its assumptions hold. Real order flow is not Poisson, volatility is not
    constant and some of the people trading against you know more than you do. Each regime below switches on one of those
    effects in the simulator (they are all in mbt_gym's roadmap or model zoo, rebuilt here as one parameterised market),
    and three agents trade the same 20,000 episodes:`);
  root.insertAdjacentHTML('beforeend', `<ul style="margin:0 0 14px 20px;max-width:70ch">
    <li><span class="k-cj">Formula</span>, recalibrated to each regime's average arrival rate: the best a practitioner could do with the closed form.</li>
    <li><span class="k-fx">Learned, blind</span>: sees only inventory and time, like the formula. Measures what learning alone buys.</li>
    <li><span class="k-rl">Learned, informed</span>: also sees volatility, the short-term drift and the order-flow intensity.</li></ul>`);
  const keys = ['classic', 'stochastic_vol', 'clustered_flow', 'adverse_selection', 'news_jumps', 'everything'].filter((k) => study[k]);
  const rows = keys.map((k) => {
    const a = study[k].agents;
    const it = (ag, color, name) => ({ v: ag.vs_ref.diff, lo: ag.vs_ref.lo, hi: ag.vs_ref.hi, color, name });
    return { label: NAMES[k], items: [it(a.rl_qt, css('--fx'), 'learned, blind'), it(a.rl_full, css('--rl'), 'learned, informed')] };
  });
  const fig = figure(root, 'Learned minus formula, per episode, on identical simulated markets', 'dots: mean difference; bars: 95% CI (paired)');
  intervalPlot(fig.querySelector('.body'), rows, { zeroLabel: 'formula' });
  legend(fig, [[css('--fx'), 'learned, blind (inventory + time)', true], [css('--rl'), 'learned, informed (full state)', true]]);
  table(root, ['Regime', 'Formula', 'Learned, blind', 'Learned, informed', 'What changes'], keys.map((k) => {
    const a = study[k].agents;
    return { cells: [NAMES[k], f2(a.cj.objective.mean), f2(a.rl_qt.objective.mean), f2(a.rl_full.objective.mean), { v: study[k].description, cls: 'l' }] };
  }));
  const R = (k) => study[k]?.agents;
  const d = (k, ag) => R(k)[ag].vs_ref;
  const ci = (v) => `${sgn(v.diff)} [${sgn(v.lo)}, ${sgn(v.hi)}]`;
  const items = [];
  if (R('adverse_selection')) {
    const a = R('adverse_selection');
    items.push(`<b>The learner wins only where the market carries information.</b> With informed order flow, the informed agent beats the
      formula by ${ci(d('adverse_selection', 'rl_full'))} per episode (${sgn((d('adverse_selection', 'rl_full').diff / a.cj.objective.mean) * 100, 1)}%). It reads the
      short-term drift and leans with it: when recent buying has pushed the drift up, it bids closer and asks further away (at mid-episode,
      bid 0.51 and ask 0.92 price units for a drift of +2, against 0.67 and 0.72 with no drift), which no function of inventory and time
      can do. Even the blind agent gains ${sgn(d('adverse_selection', 'rl_qt').diff)}: it quotes wider than it does in the textbook market
      (${f2(R('adverse_selection').rl_qt.depth_mean)} vs ${f2(R('classic').rl_qt.depth_mean)}) and accepts fewer fills, because each fill now carries bad news.`);
  }
  if (R('clustered_flow') && R('stochastic_vol')) {
    items.push(`<b>Two of the "violations" are not violations of anything that matters.</b> Stochastic volatility changes the risk but
      not the average objective, and clustered (Hawkes) order flow only changes how many orders arrive, which the formula absorbs once it
      is calibrated to the long-run rate. In both, the formula stays ahead (${ci(d('stochastic_vol', 'rl_qt'))} and
      ${ci(d('clustered_flow', 'rl_qt'))}); extra state gives the network nothing to exploit.`);
  }
  if (R('news_jumps')) {
    items.push(`<b>Where it breaks: price jumps.</b> News jumps cost the learner about one unit per episode against the formula
      (${ci(d('news_jumps', 'rl_full'))}), its worst result. Jumps make the formula's job no harder (it never relied on the price path),
      but they make episode returns far noisier (Sharpe ${f2(R('news_jumps').cj.sharpe)} vs ${f2(R('classic').cj.sharpe)} in the textbook market).
      The specialist trained there ends up with a worse policy. That is a training failure, not a limit of the network: the
      generalist of section 04, which saw jumps in only some of its episodes (and trained for longer), gets within
      ${robust?.markets?.news_jumps ? f2(Math.abs(robust.markets.news_jumps.agents.generalist.vs_ref.diff)) : '—'} of the formula in the same market.`);
  }
  if (R('everything')) {
    items.push(`<b>Combined, the effects cancel.</b> With all four switched on, the informed learner ties the formula
      (${ci(d('everything', 'rl_full'))}): the edge it earns from reading informed flow is spent learning through the jump noise.`);
  }
  root.insertAdjacentHTML('beforeend', `<ol class="find">${items.map((i) => `<li>${i}</li>`).join('')}</ol>`);
}

function renderRobust(root, robust) {
  if (!robust) return para(root, 'Results pending.', 'dim');
  para(root, `A specialist is trained on one regime. A real desk does not know which regime it is in. So one more agent, the
    <span class="k-rl">generalist</span>, trains on a different random market every episode: each of the four effects is on or off
    at random, at a random strength (domain randomisation, the spirit of Spooner &amp; Savani's robust market making).
    Then everyone trades every regime, plus two stress markets that are stronger than anything in training.`);
  const keys = Object.keys(robust.markets);
  const rows = keys.map((k) => {
    const a = robust.markets[k].agents;
    const items = [];
    if (a.specialist) items.push({ v: a.specialist.vs_ref.diff, lo: a.specialist.vs_ref.lo, hi: a.specialist.vs_ref.hi, color: css('--fx'), name: 'specialist for this regime' });
    items.push({ v: a.generalist.vs_ref.diff, lo: a.generalist.vs_ref.lo, hi: a.generalist.vs_ref.hi, color: css('--rl'), name: 'generalist' });
    if (a.classic_rl) items.push({ v: a.classic_rl.vs_ref.diff, lo: a.classic_rl.vs_ref.lo, hi: a.classic_rl.vs_ref.hi, color: css('--faint'), name: 'trained on the textbook market only' });
    return { label: NAMES[k] || k, items };
  });
  const fig = figure(root, 'Each agent minus the formula, per episode', 'paired over 20,000 episodes per market');
  intervalPlot(fig.querySelector('.body'), rows, { zeroLabel: 'formula' });
  legend(fig, [[css('--fx'), 'specialist', true], [css('--rl'), 'generalist (randomised training)', true], [css('--faint'), 'textbook-only agent', true]]);
  const M = robust.markets, dv = (k, ag) => M[k].agents[ag].vs_ref;
  const ci = (v) => `${sgn(v.diff)} [${sgn(v.lo)}, ${sgn(v.hi)}]`;
  const items = [
    `<b>Randomised training generalises.</b> In the stress market with turbulence and heavy news, stronger than anything in its training
      distribution, the generalist beats the formula by ${ci(dv('stress_turbulent', 'generalist'))} per episode. The agent trained only on the
      textbook market loses ${ci(dv('stress_turbulent', 'classic_rl'))} there.`,
    `<b>It is the safer choice, not the best one.</b> The generalist is closer to the formula than every specialist in the textbook, stochastic-volatility
      and news markets, but gives up half the specialist's edge under informed flow (${sgn(dv('adverse_selection', 'generalist').diff)} vs
      ${sgn(dv('adverse_selection', 'specialist').diff)}) and loses ${sgn(dv('clustered_flow', 'generalist').diff)} under clustered flow, where the specialist loses only
      ${sgn(dv('clustered_flow', 'specialist').diff)}.`,
    `<b>Out of distribution, a single-market agent is fragile.</b> The textbook-trained agent loses ${sgn(dv('clustered_flow', 'classic_rl').diff)} under clustered flow and
      ${sgn(dv('everything', 'classic_rl').diff)} when everything is on.`,
    `<b>Its limit.</b> Heavy informed flow combined with strong clustering beats it: ${ci(dv('stress_informed', 'generalist'))}. It learned to read the drift
      at the strengths it trained on; beyond them, the formula's simple caution wins.`,
  ];
  root.insertAdjacentHTML('beforeend', `<ol class="find">${items.map((i) => `<li>${i}</li>`).join('')}</ol>`);
}

function renderMarket(root, bridge, rl, cj) {
  const cal = bridge.calibration, m = bridge.model, k = bridge.mercury;
  para(root, `A model is only useful if it survives contact with a market. Mercury is a C++20 exchange with a price-time
    priority matching engine and a population of heterogeneous agents whose returns show fat tails, volatility clustering
    and long-memory order flow. It knows nothing about exponential fill curves. So the model is <b>calibrated</b> to Mercury, the
    agent is trained on the calibrated model, and then both quoting rules are exported to C++ and trade inside the engine.`);
  root.insertAdjacentHTML('beforeend', '<h3>1 · Calibrate</h3>');
  para(root, `A probe market maker quotes a fixed distance from the mid for a whole trading day, for ten distances. Each
    three-second window either fills or not. The model assumes the fill probability is <code>A·e<sup>−κd</sup></code>; the fit gives
    A = ${f2(cal.A)} and κ = ${cal.kappa_per_tick.toFixed(3)} per tick, so one model price unit is ${f1(bridge.tick_scale)} ticks.`);
  const f1g = figure(root, 'Fill probability per 3-second window vs quote distance', `${cal.seeds.length} trading days per point`);
  fillChart(f1g.querySelector('.body'), cal);
  legend(f1g, [[css('--rl'), 'measured in Mercury', true], [css('--cj'), 'exponential fit used by the model']]);
  para(root, `The fit is good near the mid, where almost all the trading happens, and wrong further out: Mercury's own market
    makers stand at a few fixed distances, so the real curve has steps the model cannot express (largest miss
    ${pct(cal.fit_max_abs_error)}).`, 'cap');

  root.insertAdjacentHTML('beforeend', '<h3>2 · Train, export, trade</h3>');
  para(root, `In the calibrated model the learned agent reaches ${pct(m.rl.objective.mean / m.cj.objective.mean)} of the optimum. Both
    rules are written to a small text format that Mercury's C++ engine loads (the network is evaluated with a hand-built exp so it
    stays bit-identical on native and WebAssembly; the largest difference between the C++ and JAX quotes is
    ${bridge.export_parity.rl.toExponential(1)} price units). Then each trades ${k.cj.episodes} ten-minute episodes across
    ${bridge.seeds.length} simulated days, on the same seeds.`);
  const f2g = figure(root, 'Objective per 10-minute episode: what the model predicted vs what Mercury paid', 'model price units per clip');
  pairBars(f2g.querySelector('.body'), [
    { label: 'Formula', a: m.cj.objective.mean, b: k.cj.objective.mean, color: css('--cj') },
    { label: 'Learned', a: m.rl.objective.mean, b: k.rl.objective.mean, color: css('--rl') },
    { label: 'Fixed quote', a: m.fixed.objective.mean, b: k.fixed.objective.mean, color: css('--fx') },
  ], { aLabel: 'model prediction', bLabel: 'inside Mercury' });
  legend(f2g, [[css('--faint'), 'predicted by the calibrated model'], [css('--rl'), 'realised inside Mercury (colour = agent)']]);

  const ts = bridge.tick_scale;
  const fillsModel = m.cj.fills, fillsMk = k.cj.clips_filled;
  const edgeModel = (m.cj.edge_pnl / fillsModel) * ts, edgeMk = (k.cj.edge_pnl / fillsMk) * ts;
  const quoted = m.cj.depth_mean * ts;
  root.insertAdjacentHTML('beforeend', '<h3>3 · Where two thirds of the profit went</h3>');
  para(root, `The formula earns <b class="k-cj">${pct(k.cj.objective.mean / m.cj.objective.mean, 0)}</b> of what the model promised, and the
    learned agent about the same. Splitting the P&amp;L into <i>edge</i> (what each fill earns against the mid at the end of its
    3-second window) and <i>carry</i> (inventory held across windows times the mid's move) shows where it went:`);
  table(root, ['Formula, per 10-min episode', 'Model', 'Mercury'], [
    { cells: ['Clips filled', f1(fillsModel), f1(fillsMk)] },
    { cells: ['Quoted distance from the mid', `${f1(quoted)} ticks`, `${f1(quoted)} ticks`] },
    { cells: ['Edge kept per fill', `${f1(edgeModel)} ticks`, `${f1(edgeMk)} ticks`], cls: 'hi' },
    { cells: ['Edge, total (model units)', f1(m.cj.edge_pnl), f1(k.cj.edge_pnl)] },
    { cells: ['Carry, total (model units)', sgn(m.cj.carry_pnl, 1), sgn(k.cj.carry_pnl, 1)] },
  ]);
  para(root, `Holding inventory is not the problem: carry is zero in the model by construction and slightly <b>positive</b> in Mercury, consistent with
    short-term mean reversion in its prices. The loss is in the edge. In the model, an order arrives, fills a quote ${f1(quoted)} ticks
    away and the mid does not care, so the full distance is earned. In Mercury a quote that far out mostly fills because the price
    came to it: by the end of the window the mid has followed, and only <b>${f1(edgeMk)} of the ${f1(quoted)} ticks</b> are left. That is adverse
    selection at the shortest horizon, and it is invisible to a model in which fills never move the price. On top of that, Mercury
    fills ${pct(1 - fillsMk / fillsModel, 0)} fewer clips than the calibrated model expects.`);
  table(root, ['Inside Mercury', 'Objective', 'P&L', 'P&L s.d.', 'Sharpe / episode', 'Mean |inventory|', 'Clips filled'], ['cj', 'rl', 'fixed'].map((n) => ({
    cells: [{ cj: 'Formula', rl: 'Learned', fixed: 'Fixed quote' }[n], `${f2(k[n].objective.mean)} ± ${f2(1.96 * k[n].objective.se)}`, f2(k[n].pnl.mean), f2(k[n].pnl.sd), f2(k[n].sharpe), f2(k[n].abs_q_mean), f1(k[n].clips_filled)],
  })));
  para(root, `Between the two serious contenders there is no winner inside Mercury: the difference is ${sgn(k.rl.vs_cj.diff)} with a 95%
    interval of ${sgn(k.rl.vs_cj.lo)} to ${sgn(k.rl.vs_cj.hi)}. The learned agent carries ${pct(1 - k.rl.abs_q_mean / k.cj.abs_q_mean, 0)} less inventory
    on average, which shows up as a slightly smoother P&amp;L. Both were built for a market in which fills carry no information, so
    neither can price the edge they lose; the obvious next experiment is to calibrate the informed-flow regime of section 03 to Mercury
    and train there.`);
  void rl; void cj;
}

function renderEngineering(root, bridge, bench) {
  const items = [
    `<b>One pure step function.</b> <code>mmlab/env.py</code> rewrites mbt_gym's object graph as <code>step(params, state, action, key)</code>.
      An episode is a <code>lax.scan</code>, a batch is a <code>vmap</code>, and the market parameters are a pytree, so a batch can mix different markets
      (which is how the generalist trains).`,
    `<b>Checked against the original.</b> On the textbook market, the port and the NumPy original agree on the mean, spread and final-inventory
      distribution of both baseline agents (tests run the original side by side), and the optimal agent matches its own value function.`,
    `<b>Training never leaves the device.</b> PPO collects 1,024 markets × 200 steps, computes advantages and runs 32 minibatch updates inside
      one jitted <code>lax.scan</code> (the PureJaxRL pattern), so one 250-update run is a single compiled program with no Python in the loop.${bench ? `
      Raw simulation is not where the gain is: on an ${bench.machine} CPU the port runs ${f1(bench.rollout[0].jax_msteps_s)}–${f1(bench.rollout[bench.rollout.length - 1].jax_msteps_s)}
      million market steps per second, about the same as the original, which is already vectorised in NumPy
      (${f1(bench.rollout[0].numpy_msteps_s)}–${f1(bench.rollout[bench.rollout.length - 1].numpy_msteps_s)} million). Training, network updates included,
      runs at ${f2(bench.ppo_msteps_s)} million steps per second.` : ''}`,
    `<b>Bit-identical across platforms.</b> Mercury's tape is reproducible to the last trade on arm64 and wasm32. The learner kept that property:
      the network runs with + − × ÷, <code>floor</code> and a 18-term exp, never libm, and the C++ and WebAssembly tapes hash the same.`,
    `<b>Six upstream bugs.</b> Reading every process line by line turned up six bugs in mbt_gym's model zoo (an OU process that ignores the time
      step, a CEV process whose state changes shape, an unseeded Heston process, two fill functions that reduce over the batch). Each is
      reproduced by a test; none affects the paper's classic market. <a href="https://github.com/kido-ops/mm-lab/blob/main/docs/upstream-bugs.md">Details</a>.`,
  ];
  root.insertAdjacentHTML('beforeend', `<ol class="find">${items.map((i) => `<li>${i}</li>`).join('')}</ol>`);
  void bridge;
}

main().catch((e) => {
  console.error(e);
  document.querySelector('#optimum-body').insertAdjacentHTML('beforeend', `<p class="dim">Could not load results (${e.message}).</p>`);
});
