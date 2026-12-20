// Live duel: three copies of the same Mercury market (same seed). In each one
// a single extra market maker quotes: the learned policy, the Cartea-Jaimungal
// formula, or the visitor's own rule. Everything else in the market is
// identical, and every shock is applied to all three at the same step, so the
// gap between the P&L lines is caused by the quoting rule alone (plus the
// market's reaction to it).
import createMercury from './engine/mercury.mjs';

const $ = (s, r = document) => r.querySelector(s);
const STEPS_PER_EPISODE = 6000;
const STEPS_PER_SECOND = 10;
const Q_MAX = 20; // clips
const BOOK_LEVELS = 14;

// The visitor's rule, written as a one-row value table so Mercury runs it like
// any other policy: h(q) = -c q^2 gives
//   bid = w + c (2q + 1),  ask = w + c (1 - 2q)
// i.e. a half-spread of w + c and a lean of 2c per clip of inventory.
function userPolicy(widthTicks, leanTicks, tickScale) {
  const c = leanTicks / 2 / tickScale;
  const w = Math.max(0.01, widthTicks / tickScale - c);
  const row = [];
  for (let q = -Q_MAX; q <= Q_MAX; q++) row.push(-c * q * q);
  return ['mercury-quote-policy 1', 'kind table', 'name you', `q_max ${Q_MAX}`, `inv_kappa ${w}`, `table 1 ${row.length}`, row.join(' '), 'end', ''].join('\n');
}

function readShare() {
  const m = location.hash.match(/duel=([A-Za-z0-9_-]+)/);
  if (!m) return null;
  try {
    const o = JSON.parse(atob(m[1].replace(/-/g, '+').replace(/_/g, '/')));
    const num = (v, lo, hi) => (Number.isFinite(v) ? Math.min(hi, Math.max(lo, v)) : undefined);
    const ok = (e) => Array.isArray(e) && Number.isInteger(e[0]) && e[0] >= 0 && typeof e[1] === 'string' &&
      (e[1] !== 'you' || (num(e[2], 2, 30) !== undefined && num(e[3], 0, 4) !== undefined));
    const x = Array.isArray(o.x) ? o.x.filter(ok).slice(0, 200).map((e) => (e[1] === 'you' ? [e[0], 'you', num(e[2], 2, 30), num(e[3], 0, 4)] : [e[0], e[1]])) : [];
    return { s: Math.round(num(o.s, 1, 1e6) ?? 7), w: num(o.w, 2, 30), l: num(o.l, 0, 4), t: o.t === 1, x: x.sort((a, b) => a[0] - b[0]) };
  } catch {
    return null;
  }
}

export async function startLive(root, { tickScale, policies, onError }) {
  let M;
  try {
    M = await createMercury();
  } catch (e) {
    onError?.(e);
    return;
  }
  // A shared link carries the seed, your rule and every shock with the step it
  // hit, so the same markets replay exactly (the engine is deterministic).
  const shared = readShare();
  const you = { width: shared?.w ?? 10, lean: shared?.l ?? 1 };
  let script = shared?.x ?? []; // [step, shock] to replay
  let log = []; // [step, shock] or [step, 'you', width, lean] applied this run
  let start = { w: you.width, l: you.lean }; // your rule when this run began
  const sides = [
    { key: 'rl', policy: () => (tunedOn ? policies.rlTuned : policies.rl), color: '--rl' },
    { key: 'cj', policy: () => (tunedOn ? policies.cjTuned : policies.cj), color: '--cj' },
    { key: 'you', policy: () => userPolicy(you.width, you.lean, tickScale), color: '--fx' },
  ];
  const canvas = $('canvas.race', root);
  const ctx = canvas.getContext('2d');
  const ladder = $('[data-book]', root);
  let tunedOn = Boolean(shared?.t && policies.rlTuned && policies.cjTuned);
  let seed = shared?.s ?? 7, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, speed = 120;
  let markets = [], hist = [], marks = [], stride = 1, tick = 0;

  function boot() {
    markets.forEach((m) => m.market.delete());
    markets = sides.map((s) => {
      const market = new M.Market(seed, 1);
      market.setParam('learner_tick_scale', tickScale);
      const err = market.setPolicy(0, s.policy());
      if (err) throw new Error(err);
      return { ...s, market };
    });
    hist = [];
    marks = [];
    log = [];
    start = { w: you.width, l: you.lean };
    stride = 1;
    tick = 0;
    $('[data-seed]', root).textContent = seed;
    $('[data-log]', root).textContent = 'Shocks hit all three markets at the same moment.';
  }

  function read(m) {
    const l = m.market.learner(0); // id, cash, inventory, bought, sold, bid, ask
    const snap = m.market.snapshot(0);
    const mid = snap[2];
    return { pnl: (l[1] + l[2] * mid) / 100, inv: l[2], bought: l[3], sold: l[4], bid: l[5], ask: l[6], mid, step: snap[0] };
  }

  function push(rows) {
    // keep at most ~1200 points: when full, halve the resolution
    if (tick++ % stride) return;
    hist.push(rows.map((r) => r.pnl));
    if (hist.length > 1200) {
      hist = hist.filter((_, i) => i % 2 === 0);
      marks = marks.map((k) => ({ ...k, i: Math.floor(k.i / 2) }));
      stride *= 2;
    }
  }

  // Run n steps, stopping at any scripted shock on the way.
  function advance(n) {
    let left = n;
    while (left > 0) {
      const now = markets[0].market.stepCount();
      const next = script.find(([at]) => at >= now);
      const chunk = next ? Math.min(left, next[0] - now) : left;
      if (chunk > 0) for (const m of markets) m.market.run(chunk);
      left -= chunk;
      if (next && markets[0].market.stepCount() === next[0]) {
        script = script.filter((e) => e !== next);
        if (next[1] === 'you') {
          you.width = next[2];
          you.lean = next[3];
          $('[data-width]', root).value = you.width;
          $('[data-lean]', root).value = you.lean;
          setYou();
        } else applyShock(next[1]);
      }
    }
  }

  function frame() {
    if (playing) {
      advance(speed);
      const rows = markets.map(read);
      push(rows);
      render(rows);
    }
    requestAnimationFrame(frame);
  }

  function fmt(x) {
    if (Math.abs(x) < 0.5) return '$0';
    const s = Math.abs(x) >= 1000 ? Math.round(Math.abs(x)).toLocaleString('en-US') : Math.abs(x).toFixed(0);
    return (x < 0 ? '−$' : '$') + s;
  }

  function clockOf(t) {
    const day = Math.floor(t / 234000);
    const clock = 570 + Math.floor((t % 234000) / 600); // minutes since midnight, open at 9:30
    return { day, hm: `${String(Math.floor(clock / 60)).padStart(2, '0')}:${String(clock % 60).padStart(2, '0')}` };
  }

  function render(rows) {
    rows.forEach((r, i) => {
      const card = $(`[data-side="${sides[i].key}"]`, root);
      $('[data-pnl]', card).textContent = fmt(r.pnl);
      $('[data-inv]', card).textContent = (r.inv > 0 ? '+' : '') + r.inv.toLocaleString('en-US') + ' lots';
      $('[data-fills]', card).textContent = (r.bought + r.sold).toLocaleString('en-US') + ' lots';
      $('[data-spread]', card).textContent = r.bid && r.ask ? `${r.ask - r.bid} ticks` : '—';
      const bar = $('[data-invbar]', card);
      const frac = Math.max(-1, Math.min(1, r.inv / 1000));
      bar.style.left = frac < 0 ? `${50 + frac * 50}%` : '50%';
      bar.style.width = `${Math.abs(frac) * 50}%`;
    });
    const t = rows[0].step;
    const { day, hm } = clockOf(t);
    $('[data-clock]', root).textContent = `day ${day + 1} · ${hm}`;
    $('[data-episode]', root).textContent = `episode ${Math.floor(t / STEPS_PER_EPISODE) + 1}`;
    const order = rows.map((r, i) => [r.pnl, i]).sort((a, b) => b[0] - a[0]);
    const names = ['Learned', 'Formula', 'You'];
    $('[data-lead]', root).textContent = `${names[order[0][1]]} ahead by ${fmt(order[0][0] - order[1][0])}`;
    renderBook(rows[0]);
    draw();
  }

  // Top of the learned market's book, with its own quotes marked.
  function renderBook(r) {
    const s = markets[0].market.snapshot(BOOK_LEVELS);
    const at = (k) => [s[14 + 3 * k], s[15 + 3 * k]];
    const asks = [], bids = [];
    for (let k = 0; k < BOOK_LEVELS; k++) {
      const [bp, bq] = at(k);
      const [ap, aq] = at(BOOK_LEVELS + k);
      if (bq) bids.push([bp, bq]);
      if (aq) asks.push([ap, aq]);
    }
    const max = Math.max(1, ...asks.map((x) => x[1]), ...bids.map((x) => x[1]));
    const row = (p, q, side) => {
      const mine = (side === 'a' && p === r.ask) || (side === 'b' && p === r.bid);
      return `<div class="lv ${side}${mine ? ' mine' : ''}"><span>${(p / 100).toFixed(2)}</span><i style="width:${(q / max) * 100}%"></i><b>${q.toLocaleString('en-US')}</b></div>`;
    };
    ladder.innerHTML =
      asks.slice().reverse().map(([p, q]) => row(p, q, 'a')).join('') +
      `<div class="lv mid">spread ${asks.length && bids.length ? asks[0][0] - bids[0][0] : '—'} ticks</div>` +
      bids.map(([p, q]) => row(p, q, 'b')).join('');
  }

  function draw() {
    const dpr = devicePixelRatio || 1;
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
      canvas.width = w * dpr;
      canvas.height = h * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    if (hist.length < 2) return;
    let lo = 0, hi = 0;
    for (const r of hist) for (const v of r) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    const pad = (hi - lo) * 0.08 || 1;
    lo -= pad; hi += pad;
    const css = getComputedStyle(root);
    const y = (v) => h - 18 - ((v - lo) / (hi - lo)) * (h - 30);
    const x = (i) => 52 + (i / (hist.length - 1)) * (w - 62);
    ctx.font = '10px ' + css.getPropertyValue('--f');
    ctx.lineWidth = 1;
    ctx.strokeStyle = css.getPropertyValue('--rule2');
    ctx.beginPath();
    ctx.moveTo(52, y(0));
    ctx.lineTo(w - 10, y(0));
    ctx.stroke();
    // shock markers
    ctx.setLineDash([3, 3]);
    ctx.textAlign = 'left';
    for (const m of marks) {
      ctx.strokeStyle = css.getPropertyValue('--faint');
      ctx.beginPath();
      ctx.moveTo(x(m.i), 6);
      ctx.lineTo(x(m.i), h - 18);
      ctx.stroke();
      ctx.fillStyle = css.getPropertyValue('--dim');
      const right = x(m.i) + 4 + ctx.measureText(m.label).width > w - 10;
      ctx.textAlign = right ? 'right' : 'left';
      ctx.fillText(m.label, x(m.i) + (right ? -4 : 4), 14);
    }
    ctx.setLineDash([]);
    ctx.fillStyle = css.getPropertyValue('--faint');
    ctx.textAlign = 'right';
    for (const v of [lo + pad, 0, hi - pad]) ctx.fillText(fmt(v), 46, y(v) + 3);
    sides.forEach((s, k) => {
      ctx.strokeStyle = css.getPropertyValue(s.color);
      ctx.lineWidth = 2;
      ctx.beginPath();
      hist.forEach((r, i) => (i ? ctx.lineTo(x(i), y(r[k])) : ctx.moveTo(x(i), y(r[k]))));
      ctx.stroke();
    });
  }

  // --- controls ---------------------------------------------------------------
  $('[data-play]', root).addEventListener('click', (e) => {
    playing = !playing;
    e.currentTarget.textContent = playing ? 'Pause' : 'Play';
    e.currentTarget.setAttribute('aria-pressed', String(playing));
  });
  $('[data-play]', root).textContent = playing ? 'Pause' : 'Play';
  $('[data-reseed]', root).addEventListener('click', () => {
    seed = 1 + Math.floor(Math.random() * 9999);
    script = [];
    boot();
  });
  const tunedBox = $('[data-tuned]', root);
  if (!(policies.rlTuned && policies.cjTuned)) tunedBox.closest('label').hidden = true;
  tunedBox.checked = tunedOn;
  tunedBox.addEventListener('change', () => {
    tunedOn = tunedBox.checked;
    script = [];
    boot();
    setYou();
  });
  $('[data-speed]', root).addEventListener('input', (e) => {
    speed = Number(e.currentTarget.value);
  });

  // The same event, at the same step, in all three markets.
  const SHOCKS = {
    up: { label: 'news +2%', act: (m) => m.shockValue(200), log: 'Good news: the true value jumps 2%. Quotes left behind get picked off.' },
    down: { label: 'news −2%', act: (m) => m.shockValue(-200), log: 'Bad news: the true value drops 2%. Whoever is long pays for it.' },
    sell: {
      label: 'forced seller',
      act: (m) => m.liquidate(100000, 20 * STEPS_PER_SECOND),
      log: 'A forced seller dumps 100,000 lots in 20 seconds. Market makers absorb it or step away.',
    },
    pull: {
      label: 'liquidity pull',
      act: (m) => m.pullLiquidity(60 * STEPS_PER_SECOND),
      log: 'The other market makers pull their quotes for a minute. Ours are the only ones left.',
    },
  };
  function applyShock(kind) {
    const s = SHOCKS[kind];
    if (!s) return;
    log.push([markets[0].market.stepCount(), kind]);
    markets.forEach((m) => s.act(m.market));
    marks.push({ i: Math.max(0, hist.length - 1), label: s.label });
    const { hm } = clockOf(read(markets[0]).step);
    $('[data-log]', root).textContent = `${hm} · ${s.log}`;
  }
  root.querySelectorAll('[data-shock]').forEach((b) =>
    b.addEventListener('click', () => {
      applyShock(b.dataset.shock);
      if (!playing) $('[data-play]', root).click();
    }),
  );

  // Share: seed, your rule and the shocks so far, in the URL hash.
  $('[data-share]', root).addEventListener('click', async (e) => {
    const code = btoa(JSON.stringify({ s: seed, w: start.w, l: start.l, t: tunedOn ? 1 : 0, x: log })).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
    const url = `${location.origin}${location.pathname}#duel=${code}`;
    history.replaceState(null, '', url);
    const btn = e.currentTarget;
    try {
      await navigator.clipboard.writeText(url);
      btn.textContent = 'Link copied';
    } catch {
      btn.textContent = 'Link in address bar';
    }
    setTimeout(() => (btn.textContent = 'Share this run'), 1800);
  });

  // The visitor's own quoting rule: re-sent to Mercury on every change.
  const setYou = () => {
    $('[data-width-v]', root).textContent = `${you.width} ticks`;
    $('[data-lean-v]', root).textContent = `${you.lean.toFixed(1)} ticks / clip`;
    if (!markets[2]) return;
    const err = markets[2].market.setPolicy(0, sides[2].policy());
    if (err) onError?.(new Error(err));
    const at = markets[0].market.stepCount();
    const last = log[log.length - 1];
    if (last && last[1] === 'you' && last[0] === at) log.pop(); // collapse slider drags within one step
    if (at > 0) log.push([at, 'you', you.width, you.lean]);
  };
  $('[data-width]', root).addEventListener('input', (e) => {
    you.width = Number(e.currentTarget.value);
    setYou();
  });
  $('[data-lean]', root).addEventListener('input', (e) => {
    you.lean = Number(e.currentTarget.value);
    setYou();
  });
  addEventListener('resize', draw);
  // ?debug exposes a hook used to check that shared runs replay exactly.
  if (new URLSearchParams(location.search).has('debug')) {
    window.__duel = {
      step: () => markets[0].market.stepCount(),
      runTo: (n) => advance(Math.max(0, n - markets[0].market.stepCount())),
      pnls: () => markets.map((m) => read(m).pnl),
      pause: () => playing && $('[data-play]', root).click(),
    };
  }

  $('[data-width]', root).value = you.width;
  $('[data-lean]', root).value = you.lean;
  if (shared) {
    $('[data-log]', root).textContent = `Replaying a shared run: seed ${seed}, your half-spread ${you.width} ticks, lean ${you.lean}, ${script.length} shock${script.length === 1 ? '' : 's'}.`;
    root.scrollIntoView({ block: 'start' });
  }
  try {
    boot();
    if (shared) $('[data-log]', root).textContent = `Replaying a shared run: seed ${seed}, ${script.length} shock${script.length === 1 ? '' : 's'}.`;
    setYou();
  } catch (e) {
    onError?.(e);
    return;
  }
  if (!playing) {
    advance(STEPS_PER_EPISODE);
    const rows = markets.map(read);
    push(rows);
    render(rows);
  }
  requestAnimationFrame(frame);
}
