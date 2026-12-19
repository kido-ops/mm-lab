// Live duel: two copies of the same Mercury market (same seed), one with the
// learned market maker, one with the Cartea-Jaimungal formula. Everything else
// in the market is identical, so the gap between the two P&L lines is caused
// by the quoting rule alone (plus the market's reaction to it).
import createMercury from './engine/mercury.mjs';

const $ = (s, r = document) => r.querySelector(s);
const STEPS_PER_EPISODE = 6000;

export async function startLive(root, { tickScale, policies, onError }) {
  let M;
  try {
    M = await createMercury();
  } catch (e) {
    onError?.(e);
    return;
  }
  const sides = [
    { key: 'rl', label: 'Learned (PPO)', policy: policies.rl, color: 'var(--rl)' },
    { key: 'cj', label: 'Formula (Cartea-Jaimungal)', policy: policies.cj, color: 'var(--cj)' },
  ];
  const canvas = $('canvas.race', root);
  const ctx = canvas.getContext('2d');
  let seed = 7, playing = !matchMedia('(prefers-reduced-motion: reduce)').matches, speed = 120;
  let markets = [], hist = [];

  function boot() {
    markets.forEach((m) => m.market.delete());
    markets = sides.map((s) => {
      const market = new M.Market(seed, 1);
      market.setParam('learner_tick_scale', tickScale);
      const err = market.setPolicy(0, s.policy);
      if (err) throw new Error(err);
      return { ...s, market, base: 0 };
    });
    hist = [];
    $('[data-seed]', root).textContent = seed;
  }

  function read(m) {
    const l = m.market.learner(0); // id, cash, inventory, bought, sold, bid, ask
    const snap = m.market.snapshot(0);
    const mid = snap[2];
    return {
      pnl: (l[1] + l[2] * mid) / 100, // ticks x lots -> dollars at 1 cent per tick
      inv: l[2],
      bought: l[3],
      sold: l[4],
      bid: l[5],
      ask: l[6],
      mid,
      step: snap[0],
    };
  }

  function frame() {
    if (playing) {
      for (const m of markets) m.market.run(speed);
      const rows = markets.map(read);
      hist.push(rows.map((r) => r.pnl));
      if (hist.length > 1600) hist = hist.filter((_, i) => i % 2 === 0); // keep it bounded
      render(rows);
    }
    requestAnimationFrame(frame);
  }

  function fmt(x) {
    const s = Math.abs(x) >= 1000 ? Math.round(Math.abs(x)).toLocaleString('en-US') : Math.abs(x).toFixed(0);
    return (x < 0 ? '−$' : '$') + s;
  }

  function render(rows) {
    rows.forEach((r, i) => {
      const card = $(`[data-side="${sides[i].key}"]`, root);
      $('[data-pnl]', card).textContent = fmt(r.pnl);
      $('[data-inv]', card).textContent = (r.inv > 0 ? '+' : '') + r.inv.toLocaleString('en-US') + ' lots';
      $('[data-fills]', card).textContent = (r.bought + r.sold).toLocaleString('en-US') + ' lots';
      const spread = r.bid && r.ask ? (r.ask - r.bid).toString() + ' ticks' : '—';
      $('[data-spread]', card).textContent = spread;
      const bar = $('[data-invbar]', card);
      const frac = Math.max(-1, Math.min(1, r.inv / 1000));
      bar.style.left = frac < 0 ? `${50 + frac * 50}%` : '50%';
      bar.style.width = `${Math.abs(frac) * 50}%`;
    });
    const t = rows[0].step;
    const day = Math.floor(t / 234000);
    const clock = 570 + Math.floor((t % 234000) / 600); // minutes since midnight, open at 9:30
    $('[data-clock]', root).textContent =
      `day ${day + 1} · ${String(Math.floor(clock / 60)).padStart(2, '0')}:${String(clock % 60).padStart(2, '0')}`;
    $('[data-episode]', root).textContent = `episode ${Math.floor(t / STEPS_PER_EPISODE) + 1}`;
    const lead = rows[0].pnl - rows[1].pnl;
    $('[data-lead]', root).textContent = `${lead >= 0 ? 'Learned' : 'Formula'} ahead by ${fmt(Math.abs(lead))}`;
    draw();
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
    const x = (i) => 46 + (i / (hist.length - 1)) * (w - 56);
    ctx.font = '10px ' + css.getPropertyValue('--f');
    ctx.fillStyle = css.getPropertyValue('--faint');
    ctx.strokeStyle = css.getPropertyValue('--rule2');
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(46, y(0));
    ctx.lineTo(w - 10, y(0));
    ctx.stroke();
    ctx.textAlign = 'right';
    for (const v of [lo + pad, 0, hi - pad]) ctx.fillText(fmt(v), 42, y(v) + 3);
    sides.forEach((s, k) => {
      ctx.strokeStyle = css.getPropertyValue(k === 0 ? '--rl' : '--cj');
      ctx.lineWidth = 2;
      ctx.beginPath();
      hist.forEach((r, i) => (i ? ctx.lineTo(x(i), y(r[k])) : ctx.moveTo(x(i), y(r[k]))));
      ctx.stroke();
    });
  }

  $('[data-play]', root).addEventListener('click', (e) => {
    playing = !playing;
    e.currentTarget.textContent = playing ? 'Pause' : 'Play';
    e.currentTarget.setAttribute('aria-pressed', String(playing));
  });
  $('[data-play]', root).textContent = playing ? 'Pause' : 'Play';
  $('[data-reseed]', root).addEventListener('click', () => {
    seed = 1 + Math.floor(Math.random() * 9999);
    boot();
  });
  $('[data-speed]', root).addEventListener('input', (e) => {
    speed = Number(e.currentTarget.value);
  });
  addEventListener('resize', draw);

  try {
    boot();
  } catch (e) {
    onError?.(e);
    return;
  }
  if (!playing) {
    for (const m of markets) m.market.run(STEPS_PER_EPISODE);
    hist.push(markets.map((m) => read(m).pnl));
    render(markets.map(read));
  }
  requestAnimationFrame(frame);
}
