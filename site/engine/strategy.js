// "Write your own market maker": compiles two small formulas - bid and ask
// distance from the mid, in ticks, as functions of inventory q (in clips) and
// time t in the 10-minute episode (0..1) - into a `kind grid` quote policy
// (backend/sim/src/quote_policy.cpp). The engine then only does a table
// lookup, so the tape stays bit-identical between native and wasm.
//
// Formulas are parsed by a small expression parser, not eval: a shared replay
// link carries them, and a link must never run arbitrary code.

export const GRID_ROWS = 20;        // 30-second time rows per 10-minute episode
export const MAX_TICKS = 500;       // depths are clamped to [0, MAX_TICKS] ticks
export const MAX_EXPR = 200;        // characters per formula
export const Q_LIMITS = [1, 20];    // allowed inventory limit, clips

export const PRESETS = {
  fixed: { label: 'Fixed spread', bid: '6', ask: '6', qmax: 10 },
  skew: { label: 'Inventory skew', bid: '6 + 1.5*q', ask: '6 - 1.5*q', qmax: 10 },
  formula: {
    label: 'Formula-like',
    // Avellaneda-Stoikov shape: reservation price shifted against inventory by
    // an amount that shrinks as the episode ends, plus a spread term.
    bid: '4 + 3*(1-t) + 2*q*(1-t)',
    ask: '4 + 3*(1-t) - 2*q*(1-t)',
    qmax: 10,
  },
};

const FUNCS = {
  abs: [1, Math.abs], sqrt: [1, Math.sqrt], exp: [1, Math.exp], log: [1, Math.log],
  floor: [1, Math.floor], ceil: [1, Math.ceil], round: [1, Math.round], sign: [1, Math.sign],
  tanh: [1, Math.tanh], min: [2, Math.min], max: [2, Math.max], pow: [2, Math.pow],
  clamp: [3, (x, lo, hi) => Math.min(Math.max(x, lo), hi)],
};
const CONSTS = { pi: Math.PI, PI: Math.PI, e: Math.E, E: Math.E };

function tokenize(src) {
  const out = [];
  const re = /\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)?)|(\*\*|===|!==|==|!=|<=|>=|&&|\|\||[-+*/%()<>?:,!^]))/y;
  let i = 0;
  while (i < src.length) {
    if (/^\s*$/.test(src.slice(i))) break;
    re.lastIndex = i;
    const m = re.exec(src);
    if (!m) throw new Error(`unexpected "${src.slice(i).trim()[0]}"`);
    if (m[1] !== undefined) out.push({ k: 'num', v: Number(m[1]) });
    else if (m[2] !== undefined) out.push({ k: 'id', v: m[2].startsWith('Math.') ? m[2].slice(5) : m[2] });
    else {
      if (m[3] === '^') throw new Error('use ** for powers');
      out.push({ k: 'op', v: m[3] });
    }
    i = re.lastIndex;
  }
  return out;
}

/** Compile a formula in q and t into a function (q, t) => number. Throws with a short message. */
export function compileExpr(src) {
  if (typeof src !== 'string' || !src.trim()) throw new Error('empty formula');
  if (src.length > MAX_EXPR) throw new Error(`longer than ${MAX_EXPR} characters`);
  const toks = tokenize(src);
  let p = 0;
  const peek = () => toks[p];
  const isOp = (v) => peek()?.k === 'op' && peek().v === v;
  const expect = (v) => { if (!isOp(v)) throw new Error(`expected "${v}"`); p++; };
  const bin = (next, ops, fns) => () => {
    let a = next();
    while (peek()?.k === 'op' && ops.includes(peek().v)) {
      const f = fns[toks[p++].v], l = a, r = next();
      a = (q, t) => f(l(q, t), r(q, t));
    }
    return a;
  };
  // Precedence, lowest first: ?: || && comparisons + - * / % unary **
  const ternary = () => {
    const c = or();
    if (!isOp('?')) return c;
    p++;
    const a = ternary(); expect(':'); const b = ternary();
    return (q, t) => (c(q, t) ? a(q, t) : b(q, t));
  };
  const power = () => {
    const base = atom();
    if (!isOp('**')) return base;
    p++;
    const ex = unary(); // right-associative
    return (q, t) => base(q, t) ** ex(q, t);
  };
  const unary = () => {
    if (isOp('-')) { p++; const a = unary(); return (q, t) => -a(q, t); }
    if (isOp('+')) { p++; return unary(); }
    if (isOp('!')) { p++; const a = unary(); return (q, t) => (a(q, t) ? 0 : 1); }
    return power();
  };
  const mul = bin(unary, ['*', '/', '%'], { '*': (a, b) => a * b, '/': (a, b) => a / b, '%': (a, b) => a % b });
  const add = bin(mul, ['+', '-'], { '+': (a, b) => a + b, '-': (a, b) => a - b });
  const cmp = bin(add, ['<', '<=', '>', '>=', '==', '===', '!=', '!=='], {
    '<': (a, b) => +(a < b), '<=': (a, b) => +(a <= b), '>': (a, b) => +(a > b), '>=': (a, b) => +(a >= b),
    '==': (a, b) => +(a === b), '===': (a, b) => +(a === b), '!=': (a, b) => +(a !== b), '!==': (a, b) => +(a !== b),
  });
  const and = bin(cmp, ['&&'], { '&&': (a, b) => (a ? b : a) });
  const or = bin(and, ['||'], { '||': (a, b) => (a ? a : b) });
  function atom() {
    const tk = toks[p++];
    if (!tk) throw new Error('formula ends too early');
    if (tk.k === 'num') { const v = tk.v; return () => v; }
    if (tk.k === 'op' && tk.v === '(') { const e = ternary(); expect(')'); return e; }
    if (tk.k === 'id') {
      if (tk.v === 'q') return (q) => q;
      if (tk.v === 't') return (_, t) => t;
      if (Object.hasOwn(CONSTS, tk.v)) { const v = CONSTS[tk.v]; return () => v; }
      if (Object.hasOwn(FUNCS, tk.v)) {
        const [arity, fn] = FUNCS[tk.v];
        expect('(');
        const args = [ternary()];
        while (isOp(',')) { p++; args.push(ternary()); }
        expect(')');
        if (args.length !== arity) throw new Error(`${tk.v}() takes ${arity} argument${arity > 1 ? 's' : ''}`);
        return (q, t) => fn(...args.map((a) => a(q, t)));
      }
      throw new Error(`unknown name "${tk.v}" (use q, t, numbers and ${Object.keys(FUNCS).join(', ')})`);
    }
    throw new Error(`unexpected "${tk.v}"`);
  }
  const fn = ternary();
  if (p < toks.length) throw new Error(`unexpected "${toks[p].v}"`);
  return fn;
}

/**
 * Evaluate bid/ask formulas on the grid and write a mercury-quote-policy.
 * `tickScale` is Params::learner_tick_scale (the engine multiplies policy
 * depths by it), so cells hold ticks / tickScale and 1 formula unit = 1 tick.
 * Depths are rounded to 0.01 tick first: Math.exp and friends may differ in
 * the last bit between browsers, the rounded grid does not.
 * Returns { text, bid: [[...]], ask: [[...]], low, high } (counts of cells
 * clamped up to 0 / down to MAX_TICKS) or throws.
 */
export function buildGrid({ bid, ask, qmax }, tickScale = 1) {
  const qm = Number(qmax);
  if (!Number.isInteger(qm) || qm < Q_LIMITS[0] || qm > Q_LIMITS[1]) {
    throw new Error(`max inventory must be a whole number of clips, ${Q_LIMITS[0]}-${Q_LIMITS[1]}`);
  }
  if (!(tickScale > 0) || !Number.isFinite(tickScale)) throw new Error('bad tick scale');
  const fns = {};
  for (const [side, src] of [['bid', bid], ['ask', ask]]) {
    try { fns[side] = compileExpr(src); } catch (e) { throw new Error(`${side}: ${e.message}`); }
  }
  let low = 0, high = 0;
  const cells = { bid: [], ask: [] };
  for (const side of ['bid', 'ask']) {
    for (let r = 0; r < GRID_ROWS; r++) {
      const t = r / GRID_ROWS, row = [];
      for (let q = -qm; q <= qm; q++) {
        const v = Number(fns[side](q, t));
        if (!Number.isFinite(v)) throw new Error(`${side} is ${v} at q=${q}, t=${t}`);
        const r100 = Math.round(v * 100) / 100;
        if (r100 < 0) low++;
        if (r100 > MAX_TICKS) high++;
        const c = Math.min(MAX_TICKS, Math.max(0, r100));
        row.push(c);
      }
      cells[side].push(row);
    }
  }
  const body = (side) => cells[side].map((row) => row.map((v) => String(v / tickScale)).join(' ')).join('\n');
  const text = `mercury-quote-policy 1\nkind grid\nname your-mm\nq_max ${qm}\ngrid ${GRID_ROWS} ${2 * qm + 1}\n${body('bid')}\n${body('ask')}\nend\n`;
  return { text, bid: cells.bid, ask: cells.ask, low, high };
}
