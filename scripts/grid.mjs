// Compile bid/ask formulas into a Mercury `kind grid` quote policy with the
// exact parser the Mercury terminal uses (site/engine/strategy.js, copied from
// Mercury, MIT). Reads {bid, ask, qmax, tickScale} as JSON on stdin and prints
// {text, low, high, preview} or {error}.
import { buildGrid, compileExpr } from '../site/engine/strategy.js';

let input = '';
process.stdin.on('data', (c) => (input += c));
process.stdin.on('end', () => {
  try {
    const { bid, ask, qmax, tickScale } = JSON.parse(input);
    const g = buildGrid({ bid, ask, qmax }, tickScale);
    const fb = compileExpr(bid), fa = compileExpr(ask);
    const preview = [-10, -5, 0, 5, 10].map((q) => ({ q, bid: +fb(q, 0.5).toFixed(2), ask: +fa(q, 0.5).toFixed(2) }));
    process.stdout.write(JSON.stringify({ text: g.text, low: g.low, high: g.high, preview }));
  } catch (e) {
    process.stdout.write(JSON.stringify({ error: String(e.message || e) }));
  }
});
