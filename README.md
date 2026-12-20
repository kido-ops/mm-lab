# mm-lab

[![CI](https://github.com/kido-ops/mm-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/kido-ops/mm-lab/actions/workflows/ci.yml)

**Learning to make markets, then trading in one.** A reinforcement-learning market maker trained in JAX on
thousands of simulated markets at once, checked against the Cartea–Jaimungal closed-form optimum, stress-tested
in markets that break the formula's assumptions, and finally deployed as an agent inside
[Mercury](https://github.com/kido-ops/mercury), a deterministic C++20 exchange simulator, to measure what the
model gets wrong.

**[Live research note](https://mm-lab-livid.vercel.app)** (source in `site/`, static). The market at the top of
the page is Mercury compiled to WebAssembly: the trained network, the formula and *your own* quoting rule trade
three copies of the same market, you can hit all three with the same shock, and any run can be shared as a link
that replays exactly. A policy explorer evaluates the network and both formulas live for any inventory, time and
drift.

<!-- RESULTS:START -->
## Findings

Objective per episode, PnL − φ∫q²dt − αq_T²; differences are paired over 20,000 identical simulated episodes, with 95% intervals.

1. **It finds the optimum's value, not its policy.** In the textbook market PPO reaches 99.6% of the closed-form optimum (48.63 vs 48.81) while skewing its quotes far less than the formula: the objective is flat where inventory actually lives.
2. **It beats the classic formula only where the market carries information, and there it rediscovers the theory.** With informed order flow, the agent that sees the short-term drift beats the inventory-only formula by +1.56 [+1.42, +1.71] (+3.4%). Against the Cartea–Jaimungal–Ricci extension that also reads the drift it ties (47.34 vs 47.45), and it leans with the drift by almost exactly the same amount (0.095 vs 0.099 price units per unit of drift). Retrained from three random seeds, the edge is +1.56, +1.59 and +1.55: every sign in the study holds on every seed. Stochastic volatility and Hawkes-clustered flow leave the formula ahead.
3. **Same information, same risk-return curve.** Sweeping the inventory penalty φ from 0.002 to 0.05 traces each rule's mean-vs-s.d. frontier: both drift-aware rules sit above the classic formula (more P&L for less risk), and on top of each other.
4. **Where it breaks: price jumps.** A specialist trained with news jumps loses -0.93 [-1.19, -0.66] (between -0.39 and -0.93 across three training seeds, the only result whose size depends much on the seed); a generalist trained on randomised markets nearly closes the gap, so this is a training failure rather than a capacity limit.
5. **Randomised training generalises.** In a turbulent stress market beyond its training range, the generalist beats the formula by +2.07 [+1.59, +2.54]; the textbook-only agent loses -1.03 [-1.38, -0.69]. But no rule wins everywhere out of distribution: there the drift-aware formula beats the generalist by +2.35 [+1.34, +3.36], while in a heavy-informed stress market the generalist beats the drift-aware formula (+1.29 [+1.05, +1.52]) and loses to the classic one (-0.75 [-0.96, -0.54]). The generalist comes second in both stress markets: never the best rule, never the worst.
6. **Inside a real order book the model is off by 3×.** Calibrated to Mercury, the formula is promised 85.7 per 10-minute episode and earns 27.3; the learned agent earns 26.1 (difference -1.17 [-4.44, +2.10], a tie). Inventory carry is not the problem (+4.8); the edge is: each fill keeps 3.7 of the 10.5 ticks quoted, because in Mercury a deep quote mostly fills when the price has come to it.
7. **Tuning inside the book does not close the gap.** Tuning each rule's knobs on Mercury's own order book (cross-entropy method, 6 training days, scored on 6 unseen days) moves the network from 26.1 to 27.0 (+0.87 [-2.03, +3.77]) and the formula from 27.3 to 27.3 (+0.03 [-3.85, +3.90]). The model is off by about 58 per episode; a few knobs move it by about one. The gap is the fill model, not a mis-set width or skew.
8. **A small language model cannot write the market maker.** Given the same brief a quant would get (rules, objective, the measured fill and markout table), a local Qwen 2.5 7B writes bid/ask formulas in the Mercury terminal's formula language and revises them for 5 rounds against its score. Over 8 conversations its best strategy earns 0.4 per episode on unseen days against the formula's 27.3 (-26.9 [-33.4, -20.4]); feedback helps a little (+5.8 [+0.1, +11.6] over first tries). Only 4 of its 40 strategies skew quotes against inventory. Every prompt, reply and formula is in `results/llm/`.

Raw simulation in JAX runs at about the speed of the original NumPy implementation on CPU; the gain is that rollout, advantages and every PPO update run inside one compiled program. See `results/bench.json`.
<!-- RESULTS:END -->

## What is in here

| Path | What it does |
|---|---|
| `mmlab/env.py` | The market as one pure function, `step(params, state, action, key)`. Brownian or Heston midprice, short-term alpha driven by order flow, compound-Poisson news jumps, Hawkes order arrivals, exponential fills, the Cartea–Jaimungal running/terminal inventory penalty. Episodes are a `lax.scan`, batches a `vmap`; market parameters are a pytree, so one batch can mix different markets. |
| `mmlab/baselines.py` | The Cartea–Jaimungal optimum (value function via a matrix exponential), its first-order extension to short-term alpha (Cartea, Jaimungal & Ricci 2014), Avellaneda–Stoikov and a fixed quote. |
| `mmlab/ppo.py` | PPO in pure JAX, PureJaxRL-style: rollout, GAE and every minibatch update inside one jitted `lax.scan`. Optional per-episode parameter sampler for domain randomisation. |
| `mmlab/evaluate.py` | Common-random-number evaluation: every agent trades the same simulated episodes, differences get paired standard errors. |
| `mmlab/mercury.py` | Calibration to Mercury, export of policies to Mercury's `mercury-quote-policy` format, evaluation inside Mercury. |
| `scripts/study.py` | Formula vs learned agents in six market regimes. |
| `scripts/robust.py` | A generalist trained on randomised markets vs specialists, on every regime plus two stress markets. |
| `scripts/mercury_bridge.py` | Calibrate → train → export → trade inside Mercury → compare with the model's prediction. |
| `scripts/frontier.py` | Risk-return frontier: sweep the inventory penalty in the informed-flow market, retraining the network each time. |
| `scripts/analysis.py` | Every regime again with the drift-aware formula, all trained seeds, tail risk (CVaR 5%) and drawdowns. |
| `scripts/adapt.py` | Sim-to-real: tune each rule's knobs on Mercury's own order book (cross-entropy method), test on unseen days. |
| `scripts/llm_strategist.py` | An LLM (local, via Ollama) as the quant: writes bid/ask formulas from a brief, sees its Mercury score, revises; best strategy tested on unseen days. |
| `scripts/grid.mjs` | Compiles formulas with the Mercury terminal's own parser (`site/engine/strategy.js`, MIT) into a `kind grid` policy. |
| `scripts/bench.py` | Throughput of the JAX port vs the original NumPy mbt_gym. |
| `scripts/build_site.py` | Collects `results/*.json` into `site/data/results.json`; every number on the site comes from there. |
| `tests/` | Port vs original mbt_gym, optimum vs its value function, invariants, determinism, Hawkes stationarity; plus one test per upstream bug. |
| `site/` | The research note (static, no build step). |

## Reproduce

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q                       # tests that need the original mbt_gym skip without it
.venv/bin/python scripts/study.py         # ~70 min on a 10-core laptop CPU
.venv/bin/python scripts/robust.py        # ~15 min
.venv/bin/python scripts/mercury_bridge.py  # needs Mercury built: see below
.venv/bin/python scripts/study.py --seed 1 --out results/study_s1.json   # extra seeds (also --seed 2)
.venv/bin/python scripts/frontier.py      # ~45 min
.venv/bin/python scripts/analysis.py      # after the studies
.venv/bin/python scripts/adapt.py         # needs Mercury built; ~1-2 h
.venv/bin/python scripts/llm_strategist.py  # needs Mercury and Ollama with qwen2.5:7b; ~1 h
.venv/bin/python scripts/build_site.py
python3 -m http.server -d site 8000
```

To compare against the original implementation, clone it next to the code (it is not vendored) and install its
extras:

```bash
git clone https://github.com/JJJerome/mbt_gym upstream && git -C upstream checkout 1e1aa38
.venv/bin/pip install -e '.[dev,upstream]'
```

The Mercury bridge expects `~/mercury/build/backend/sim/mercury_mm_lab` (Mercury ADR 0018 describes the learner
agent and the tool). `site/engine/` holds a WebAssembly build of the same engine.

## Bugs found in mbt_gym

Porting meant reading every stochastic process line by line. Six behaviours in the original are wrong (an OU
process that ignores the time step, a CEV process whose state changes shape, an unseeded Heston process, a price
bound computed from the variance, two fill functions that reduce over the batch). None affects the classic market
of the paper. Each is described in [`docs/upstream-bugs.md`](docs/upstream-bugs.md) and reproduced by a test in
[`tests/test_upstream_bugs.py`](tests/test_upstream_bugs.py).

## Credits

The environments, reward and baseline agents follow [mbt_gym](https://github.com/JJJerome/mbt_gym)
(BSD-3-Clause, Joseph Jerome, Leandro Sánchez-Betancourt, Rahul Savani, Martin Herdegen; ICAIF '23). This is an
independent re-implementation and contains no mbt_gym code; see [`NOTICE`](NOTICE). Theory: Cartea, Jaimungal &
Penalva (2015), *Algorithmic and High-Frequency Trading*; Cartea, Jaimungal & Ricci (2014), *Buy low, sell high*; Avellaneda & Stoikov (2008). Robust market making:
Spooner & Savani (2020). PPO: Schulman et al. (2017); the jitted training loop follows PureJaxRL (Lu et al. 2022).

MIT License.
