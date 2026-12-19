# mm-lab

**Learning to make markets, then trading in one.** A reinforcement-learning market maker trained in JAX on
thousands of simulated markets at once, checked against the Cartea–Jaimungal closed-form optimum, stress-tested
in markets that break the formula's assumptions, and finally deployed as an agent inside
[Mercury](https://github.com/kido-ops/mercury), a deterministic C++20 exchange simulator, to measure what the
model gets wrong.

Research note: `site/` (static; `python3 -m http.server -d site`). The market at the top of the page is Mercury
compiled to WebAssembly, with the trained network quoting in it.

<!-- RESULTS:START -->
## Findings

Objective per episode, PnL − φ∫q²dt − αq_T²; differences are paired over 20,000 identical simulated episodes, with 95% intervals.

1. **It finds the optimum's value, not its policy.** In the textbook market PPO reaches 99.6% of the closed-form optimum (48.63 vs 48.81) while skewing its quotes far less than the formula: the objective is flat where inventory actually lives.
2. **It beats the formula only where the market carries information.** With informed order flow, the agent that sees the short-term drift wins by +1.56 [+1.42, +1.71] (+3.4%). Stochastic volatility and Hawkes-clustered flow leave the formula ahead.
3. **Where it breaks: price jumps.** A specialist trained with news jumps loses -0.93 [-1.19, -0.66]; a generalist trained on randomised markets nearly closes the gap, so this is a training failure rather than a capacity limit.
4. **Randomised training generalises.** In a turbulent stress market beyond its training range, the generalist beats the formula by +2.07 [+1.59, +2.54]; the textbook-only agent loses -1.03 [-1.38, -0.69].
5. **Inside a real order book the model is off by 3×.** Calibrated to Mercury, the formula is promised 85.7 per 10-minute episode and earns 27.3; the learned agent earns 26.1 (difference -1.17 [-4.44, +2.10], a tie). Inventory carry is not the problem (+4.8); the edge is: each fill keeps 3.7 of the 10.5 ticks quoted, because in Mercury a deep quote mostly fills when the price has come to it.

Raw simulation in JAX runs at about the speed of the original NumPy implementation on CPU; the gain is that rollout, advantages and every PPO update run inside one compiled program. See `results/bench.json`.
<!-- RESULTS:END -->

## What is in here

| Path | What it does |
|---|---|
| `mmlab/env.py` | The market as one pure function, `step(params, state, action, key)`. Brownian or Heston midprice, short-term alpha driven by order flow, compound-Poisson news jumps, Hawkes order arrivals, exponential fills, the Cartea–Jaimungal running/terminal inventory penalty. Episodes are a `lax.scan`, batches a `vmap`; market parameters are a pytree, so one batch can mix different markets. |
| `mmlab/baselines.py` | The Cartea–Jaimungal optimum (value function via a matrix exponential), Avellaneda–Stoikov and a fixed quote. |
| `mmlab/ppo.py` | PPO in pure JAX, PureJaxRL-style: rollout, GAE and every minibatch update inside one jitted `lax.scan`. Optional per-episode parameter sampler for domain randomisation. |
| `mmlab/evaluate.py` | Common-random-number evaluation: every agent trades the same simulated episodes, differences get paired standard errors. |
| `mmlab/mercury.py` | Calibration to Mercury, export of policies to Mercury's `mercury-quote-policy` format, evaluation inside Mercury. |
| `scripts/study.py` | Formula vs learned agents in six market regimes. |
| `scripts/robust.py` | A generalist trained on randomised markets vs specialists, on every regime plus two stress markets. |
| `scripts/mercury_bridge.py` | Calibrate → train → export → trade inside Mercury → compare with the model's prediction. |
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
Penalva (2015), *Algorithmic and High-Frequency Trading*; Avellaneda & Stoikov (2008). Robust market making:
Spooner & Savani (2020). PPO: Schulman et al. (2017); the jitted training loop follows PureJaxRL (Lu et al. 2022).

MIT License.
