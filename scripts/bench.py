"""Throughput: the JAX port vs the original NumPy mbt_gym, same market, same agent.

Both run the Cartea-Jaimungal agent over full 200-step episodes. mbt_gym is
already vectorised over trajectories, so the comparison is fair at every
batch size. Run on an idle machine; prints and writes results/bench.json.

    python scripts/bench.py
"""

from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "upstream"))
warnings.filterwarnings("ignore")

from mmlab.baselines import make_cj_policy  # noqa: E402
from mmlab.env import Params, rollout  # noqa: E402
from mmlab.ppo import Config, train  # noqa: E402


def best_of(fn, reps=3):
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def main():
    p = Params()
    pol = make_cj_policy(p)
    sizes = [1_000, 10_000, 100_000]
    rows = []
    from mbt_gym.agents.BaselineAgents import CarteaJaimungalMmAgent
    from mbt_gym.gym.helpers.generate_trajectory import generate_trajectory
    from scripts.upstream_ref import make_env

    for n in sizes:
        f = jax.jit(jax.vmap(lambda k: rollout(p, pol, k)[1].sum()))
        keys = jax.random.split(jax.random.PRNGKey(0), n)
        f(keys).block_until_ready()
        t_jax = best_of(lambda: f(keys).block_until_ready())
        env = make_env(n, 1)
        agent = CarteaJaimungalMmAgent(env=env)
        t_np = best_of(lambda: generate_trajectory(env, agent))
        steps = n * p.n_steps
        rows.append({"trajectories": n, "jax_msteps_s": steps / t_jax / 1e6, "numpy_msteps_s": steps / t_np / 1e6,
                     "speedup": t_np / t_jax})
        print(rows[-1], flush=True)

    # Each call compiles once; the difference between a short and a long run
    # cancels compilation and leaves the cost of the extra updates.
    timed = {}
    for updates in (10, 50):
        t = time.perf_counter()
        train(p, Config(num_envs=1024, updates=updates), seed=1)
        timed[updates] = time.perf_counter() - t
    train_rate = 1024 * p.n_steps * 40 / (timed[50] - timed[10]) / 1e6
    print("ppo training env steps/s (M):", round(train_rate, 3))
    cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    out = {"rollout": rows, "ppo_msteps_s": train_rate, "machine": cpu or platform.processor(),
           "device": str(jax.devices()[0]), "jax": jax.__version__}
    (ROOT / "results" / "bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
