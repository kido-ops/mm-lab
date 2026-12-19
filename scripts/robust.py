"""Robustness: specialists vs a generalist trained on randomised markets.

The generalist sees a fresh market at every episode: volatility of volatility,
Hawkes excitation, informed-flow impact and news jumps are each drawn at random
(domain randomisation, in the spirit of robust RL for market making,
Spooner & Savani 2020). It sees the full state, so it can tell the markets
apart. We then test it, the formula and every specialist from the study on
each regime, plus two stress markets nobody trained on.

    python scripts/robust.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmlab.baselines import make_cj_policy  # noqa: E402
from mmlab.env import Params  # noqa: E402
from mmlab.evaluate import compare  # noqa: E402
from mmlab.ppo import Config, make_policy, train  # noqa: E402
from study import BASE, REGIMES, effective_intensity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

STRESS = {
    "stress_informed": {"alpha_jump": 2.0, "hawkes_jump": 40.0},
    "stress_turbulent": {"vol_of_vol": 6.0, "news_rate": 10.0, "news_size": 4.0, "alpha_jump": 1.5},
}


def sampler(key):
    k = jax.random.split(key, 5)
    on = lambda kk: (jax.random.uniform(kk) < 0.5).astype(jnp.float32)  # noqa: E731
    u = lambda kk, hi: jax.random.uniform(kk, minval=0.0, maxval=hi)  # noqa: E731
    ks = jax.random.split(k[4], 4)
    p = BASE._replace(n_steps=0)
    p = jax.tree.map(lambda x: jnp.asarray(x, jnp.float32), p)
    return p._replace(
        vol_of_vol=on(k[0]) * u(ks[0], 5.0),
        hawkes_jump=on(k[1]) * u(ks[1], 35.0),
        alpha_jump=on(k[2]) * u(ks[2], 1.5),
        news_rate=on(k[3]) * 5.0,
        news_size=on(k[3]) * u(ks[3], 4.0),
    )


def load_net(path: Path):
    z = np.load(path)
    net = {"actor": [], "critic": [], "log_std": jnp.asarray(z["log_std"])}
    for part in ("actor", "critic"):
        i = 0
        while f"{part}.{i}.w" in z:
            net[part].append({"w": jnp.asarray(z[f"{part}.{i}.w"]), "b": jnp.asarray(z[f"{part}.{i}.b"])})
            i += 1
    return net


def main():
    t0 = time.time()
    cfg = Config(num_envs=1024, updates=400)
    net, hist = train(BASE, cfg, seed=1, params_sampler=sampler)
    generalist = make_policy(net, cfg)
    from study import save_net

    save_net(net, ROOT / "results" / "nets" / "generalist-rl_full-s1.npz")
    print(f"trained generalist in {time.time() - t0:.0f}s", flush=True)

    tests = {**REGIMES, **STRESS}
    out = {"training_curve": [round(float(x), 3) for x in hist], "markets": {}}
    full_cfg = Config(features=tuple(range(6)))
    for name, over in tests.items():
        p = BASE._replace(**over)
        agents = {"cj": make_cj_policy(p._replace(base_intensity=effective_intensity(p))), "generalist": generalist}
        spec = ROOT / "results" / "nets" / f"{name}-rl_full-s0.npz"
        if spec.exists():
            agents["specialist"] = make_policy(load_net(spec), full_cfg)
        classic = ROOT / "results" / "nets" / "classic-rl_full-s0.npz"
        if classic.exists() and name != "classic":
            agents["classic_rl"] = make_policy(load_net(classic), full_cfg)
        table, _ = compare(p, agents, n=20_000, ref="cj")
        out["markets"][name] = {"params": over, "stress": name in STRESS, "agents": table}
        print(name, {k: round(v["objective"]["mean"], 2) for k, v in table.items()}, flush=True)
    (ROOT / "results" / "robust.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
