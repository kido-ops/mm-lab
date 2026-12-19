"""The misspecification study: when does a learned market maker beat the formula?

For each market regime we compare three agents on the same simulated episodes:

* cj      - the Cartea-Jaimungal optimum, calibrated to the regime's *average*
            order-arrival rate (the best a practitioner could do with the formula);
* rl_qt   - PPO that sees only inventory and time, like the formula;
* rl_full - PPO that also sees volatility, short-term alpha and flow intensity.

rl_qt - cj isolates what learning buys without extra information; rl_full -
rl_qt isolates what reading the state buys.

    python scripts/study.py [--quick] [--out results/study.json]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmlab.baselines import make_cj_policy  # noqa: E402
from mmlab.env import Params  # noqa: E402
from mmlab.evaluate import compare  # noqa: E402
from mmlab.ppo import Config, make_policy, train  # noqa: E402

BASE = Params()

REGIMES = {
    "classic": {},
    "stochastic_vol": {"vol_of_vol": 4.0, "vol_mean_reversion": 3.0},
    "clustered_flow": {"hawkes_jump": 30.0, "hawkes_decay": 60.0},
    "adverse_selection": {"alpha_jump": 1.0, "alpha_mean_reversion": 10.0},
    "news_jumps": {"news_rate": 5.0, "news_size": 3.0},
    "everything": {
        "vol_of_vol": 4.0,
        "hawkes_jump": 30.0,
        "alpha_jump": 1.0,
        "news_rate": 5.0,
        "news_size": 3.0,
    },
}

DESCRIPTIONS = {
    "classic": "The textbook market: Brownian price, Poisson order flow. The formula is optimal here.",
    "stochastic_vol": "Volatility itself wanders (Heston-type variance, vol of vol 4).",
    "clustered_flow": "Order flow is self-exciting (Hawkes, branching ratio 0.5): trades bring more trades.",
    "adverse_selection": "Order flow is informed: each buy pushes the short-term drift up, each sell down.",
    "news_jumps": "News jumps of 3 price units arrive about 5 times per episode.",
    "everything": "All four effects at once.",
}


def effective_intensity(p: Params) -> float:
    """Long-run arrival rate per side. Hawkes: mu / (1 - jump / decay)."""
    n = p.hawkes_jump / p.hawkes_decay if p.hawkes_decay > 0 else 0.0
    return p.base_intensity / (1.0 - n)


def save_net(net, path: Path):
    flat = {}
    for part in ("actor", "critic"):
        for i, layer in enumerate(net[part]):
            flat[f"{part}.{i}.w"] = np.asarray(layer["w"])
            flat[f"{part}.{i}.b"] = np.asarray(layer["b"])
    flat["log_std"] = np.asarray(net["log_std"])
    np.savez(path, **flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny run for smoke testing")
    ap.add_argument("--out", default="results/study.json")
    ap.add_argument("--regimes", default=",".join(REGIMES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    (root / "results" / "nets").mkdir(parents=True, exist_ok=True)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}

    base_cfg = Config(num_envs=64, updates=5) if args.quick else Config(num_envs=1024, updates=250)
    n_eval = 2000 if args.quick else 20_000

    for name in args.regimes.split(","):
        p = BASE._replace(**REGIMES[name])
        t0 = time.time()
        cj = make_cj_policy(p._replace(base_intensity=effective_intensity(p)))
        agents = {"cj": cj}
        curves = {}
        for tag, feats in (("rl_qt", (0, 1)), ("rl_full", tuple(range(6)))):
            cfg = Config(**{**base_cfg.__dict__, "features": feats})
            net, hist = train(p, cfg, seed=args.seed)
            agents[tag] = make_policy(net, cfg)
            curves[tag] = [round(float(x), 3) for x in hist]
            if not args.quick:
                save_net(net, root / "results" / "nets" / f"{name}-{tag}-s{args.seed}.npz")
        table, _ = compare(p, agents, n=n_eval, ref="cj")
        results[name] = {
            "description": DESCRIPTIONS[name],
            "params": {k: float(v) for k, v in REGIMES[name].items()},
            "cj_intensity": effective_intensity(p),
            "agents": table,
            "training_curves": curves,
            "config": {k: v for k, v in base_cfg.__dict__.items() if k != "features"},
            "seconds": round(time.time() - t0, 1),
        }
        out_path.write_text(json.dumps(results, indent=1))
        row = {k: round(v["objective"]["mean"], 2) for k, v in table.items()}
        print(name, row, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
