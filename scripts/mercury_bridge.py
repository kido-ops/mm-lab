"""Sim-to-market: train in the calibrated model, then trade inside Mercury.

1. Calibrate the model to Mercury (results/mercury_calibration.json).
2. Train PPO (inventory + time only) on the calibrated model.
3. Export the learned policy, the Cartea-Jaimungal optimum and a fixed quote
   to Mercury's policy format, and check the C++ evaluation matches JAX.
4. Run each policy in the same Mercury sessions and score every 10-minute
   episode with the model's objective. Compare with what the model predicted.

    python scripts/mercury_bridge.py [--updates 250] [--seeds 101,102,103,104]
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmlab import mercury  # noqa: E402
from mmlab.baselines import make_cj_policy, make_fixed_policy  # noqa: E402
from mmlab.env import Params, State, rollout  # noqa: E402
from mmlab.evaluate import compare, paired  # noqa: E402
from mmlab.ppo import Config, make_policy, train  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RISK_AVERSION = 0.002  # gamma; running penalty phi = gamma * sigma^2 / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--updates", type=int, default=250)
    ap.add_argument("--seeds", default="101,102,103,104,105,106")
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()
    out_dir = ROOT / "results" / "mercury"
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_path = ROOT / "results" / "mercury_calibration.json"
    cal = json.loads(cal_path.read_text()) if cal_path.exists() else mercury.calibrate()
    cal_path.write_text(json.dumps(cal, indent=1))
    p0, tick_scale = mercury.calibrated_params(cal)
    phi = RISK_AVERSION * p0.volatility**2 / 2
    p = p0._replace(running_penalty=float(phi), terminal_penalty=float(10 * phi), volatility=float(p0.volatility))
    print("model", p, "tick_scale", tick_scale, flush=True)

    cfg = Config(num_envs=1024, updates=args.updates, features=(0, 1))
    net_path = out_dir / "rl_net.pkl"
    if net_path.exists() and not args.retrain:
        net = pickle.loads(net_path.read_bytes())
        history = json.loads((out_dir / "rl_history.json").read_text())
    else:
        net, history = train(p, cfg, seed=0)
        net = jax.device_get(net)
        net_path.write_bytes(pickle.dumps(net))
        history = [float(x) for x in history]
        (out_dir / "rl_history.json").write_text(json.dumps(history))

    files = {
        "rl": out_dir / "rl.policy",
        "cj": out_dir / "cj.policy",
        "fixed": out_dir / "fixed.policy",
    }
    mercury.export_mlp(net, p, files["rl"], "rl")
    mercury.export_cj(p, files["cj"], "cj")
    mercury.export_fixed(1.0 / p.fill_exponent, files["fixed"], "fixed")

    # Export parity: C++ depths vs JAX depths on a grid.
    jax_policies = {"rl": make_policy(net, cfg), "cj": make_cj_policy(p)}
    parity = {}
    for name in ("rl", "cj"):
        worst = 0.0
        for q, t, bid, ask in mercury.probe(files[name]):
            s = State(
                cash=jnp.float32(0), inventory=jnp.float32(q), time=jnp.float32(t * p.terminal_time),
                price=jnp.float32(100), variance=jnp.float32(p.volatility**2), alpha=jnp.float32(0),
                intensity_bid=jnp.float32(p.base_intensity), intensity_ask=jnp.float32(p.base_intensity),
                step=jnp.int32(int(np.floor(t * p.n_steps))),
            )
            d = np.asarray(jax_policies[name](p, s))
            if bid < 1e3:
                worst = max(worst, abs(d[0] - bid))
            if ask < 1e3:
                worst = max(worst, abs(d[1] - ask))
        parity[name] = worst
    print("export parity (max |C++ - JAX| depth)", parity, flush=True)

    # What the model predicts...
    model_table, _ = compare(
        p, {"cj": make_cj_policy(p), "rl": jax_policies["rl"], "fixed": make_fixed_policy(1 / p.fill_exponent)}, ref="cj"
    )
    # Same P&L split inside the model: carry = sum q_t (S_{t+1} - S_t) over
    # Mercury-sized windows (here: every step). Zero in expectation, because the
    # model's midprice has no drift.
    for name, pol in (("cj", make_cj_policy(p)), ("rl", jax_policies["rl"])):
        def carry_one(key, pol=pol):
            _, _, _, states, _ = rollout(p, pol, key)
            q, s_ = states.inventory, states.price
            return (q[:-1] * (s_[1:] - s_[:-1])).sum()
        c = jax.jit(jax.vmap(carry_one))(jax.random.split(jax.random.PRNGKey(7), 20_000))
        model_table[name]["carry_pnl"] = float(c.mean())
        model_table[name]["edge_pnl"] = float(model_table[name]["pnl"]["mean"] - c.mean())
    # ...and what happens inside Mercury.
    seeds = tuple(int(s) for s in args.seeds.split(","))
    ep = mercury.evaluate([files["cj"], files["rl"], files["fixed"]], tick_scale, p, seeds=seeds)
    market = {}
    for name, rows in ep.items():
        obj, pnl = rows[:, 0], rows[:, 1]
        market[name] = {
            "objective": {"mean": float(obj.mean()), "se": float(obj.std(ddof=1) / np.sqrt(len(obj)))},
            "pnl": {"mean": float(pnl.mean()), "sd": float(pnl.std(ddof=1))},
            "sharpe": float(pnl.mean() / pnl.std(ddof=1)),
            "abs_q_mean": float(rows[:, 4].mean()),
            "clips_filled": float(rows[:, 3].mean()),
            "carry_pnl": float(rows[:, 5].mean()),
            "edge_pnl": float((rows[:, 1] - rows[:, 5]).mean()),
            "episodes": int(len(rows)),
            "vs_cj": None if name == "cj" else paired(obj, ep["cj"][:, 0]),
        }
    summary = {
        "calibration": {k: v for k, v in cal.items()},
        "model_params": {k: float(v) for k, v in p._asdict().items()},
        "tick_scale": tick_scale,
        "risk_aversion": RISK_AVERSION,
        "export_parity": parity,
        "model": {k: {kk: vv for kk, vv in v.items()} for k, v in model_table.items()},
        "mercury": market,
        "seeds": list(seeds),
        "training_curve": history,
    }
    (ROOT / "results" / "mercury_bridge.json").write_text(json.dumps(summary, indent=1, default=float))
    for name in ("cj", "rl", "fixed"):
        m, k = model_table[name], market[name]
        print(
            f"{name:6s} model {m['objective']['mean']:8.2f}  mercury {k['objective']['mean']:8.2f} ± {k['objective']['se']:.2f}"
            f"  sharpe {k['sharpe']:.3f}  |q| {k['abs_q_mean']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
