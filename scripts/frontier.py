"""Risk-return frontier: sweep the inventory penalty phi in the informed-flow market.

Every agent optimises the same objective, PnL - phi * sum q^2 dt - alpha q_T^2.
Raising phi trades expected P&L for lower risk. For each phi we train a
full-state network and compare it with both formulas, so the plot shows
whether the network sits on a better mean-risk curve or just takes more risk.

    python scripts/frontier.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmlab.baselines import make_cj_alpha_policy, make_cj_policy  # noqa: E402
from mmlab.evaluate import compare  # noqa: E402
from mmlab.ppo import Config, make_policy, train  # noqa: E402
from study import BASE, REGIMES, effective_intensity, save_net  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PHIS = [0.002, 0.005, 0.01, 0.02, 0.05]
REGIME = "adverse_selection"


def main():
    out_path = ROOT / "results" / "frontier.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {"regime": REGIME, "points": {}}
    for phi in PHIS:
        if str(phi) in out["points"]:
            continue
        t0 = time.time()
        p = BASE._replace(**REGIMES[REGIME], running_penalty=phi)
        cfg = Config(num_envs=1024, updates=250)
        net, _ = train(p, cfg, seed=0)
        save_net(net, ROOT / "results" / "nets" / f"frontier-phi{phi}-s0.npz")
        pc = p._replace(base_intensity=effective_intensity(p))
        agents = {"cj": make_cj_policy(pc), "cj_alpha": make_cj_alpha_policy(pc), "rl_full": make_policy(net, cfg)}
        table, _ = compare(p, agents, n=20_000, ref="cj")
        out["points"][str(phi)] = {
            name: {
                "pnl_mean": r["pnl"]["mean"],
                "pnl_sd": r["pnl"]["sd"],
                "objective": r["objective"]["mean"],
                "cvar5": r["cvar5"],
                "inventory_abs_mean": r["inventory_abs_mean"],
            }
            for name, r in table.items()
        }
        out_path.write_text(json.dumps(out, indent=1))
        print(phi, {k: round(v["pnl_mean"], 2) for k, v in out["points"][str(phi)].items()}, f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
