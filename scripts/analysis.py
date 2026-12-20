"""Second pass over the study: stronger baseline, several seeds, risk metrics.

For every regime (and the two stress markets) this evaluates, on the same
20,000 simulated episodes:

* cj        - the classic Cartea-Jaimungal formula (the study's reference);
* cj_alpha  - Cartea-Jaimungal with short-term alpha: reads the true drift,
              the same information the full-state network gets;
* rl_qt / rl_full for every trained seed, and the generalist.

It reports each network's gain over both formulas per seed, so a result is
only called a win if it holds across seeds, plus tail risk (CVaR 5%),
drawdown and inventory.

    python scripts/analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmlab.baselines import make_cj_alpha_policy, make_cj_policy  # noqa: E402
from mmlab.evaluate import compare, paired  # noqa: E402
from mmlab.ppo import Config, make_policy  # noqa: E402
from robust import STRESS, load_net  # noqa: E402
from study import BASE, REGIMES, effective_intensity  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
NETS = ROOT / "results" / "nets"
FEATS = {"rl_qt": (0, 1), "rl_full": tuple(range(6))}


def seeds_for(regime: str, tag: str):
    return sorted(int(f.stem.rsplit("-s", 1)[1]) for f in NETS.glob(f"{regime}-{tag}-s*.npz"))


def main():
    out = {}
    for name, over in {**REGIMES, **STRESS}.items():
        p = BASE._replace(**over)
        pc = p._replace(base_intensity=effective_intensity(p))
        agents = {"cj": make_cj_policy(pc), "cj_alpha": make_cj_alpha_policy(pc)}
        for tag, feats in FEATS.items():
            for s in seeds_for(name, tag):
                agents[f"{tag}-s{s}"] = make_policy(load_net(NETS / f"{name}-{tag}-s{s}.npz"), Config(features=feats))
        gen = NETS / "generalist-rl_full-s1.npz"
        if gen.exists():
            agents["generalist"] = make_policy(load_net(gen), Config(features=FEATS["rl_full"]))
        table, runs = compare(p, agents, n=20_000, ref="cj")
        for k, r in table.items():
            r["vs_cj_alpha"] = None if k == "cj_alpha" else paired(runs[k]["objective"], runs["cj_alpha"]["objective"])
        seeds = {}
        for tag in FEATS:
            keys = [k for k in table if k.startswith(tag + "-s")]
            if not keys:
                continue
            d_cj = [table[k]["vs_ref"]["diff"] for k in keys]
            d_ca = [table[k]["vs_cj_alpha"]["diff"] for k in keys]
            seeds[tag] = {
                "n": len(keys),
                "vs_cj": {"mean": float(np.mean(d_cj)), "min": float(np.min(d_cj)), "max": float(np.max(d_cj)),
                          "sd": float(np.std(d_cj, ddof=1)) if len(keys) > 1 else 0.0,
                          "all_significant_wins": all(table[k]["vs_ref"]["lo"] > 0 for k in keys),
                          "all_significant_losses": all(table[k]["vs_ref"]["hi"] < 0 for k in keys)},
                "vs_cj_alpha": {"mean": float(np.mean(d_ca)), "min": float(np.min(d_ca)), "max": float(np.max(d_ca)),
                                "all_significant_wins": all(table[k]["vs_cj_alpha"]["lo"] > 0 for k in keys),
                                "all_significant_losses": all(table[k]["vs_cj_alpha"]["hi"] < 0 for k in keys)},
            }
        out[name] = {"params": over, "stress": name in STRESS, "agents": table, "seeds": seeds}
        row = {k: round(v["objective"]["mean"], 2) for k, v in table.items()}
        print(name, row, {t: (round(v["vs_cj"]["min"], 2), round(v["vs_cj"]["max"], 2)) for t, v in seeds.items()}, flush=True)
    (ROOT / "results" / "analysis.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
