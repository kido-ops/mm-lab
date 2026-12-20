"""Collect results into site/data/results.json and export the policies the site draws.

Every number on the site is read from this file; nothing is typed by hand.

    python scripts/build_site.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from mmlab import mercury  # noqa: E402
from mmlab.env import Params  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def load(name):
    p = ROOT / "results" / name
    return json.loads(p.read_text()) if p.exists() else None


def net_from_npz(path: Path):
    z = np.load(path)
    net = {"actor": []}
    i = 0
    while f"actor.{i}.w" in z:
        net["actor"].append({"w": z[f"actor.{i}.w"], "b": z[f"actor.{i}.b"]})
        i += 1
    return net


def main():
    (SITE / "data").mkdir(parents=True, exist_ok=True)
    (SITE / "policies").mkdir(parents=True, exist_ok=True)
    study = load("study.json")
    robust = load("robust.json")
    bridge = load("mercury_bridge.json")
    bench = load("bench.json")

    # Policies drawn on the page: the classic-market pair, and the Mercury pair.
    p = Params()
    mercury.export_cj(p, SITE / "policies" / "classic-cj.policy", "classic-cj")
    npz = ROOT / "results" / "nets" / "classic-rl_qt-s0.npz"
    if npz.exists():
        mercury.export_mlp(net_from_npz(npz), p, SITE / "policies" / "classic-rl.policy", "classic-rl")
    for name in ("rl", "cj", "rl-adapted", "cj-adapted"):
        src = ROOT / "results" / "mercury" / f"{name}.policy"
        if src.exists():
            (SITE / "policies" / f"{name}.policy").write_text(src.read_text())

    # Policy explorer: the informed network of the adverse-selection regime and the
    # formulas it is compared with, evaluated in the browser.
    npz = ROOT / "results" / "nets" / "adverse_selection-rl_full-s0.npz"
    if npz.exists():
        from mmlab.baselines import cj_table
        from study import REGIMES

        pa = Params()._replace(**REGIMES["adverse_selection"])
        z = np.load(npz)
        layers, i = [], 0
        while f"actor.{i}.w" in z:
            layers.append({"w": np.round(z[f"actor.{i}.w"].astype(float), 6).tolist(), "b": np.round(z[f"actor.{i}.b"].astype(float), 6).tolist()})
            i += 1
        explorer = {
            "params": {k: float(getattr(pa, k)) for k in ("terminal_time", "max_inventory", "volatility", "alpha_mean_reversion",
                                                           "alpha_jump", "base_intensity", "fill_exponent", "max_depth")},
            "n_steps": pa.n_steps,
            "net": layers,
            "cj_table": np.round(cj_table(pa), 6).tolist(),
        }
        (SITE / "data" / "explorer.json").write_text(json.dumps(explorer, separators=(",", ":")))

    analysis = load("analysis.json")
    if analysis:  # keep only what the page draws
        keep = ("objective", "pnl", "sharpe", "vs_ref", "vs_cj_alpha", "cvar5", "drawdown_mean", "drawdown_p95",
                "inventory_abs_mean", "inventory_p95", "fills", "depth_mean")
        for m in analysis.values():
            m["agents"] = {k: {f: v[f] for f in keep if f in v} for k, v in m["agents"].items()}

    # Training-seed spread: the same study rerun with seeds 1 and 2 (seed 0 is study.json).
    seeds = None
    runs = [study, load("study_s1.json"), load("study_s2.json")]
    if all(runs):
        seeds = {
            r: {ag: [s[r]["agents"][ag]["vs_ref"] for s in runs] for ag in ("rl_qt", "rl_full")}
            for r in study if all(r in s for s in runs) and "vs_ref" in study[r]["agents"].get("rl_full", {})
        }

    # LLM strategist: drop the long reasoning text but keep every formula and score.
    llm = load("llm.json")
    if llm:
        for run in llm["runs"]:
            for r in run["rounds"]:
                r.pop("policy", None)
                if "train" in r:
                    r["train"] = {k: r["train"][k] for k in ("objective", "se", "clips_filled", "abs_q_mean")}

    out = {
        "built": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "analysis": analysis,
        "frontier": load("frontier.json"),
        "adapt": load("adapt.json"),
        "seeds": seeds,
        "llm": llm,
        "study": study,
        "robust": robust,
        "bridge": bridge,
        "bench": bench,
    }
    if bridge:
        out["bridge"] = {k: v for k, v in bridge.items()}
    (SITE / "data" / "results.json").write_text(json.dumps(out, default=float, separators=(",", ":")))
    print("wrote", SITE / "data" / "results.json", f"{(SITE / 'data' / 'results.json').stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
