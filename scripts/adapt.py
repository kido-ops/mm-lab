"""Sim-to-real: adapt the quoting rules inside Mercury itself.

The policies of section 05 were fitted to a calibrated model and then dropped
into Mercury, where both keep only about a third of the model's promised
profit. Here each rule gets a few interpretable knobs and those knobs are tuned
directly on Mercury's order book with the cross-entropy method (a
gradient-free optimiser), on training days that are never used for testing:

* learned network: a width shift (added to both output logits), an inventory
  sensitivity (scales the first-layer weights on inventory) and a skew gain
  (scales the output layer);
* formula: a width multiplier on 1/kappa and a skew multiplier on the value
  table h(t, q).

Training days: seeds 1-6. Test days: seeds 101-106, the same days section 05
reports. The model objective (P&L minus the inventory penalties) is scored on
every 10-minute episode, paired across policies.

    MERCURY_BUILD=~/mercury/build python scripts/adapt.py
"""

from __future__ import annotations

import copy
import json
import pickle
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmlab import mercury  # noqa: E402
from mmlab.baselines import cj_table  # noqa: E402
from mmlab.env import Params  # noqa: E402
from mmlab.evaluate import paired  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TRAIN = (1, 2, 3, 4, 5, 6)
TEST = (101, 102, 103, 104, 105, 106)
POP, ELITE, GENS = 16, 4, 10


def load_bridge():
    b = json.loads((ROOT / "results" / "mercury_bridge.json").read_text())
    mp = {k: (int(v) if k == "n_steps" else v) for k, v in b["model_params"].items()}
    return b, Params(**mp)


def write_rl(net, p, theta, path):
    width, inv_gain, skew_gain = theta
    n = copy.deepcopy(net)
    n["actor"][0]["w"] = np.array(n["actor"][0]["w"], dtype=np.float64)
    n["actor"][0]["w"][0, :] *= inv_gain  # row 0 = inventory input
    last = n["actor"][-1]
    last["w"] = np.array(last["w"], dtype=np.float64) * skew_gain
    last["b"] = np.array(last["b"], dtype=np.float64) + width
    mercury.export_mlp(n, p, path, "rl-adapted")


def write_cj(p, theta, path):
    width, skew = theta
    table = cj_table(p) * skew
    lines = ["mercury-quote-policy 1", "kind table", "name cj-adapted", f"q_max {p.max_inventory!r}",
             f"inv_kappa {float(width) / p.fill_exponent!r}", f"table {table.shape[0]} {table.shape[1]}"]
    lines += [" ".join(repr(float(x)) for x in row) for row in table]
    lines.append("end")
    Path(path).write_text("\n".join(lines) + "\n")


COLS = ("objective", "pnl", "q_end", "clips_filled", "abs_q_mean", "carry_pnl")


def score(files, tick_scale, p, seeds):
    """Per-episode rows (columns COLS) per policy file over `seeds`, one Mercury session per seed in parallel.

    Column 0 is the objective; the others are diagnostics and must never be averaged into it."""
    def one(s):
        return mercury.evaluate([str(f) for f in files], tick_scale, p, seeds=(s,))
    with ThreadPoolExecutor(len(seeds)) as ex:
        parts = list(ex.map(one, seeds))
    return {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}


def cem(writer, mu, sd, lo, hi, tick_scale, p, tmp, tag, rng):
    mu, sd = np.asarray(mu, float), np.asarray(sd, float)
    hist = []
    for g in range(GENS):
        cand = np.clip(mu + sd * rng.standard_normal((POP, len(mu))), lo, hi)
        cand[0] = mu  # keep the current mean in the population
        files = []
        for i, th in enumerate(cand):
            f = tmp / f"{tag}-g{g}-{i}.policy"
            writer(th, f)
            files.append(f)
        res = score(files, tick_scale, p, TRAIN)
        means = np.array([res[f.stem][:, 0].mean() for f in files])
        elite = cand[np.argsort(means)[-ELITE:]]
        mu, sd = elite.mean(axis=0), np.maximum(elite.std(axis=0), 0.02 * np.abs(mu) + 1e-3)
        hist.append({"gen": g, "best": float(means.max()), "mean_theta": mu.tolist(), "objective_at_mean": float(means[0])})
        print(tag, g, f"best {means.max():.2f} at-mean {means[0]:.2f}", np.round(mu, 3), flush=True)
    return mu, hist


def rl_from_log(path):
    """Resume: read the network's finished CEM run from its log."""
    hist = []
    for line in Path(path).read_text().splitlines():
        if line.startswith("rl "):
            g, rest = line[3:].split(" ", 1)
            best = float(rest.split("best ")[1].split()[0])
            at_mean = float(rest.split("at-mean ")[1].split()[0])
            theta = [float(x) for x in rest.split("[")[1].rstrip("]").split()]
            hist.append({"gen": int(g), "best": best, "mean_theta": theta, "objective_at_mean": at_mean})
    return np.array(hist[-1]["mean_theta"]), hist


def main():
    t0 = time.time()
    bridge, p = load_bridge()
    ts = bridge["tick_scale"]
    net = pickle.loads((ROOT / "results" / "mercury" / "rl_net.pkl").read_bytes())
    rng = np.random.default_rng(0)
    tmp = Path(tempfile.mkdtemp(prefix="adapt-"))

    if len(sys.argv) > 2 and sys.argv[1] == "--rl-log":
        rl_theta, rl_hist = rl_from_log(sys.argv[2])
        rng.standard_normal((GENS * POP, 3))  # keep the formula's random draws identical to a full run
    else:
        rl_theta, rl_hist = cem(lambda th, f: write_rl(net, p, th, f), [0.0, 1.0, 1.0], [0.6, 0.4, 0.3],
                                [-3, 0, 0.2], [3, 4, 3], ts, p, tmp, "rl", rng)
    cj_theta, cj_hist = cem(lambda th, f: write_cj(p, th, f), [1.0, 1.0], [0.3, 0.4],
                            [0.2, 0], [3, 4], ts, p, tmp, "cj", rng)

    out_dir = ROOT / "results" / "mercury"
    write_rl(net, p, rl_theta, out_dir / "rl-adapted.policy")
    write_cj(p, cj_theta, out_dir / "cj-adapted.policy")
    files = [out_dir / n for n in ("rl.policy", "cj.policy", "rl-adapted.policy", "cj-adapted.policy")]
    test = score(files, ts, p, TEST)
    train = score(files, ts, p, TRAIN)
    def summ(rows):
        x = rows[:, 0]
        out = {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x)))}
        out.update({c: float(rows[:, i].mean()) for i, c in enumerate(COLS) if i})
        out["edge_pnl"] = float((rows[:, 1] - rows[:, 5]).mean())
        return out
    out = {
        "train_seeds": TRAIN, "test_seeds": TEST, "pop": POP, "elite": ELITE, "gens": GENS,
        "rl": {"theta": rl_theta.tolist(), "knobs": ["width shift (logit)", "inventory gain", "skew gain"], "history": rl_hist},
        "cj": {"theta": cj_theta.tolist(), "knobs": ["width multiplier", "skew multiplier"], "history": cj_hist},
        "test": {k: summ(v) for k, v in test.items()},
        "train": {k: summ(v) for k, v in train.items()},
        "paired_test": {
            "rl_adapted_vs_rl": paired(test["rl-adapted"][:, 0], test["rl"][:, 0]),
            "cj_adapted_vs_cj": paired(test["cj-adapted"][:, 0], test["cj"][:, 0]),
            "rl_adapted_vs_cj_adapted": paired(test["rl-adapted"][:, 0], test["cj-adapted"][:, 0]),
            "rl_adapted_vs_cj": paired(test["rl-adapted"][:, 0], test["cj"][:, 0]),
        },
        "model_cj_objective": bridge["model"]["cj"]["objective"]["mean"],
        "seconds": round(time.time() - t0),
    }
    (ROOT / "results" / "adapt.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["test"], indent=1), json.dumps(out["paired_test"], indent=1))


if __name__ == "__main__":
    main()
