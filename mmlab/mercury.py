"""Bridge to Mercury, the C++ exchange simulator (github.com/kido-ops/mercury).

1. `calibrate` runs Mercury's agent-based market with one learner quoting a
   fixed depth, for a ladder of depths, and fits the model's reduced form to
   what it sees: per-decision fill probability  A exp(-kappa d)  and the mid's
   volatility.
2. `calibrated_params` turns that fit into `env.Params`, choosing the price
   unit so that kappa matches the textbook value (1.5 per unit).
3. `export_*` writes policies in Mercury's `mercury-quote-policy` text format.
4. `evaluate` runs every exported policy in the same Mercury market (same seed)
   and scores each 10-minute episode with the model's objective.

Mercury binaries are found via $MERCURY_BUILD (default ~/mercury/build).
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np

from .baselines import cj_table
from .env import Params

BUILD = Path(os.environ.get("MERCURY_BUILD", Path.home() / "mercury" / "build"))
TOOL = BUILD / "backend" / "sim" / "mercury_mm_lab"

SESSION_STEPS = 234_000  # one 6.5 h trading day at 100 ms per step
EPISODE_STEPS = 6_000  # 10 minutes = one model episode
REQUOTE = 30  # 3 s = one model step, so 200 steps per episode
CLIP = 50  # lots per quote = one unit of model inventory
TARGET_KAPPA = 1.5


def _run(args):
    out = subprocess.run([str(TOOL), *map(str, args)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def calibrate(seeds=(1, 2), steps=SESSION_STEPS, depths=(0, 2, 4, 6, 8, 12, 16, 24, 32, 48)):
    runs = [_run(["calibrate", steps, s, CLIP, *depths]) for s in seeds]
    rows = []
    for i, d in enumerate(depths):
        rs = [r["runs"][i] for r in runs]
        rows.append(
            {
                "depth": d,
                "p": float(np.mean([(r["p_bid"] + r["p_ask"]) / 2 for r in rs])),
                "p_bid": float(np.mean([r["p_bid"] for r in rs])),
                "p_ask": float(np.mean([r["p_ask"] for r in rs])),
                "sd_mid": float(np.mean([r["sd_mid_window"] for r in rs])),
                "adverse": float(np.mean([r["adverse_after_fill"] for r in rs])),
                "windows": int(sum(r["windows"] for r in rs)),
            }
        )
    d = np.array([r["depth"] for r in rows], float)
    p = np.array([r["p"] for r in rows], float)
    # Least squares on log p; weight each point by its binomial precision.
    n = np.array([r["windows"] for r in rows], float)
    w = n * p / (1 - p)
    X = np.stack([np.ones_like(d), -d], 1)
    coef = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (w * np.log(p)))
    A, kappa_tick = float(np.exp(coef[0])), float(coef[1])
    fit = A * np.exp(-kappa_tick * d)
    return {
        "rows": rows,
        "A": A,
        "kappa_per_tick": kappa_tick,
        "fit_max_abs_error": float(np.max(np.abs(fit - p))),
        "sd_mid_per_window_ticks": float(np.mean([r["sd_mid"] for r in rows])),
        "seeds": list(seeds),
        "steps": steps,
    }


def calibrated_params(cal: dict, **overrides) -> tuple[Params, float]:
    """Model parameters for Mercury, plus ticks per model price unit."""
    tick_scale = TARGET_KAPPA / cal["kappa_per_tick"]
    n_steps = EPISODE_STEPS // REQUOTE
    p = Params(
        n_steps=n_steps,
        base_intensity=cal["A"] * n_steps,  # lambda * dt = A
        fill_exponent=TARGET_KAPPA,
        max_depth=float(-np.log(0.01) / TARGET_KAPPA),
        volatility=cal["sd_mid_per_window_ticks"] * np.sqrt(n_steps) / tick_scale,
    )
    return p._replace(**overrides), tick_scale


# --- export ---------------------------------------------------------------------------


def _fmt(xs):
    return " ".join(repr(float(x)) for x in np.ravel(xs))


def export_mlp(net, p: Params, path: Path, name: str):
    """`net` must take features (0, 1): inventory / Q and time / T."""
    lines = ["mercury-quote-policy 1", "kind mlp", f"name {name}", f"q_max {p.max_inventory!r}", f"max_depth {p.max_depth!r}"]
    for layer in net["actor"]:
        w = np.asarray(layer["w"], np.float64)
        lines.append(f"layer {w.shape[0]} {w.shape[1]}")
        lines.append(_fmt(w))
        lines.append(_fmt(np.asarray(layer["b"], np.float64)))
    lines.append("end")
    Path(path).write_text("\n".join(lines) + "\n")


def export_cj(p: Params, path: Path, name: str = "cj"):
    table = cj_table(p)
    lines = [
        "mercury-quote-policy 1",
        "kind table",
        f"name {name}",
        f"q_max {p.max_inventory!r}",
        f"inv_kappa {1.0 / p.fill_exponent!r}",
        f"table {table.shape[0]} {table.shape[1]}",
        _fmt(table),
        "end",
    ]
    Path(path).write_text("\n".join(lines) + "\n")


def export_fixed(depth: float, path: Path, name: str = "fixed"):
    Path(path).write_text(f"mercury-quote-policy 1\nkind fixed\nname {name}\ndepth {depth!r}\nq_max 20\nend\n")


def probe(path: Path):
    out = subprocess.run([str(TOOL), "probe", str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


# --- evaluate ---------------------------------------------------------------------------


def evaluate(policy_files, tick_scale: float, p: Params, seeds=(101, 102, 103), steps=SESSION_STEPS):
    """Objective of every 10-minute episode, per policy, paired across policies."""
    per_policy = {}
    for s in seeds:
        res = _run(["evaluate", steps, s, CLIP, tick_scale, p.running_penalty, p.terminal_penalty, *policy_files])
        for pol in res["policies"]:
            name = Path(pol["file"]).stem
            per_policy.setdefault(name, []).extend(pol["episodes"])
    return {k: np.asarray(v) for k, v in per_policy.items()}
