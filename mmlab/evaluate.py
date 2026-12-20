"""Head-to-head evaluation with common random numbers.

Every agent faces the *same* simulated markets (same keys), so the difference
between two agents is measured on paired episodes and its standard error is
far smaller than either agent's own spread.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .env import Params, rollout


def run(p: Params, policy, n: int = 20_000, seed: int = 12345):
    f = jax.jit(jax.vmap(lambda k: rollout(p, policy, k)))
    final, rewards, info, states, actions = f(jax.random.split(jax.random.PRNGKey(seed), n))
    pnl = np.asarray(info.pnl.sum(axis=1))
    inv = np.asarray(states.inventory)
    path = np.cumsum(np.asarray(info.pnl), axis=1)
    drawdown = (np.maximum.accumulate(np.maximum(path, 0.0), axis=1) - path).max(axis=1)
    return {
        "drawdown": drawdown,
        "inventory": inv,
        "objective": np.asarray(rewards.sum(axis=1)),
        "pnl": pnl,
        "inventory_abs_mean": np.abs(inv).mean(axis=1),
        "final_inventory": np.asarray(final.inventory),
        "fills": np.asarray(info.fill_bid.sum(axis=1) + info.fill_ask.sum(axis=1)),
        "depth_mean": np.asarray(actions.mean(axis=(1, 2))),
    }


def summary(x: np.ndarray):
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "sd": float(x.std(ddof=1))}


def paired(a: np.ndarray, b: np.ndarray):
    """Mean of a - b with its paired standard error and a 95% interval."""
    d = a - b
    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
    return {"diff": m, "se": se, "lo": m - 1.96 * se, "hi": m + 1.96 * se}


def sharpe(pnl: np.ndarray):
    return float(pnl.mean() / pnl.std(ddof=1))


def cvar(pnl: np.ndarray, level: float = 0.05):
    """Expected P&L in the worst `level` share of episodes."""
    cut = np.quantile(pnl, level)
    return float(pnl[pnl <= cut].mean())


def compare(p: Params, agents: dict, n: int = 20_000, seed: int = 12345, ref: str | None = None):
    """Run every agent on the same markets. Returns a JSON-friendly dict."""
    runs = {name: run(p, pol, n, seed) for name, pol in agents.items()}
    ref = ref or next(iter(agents))
    out = {}
    for name, r in runs.items():
        out[name] = {
            "objective": summary(r["objective"]),
            "pnl": summary(r["pnl"]),
            "sharpe": sharpe(r["pnl"]),
            "inventory_abs_mean": float(r["inventory_abs_mean"].mean()),
            "fills": float(r["fills"].mean()),
            "depth_mean": float(r["depth_mean"].mean()),
            "cvar5": cvar(r["pnl"]),
            "drawdown_mean": float(r["drawdown"].mean()),
            "drawdown_p95": float(np.quantile(r["drawdown"], 0.95)),
            "inventory_p95": float(np.quantile(np.abs(r["inventory"]), 0.95)),
            "vs_ref": None if name == ref else paired(r["objective"], runs[ref]["objective"]),
        }
    return out, runs
