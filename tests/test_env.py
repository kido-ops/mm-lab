import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mmlab.baselines import cj_value, make_as_policy, make_cj_policy, make_fixed_policy
from mmlab.env import Params, reset, rollout, step

ROOT = Path(__file__).resolve().parents[1]
N = 50_000


def totals(p, policy, n=N, seed=0):
    f = jax.jit(jax.vmap(lambda k: rollout(p, policy, k)))
    final, rewards, info, states, actions = f(jax.random.split(jax.random.PRNGKey(seed), n))
    return np.asarray(rewards.sum(axis=1)), final, info


def test_cj_matches_its_value_function():
    p = Params()
    r, _, _ = totals(p, make_cj_policy(p))
    se = r.std() / np.sqrt(len(r))
    # Bernoulli-per-step arrivals differ slightly from continuous time.
    assert abs(r.mean() - cj_value(p)) < 0.5
    assert se < 0.05


def test_cj_is_best_on_classic_market():
    p = Params()
    keys = 0
    cj, _, _ = totals(p, make_cj_policy(p), seed=keys)
    av, _, _ = totals(p, make_as_policy(p), seed=keys)
    fx, _, _ = totals(p, make_fixed_policy(1 / p.fill_exponent), seed=keys)
    assert cj.mean() > av.mean() and cj.mean() > fx.mean()


def test_inventory_stays_inside_limits():
    p = Params(max_inventory=3.0)
    _, final, info = totals(p, make_fixed_policy(0.0), n=2000)
    inv = np.cumsum(np.asarray(info.fill_bid) - np.asarray(info.fill_ask), axis=1)
    assert inv.max() <= 3 and inv.min() >= -3


def test_same_key_same_episode():
    p = Params(vol_of_vol=0.8, hawkes_jump=40.0, alpha_jump=1.0, alpha_vol=1.0, news_rate=2.0, news_size=1.0)
    pol = make_cj_policy(p)
    a = rollout(p, pol, jax.random.PRNGKey(7))[1]
    b = rollout(p, pol, jax.random.PRNGKey(7))[1]
    assert jnp.array_equal(a, b)


def test_extensions_switch_off_cleanly():
    """With every extension at zero, variance, alpha and intensities never move."""
    p = Params()
    s = reset(p)
    for i in range(50):
        s, _, _ = step(p, s, jnp.array([0.5, 0.5]), jax.random.PRNGKey(i))
    assert float(s.variance) == pytest.approx(p.volatility**2)
    assert float(s.alpha) == 0.0
    assert float(s.intensity_bid) == pytest.approx(p.base_intensity)


def test_hawkes_mean_intensity():
    """Stationary Hawkes mean is mu / (1 - n), n = jump / decay (here 0.5)."""
    p = Params(hawkes_jump=30.0, hawkes_decay=60.0, n_steps=2000, terminal_time=10.0)
    _, _, info = totals(p, make_fixed_policy(1e4), n=2000)
    rate = np.asarray(info.arrival_bid)[:, 500:].mean() / (p.terminal_time / p.n_steps)
    assert rate == pytest.approx(p.base_intensity / (1 - 0.5), rel=0.05)


@pytest.mark.skipif(not (ROOT / "upstream" / "mbt_gym").exists(), reason="upstream mbt_gym not cloned")
def test_matches_original_mbt_gym():
    """Same market, same agents: our episode totals agree with the NumPy original."""
    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "upstream_ref.py")], capture_output=True, text=True, check=True
    )
    ref = json.loads(out.stdout)
    p = Params()
    for name, pol in [("cj", make_cj_policy(p)), ("as", make_as_policy(p))]:
        r, final, _ = totals(p, pol)
        se = np.hypot(ref[name]["se"], r.std() / np.sqrt(len(r)))
        assert abs(r.mean() - ref[name]["mean"]) < 4 * se, (name, r.mean(), ref[name])
        assert r.std() == pytest.approx(ref[name]["sd"], rel=0.05)
        assert float(np.asarray(final.inventory).std()) == pytest.approx(ref[name]["inv_final_sd"], rel=0.05)
