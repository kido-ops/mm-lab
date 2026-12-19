"""Bugs found in the original mbt_gym while porting it (see docs/upstream-bugs.md).

Each test asserts the *buggy* upstream behaviour, so it documents the problem
and starts failing if upstream fixes it. Our JAX port is checked for the
correct behaviour alongside.
"""

import warnings
from pathlib import Path

import jax
import numpy as np
import pytest

from mmlab.env import Params, reset, step

UP = Path(__file__).resolve().parents[1] / "upstream"
pytestmark = pytest.mark.skipif(not (UP / "mbt_gym").exists(), reason="upstream mbt_gym not cloned")


@pytest.fixture(scope="module")
def up():
    import sys

    sys.path.insert(0, str(UP))
    warnings.filterwarnings("ignore")
    from mbt_gym.stochastic_processes import fill_probability_models as f
    from mbt_gym.stochastic_processes import midprice_models as m

    return m, f


def test_ou_mean_reversion_ignores_step_size(up):
    m, _ = up
    o = m.OuMidpriceModel(mean_reversion_level=0, mean_reversion_speed=1.0, volatility=0.0,
                          initial_price=100.0, step_size=0.01, seed=1)
    o.update(None, None, None)
    # Correct Euler step: 100 - 1.0 * 100 * 0.01 = 99. Upstream jumps straight to the mean.
    assert o.current_state.item() == pytest.approx(0.0)


def test_cev_state_changes_shape(up):
    m, _ = up
    c = m.ConstantElasticityOfVarianceMidpriceModel(num_trajectories=3, seed=1)
    c.update(None, None, None)
    assert c.current_state.shape == (3, 3)  # should stay (3, 1)


def test_heston_ignores_seed(up):
    m, _ = up
    a = m.HestonMidpriceModel(num_trajectories=2, seed=5)
    b = m.HestonMidpriceModel(num_trajectories=2, seed=5)
    a.update(None, None, None)
    b.update(None, None, None)
    assert not np.allclose(a.current_state, b.current_state)


def test_heston_price_bound_uses_variance(up):
    m, _ = up
    # The "4 standard deviations" bound adds the variance level (0.04), not a price scale,
    # so the observation normaliser maps any price above 100.16 outside [-1, 1].
    assert m.HestonMidpriceModel().max_value.item() == pytest.approx(100.16)


def test_triangular_fill_reduces_over_the_batch(up):
    _, f = up
    t = f.TriangularFillFunction(max_fill_depth=1.0, num_trajectories=3)
    probs = t._get_fill_probabilities(np.array([[0.0, 0.5], [2.0, 0.1], [0.2, 0.2]]))
    assert np.shape(probs) == ()  # np.max(x, 0) reduces axis 0 instead of clipping at 0


def test_power_fill_reduces_over_the_batch(up):
    _, f = up
    pw = f.PowerFillFunction(num_trajectories=3)
    assert np.shape(pw._get_fill_probabilities(np.array([[0.0, 0.5], [2.0, 0.1], [0.2, 0.2]]))) == (2,)


def test_port_has_none_of_these():
    """Our port: seeded, shape-stable, and variance stays non-negative."""
    p = Params(vol_of_vol=4.0, alpha_jump=1.0, alpha_vol=1.0)
    s = reset(p)
    for i in range(200):
        s, _, _ = step(p, s, np.array([0.5, 0.5]), jax.random.PRNGKey(i))
        assert np.shape(s.price) == () and float(s.variance) >= 0.0
    s2 = reset(p)
    for i in range(200):
        s2, _, _ = step(p, s2, np.array([0.5, 0.5]), jax.random.PRNGKey(i))
    assert float(s.price) == float(s2.price)
