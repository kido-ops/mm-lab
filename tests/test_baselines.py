"""The alpha-aware formula reduces to the classic one when there is no alpha."""

import jax
import jax.numpy as jnp
import numpy as np

from mmlab.baselines import make_cj_alpha_policy, make_cj_policy
from mmlab.env import Params, reset


def test_cj_alpha_equals_cj_without_alpha():
    p = Params()
    s = reset(p)._replace(inventory=jnp.float32(3.0), step=jnp.int32(50), time=jnp.float32(0.25))
    np.testing.assert_allclose(make_cj_alpha_policy(p)(p, s), make_cj_policy(p)(p, s), rtol=0, atol=1e-6)


def test_cj_alpha_leans_with_drift_and_charges_for_informed_flow():
    p = Params(alpha_jump=1.0)
    s = reset(p)._replace(alpha=jnp.float32(2.0))
    base = np.asarray(make_cj_policy(p)(p, s))
    bid, ask = np.asarray(make_cj_alpha_policy(p)(p, s))
    # positive drift: buy more eagerly (tighter bid), sell more reluctantly (wider ask)
    assert bid < base[0] and ask > base[1]
    # with zero drift, both sides widen by the same adverse-selection premium
    s0 = reset(p)
    b0 = np.asarray(make_cj_policy(p)(p, s0))
    d = np.asarray(make_cj_alpha_policy(p)(p, s0)) - b0
    assert d[0] > 0 and abs(d[0] - d[1]) < 1e-6
    jax.clear_caches()
