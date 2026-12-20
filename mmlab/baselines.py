"""Closed-form market makers.

* Cartea-Jaimungal (CJ): the exact optimum of the objective in `env.step` when
  the market is the classic one (Brownian midprice, Poisson flow, exponential
  fills). Its value function solves a linear ODE system, omega' = A omega, so
  h(t, q) = log(omega(t)_q) / kappa  with  omega(t) = expm(A (T - t)) z
  (Cartea, Jaimungal and Penalva 2015, eq. 10.11).
* Avellaneda-Stoikov (AS, 2008): the classic asymptotic formula.

Both only look at (inventory, time). That is the point of the study: they are
optimal for the textbook market and blind to everything else.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
from scipy.linalg import expm

from .env import Params, State, dt

LARGE_DEPTH = 1e4  # quote so far away it never fills


def cj_table(p: Params) -> np.ndarray:
    """h(t_k, q) for every step k and inventory q in [-Q, Q]. Shape (n_steps, 2Q+1)."""
    q_max = int(p.max_inventory)
    qs = np.arange(-q_max, q_max + 1)
    n = len(qs)
    lam = p.base_intensity * np.exp(-1.0)
    a = np.zeros((n, n))
    for i, q in enumerate(qs):
        a[i, i] = -p.running_penalty * p.fill_exponent * q**2
        if q < q_max:  # a bid fill moves q -> q + 1
            a[i, i + 1] = lam
        if q > -q_max:  # an ask fill moves q -> q - 1
            a[i, i - 1] = lam
    z = np.exp(-p.terminal_penalty * p.fill_exponent * qs.astype(float) ** 2)
    h = dt(p)
    rows = [np.log(expm(a * (p.terminal_time - k * h)) @ z) / p.fill_exponent for k in range(p.n_steps)]
    return np.asarray(rows, dtype=np.float64)


def cj_value(p: Params) -> float:
    """The expected objective of the optimal policy from (t=0, q=0)."""
    return float(cj_table(p)[0, int(p.max_inventory)])


def make_cj_policy(p: Params):
    table = jnp.asarray(cj_table(p), jnp.float32)
    q_max = int(p.max_inventory)
    inv_kappa = 1.0 / p.fill_exponent

    def policy(p_: Params, s: State, key=None):
        k = jnp.clip(s.step, 0, table.shape[0] - 1)
        i = jnp.clip(s.inventory.astype(jnp.int32) + q_max, 0, 2 * q_max)
        row = table[k]
        h0 = row[i]
        up = row[jnp.minimum(i + 1, 2 * q_max)]
        down = row[jnp.maximum(i - 1, 0)]
        bid = jnp.where(i < 2 * q_max, inv_kappa - up + h0, LARGE_DEPTH)
        ask = jnp.where(i > 0, inv_kappa - down + h0, LARGE_DEPTH)
        return jnp.stack([bid, ask])

    return policy


def make_cj_alpha_policy(p: Params):
    """Cartea-Jaimungal with short-term alpha (Cartea, Jaimungal and Ricci 2014).

    The market here has a drift alpha that mean-reverts at rate zeta and jumps
    by +eps on every buy market order and -eps on every sell. Expanding the
    value function to first order in alpha,

        h(t, alpha, q) = h0(t, q) + alpha * q * l(t),   l(t) = (1 - exp(-zeta (T - t))) / zeta,

    and noting that the order that fills a quote also moves alpha, the optimal
    depths are the classic ones plus two terms:

        bid = bid_CJ - (alpha - eps) * l(t)
        ask = ask_CJ + (alpha + eps) * l(t)

    `alpha * l` leans the quotes with the expected drift; `eps * l` widens both
    sides to charge for the adverse move each fill brings. It reads the true
    alpha from the state, so it gets the same information as the full-state
    network. The expansion is first order, so it is a strong baseline, not the
    exact optimum.
    """
    base = make_cj_policy(p)
    zeta, eps, T = p.alpha_mean_reversion, p.alpha_jump, p.terminal_time

    def policy(p_: Params, s: State, key=None):
        d = base(p_, s, key)
        ell = (1.0 - jnp.exp(-zeta * (T - s.time))) / zeta
        bid = jnp.where(d[0] < LARGE_DEPTH, d[0] - (s.alpha - eps) * ell, LARGE_DEPTH)
        ask = jnp.where(d[1] < LARGE_DEPTH, d[1] + (s.alpha + eps) * ell, LARGE_DEPTH)
        return jnp.stack([bid, ask])

    return policy


def make_as_policy(p: Params, risk_aversion: float = 0.1):
    g, k, sigma, T = risk_aversion, p.fill_exponent, p.volatility, p.terminal_time

    def policy(p_: Params, s: State, key=None):
        tau = T - s.time
        reservation_shift = s.inventory * g * sigma**2 * tau
        spread = g * sigma**2 * tau + 2.0 / g * jnp.log1p(g / k)
        return jnp.stack([reservation_shift + spread / 2, -reservation_shift + spread / 2])

    return policy


def make_fixed_policy(depth: float):
    def policy(p_: Params, s: State, key=None):
        return jnp.array([depth, depth], jnp.float32)

    return policy
