"""A market-making environment in pure JAX.

This is a functional port of the limit-order market-making setting of mbt_gym
(Jerome, Sanchez-Betancourt, Savani and Herdegen, ICAIF 2023). The upstream
library steps NumPy arrays through Python objects. Here one step is a pure
function of (params, state, action, key), so a whole episode is a `lax.scan`
and thousands of markets run at once under `vmap` and `jit`.

The dynamics unify the upstream models into one parameterised market. Every
extra effect is switched off by a zero parameter, so the classic
Avellaneda-Stoikov / Cartea-Jaimungal market is the special case

    vol_of_vol = 0, hawkes_jump = 0, alpha_vol = 0, alpha_jump = 0, news_rate = 0.

Because the parameters are a pytree of floats, `vmap` can also run a batch of
*different* markets, which is what domain randomisation and the adversary use.

Discretisation follows mbt_gym so the two agree in distribution: in each step
of length dt a sell (buy) market order arrives with probability lambda * dt,
and it fills the agent's bid (ask) with probability exp(-kappa * depth).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp


class Params(NamedTuple):
    """Market and objective parameters. All floats, so the tuple is vmappable."""

    # Episode
    terminal_time: float = 1.0
    n_steps: int = 200  # static: used as a Python int by the episode scan
    initial_price: float = 100.0
    max_inventory: float = 20.0
    # Midprice: arithmetic diffusion with stochastic variance (Heston-type).
    volatility: float = 2.0  # sqrt of the long-run variance, in price units
    vol_mean_reversion: float = 3.0
    vol_of_vol: float = 0.0  # 0 = constant volatility
    vol_correlation: float = -0.5
    # Short-term alpha (Cartea-Jaimungal-Ricci): order flow moves the drift.
    alpha_mean_reversion: float = 10.0
    alpha_vol: float = 0.0
    alpha_jump: float = 0.0  # drift jump per market order, buy +, sell -
    # News: compound Poisson jumps in the midprice, symmetric size.
    news_rate: float = 0.0
    news_size: float = 0.0
    # Order flow: Hawkes intensities with an exponential kernel.
    base_intensity: float = 100.0  # per unit time, each side
    hawkes_jump: float = 0.0  # 0 = Poisson
    hawkes_decay: float = 60.0
    # Fills
    fill_exponent: float = 1.5  # kappa
    max_depth: float = 3.0700512  # -log(0.01) / 1.5, the upstream default
    # Objective (Cartea-Jaimungal, as mbt_gym's CjMmCriterion)
    running_penalty: float = 0.01  # phi
    terminal_penalty: float = 0.001  # alpha


class State(NamedTuple):
    cash: jax.Array
    inventory: jax.Array
    time: jax.Array
    price: jax.Array
    variance: jax.Array
    alpha: jax.Array
    intensity_bid: jax.Array  # arrivals of sell market orders (hit the bid)
    intensity_ask: jax.Array  # arrivals of buy market orders (lift the ask)
    step: jax.Array


class StepInfo(NamedTuple):
    pnl: jax.Array  # mark-to-market change
    fill_bid: jax.Array
    fill_ask: jax.Array
    arrival_bid: jax.Array
    arrival_ask: jax.Array


def dt(p: Params):
    return p.terminal_time / p.n_steps


def reset(p: Params) -> State:
    f = jnp.float32
    return State(
        cash=f(0.0),
        inventory=f(0.0),
        time=f(0.0),
        price=f(p.initial_price),
        variance=f(p.volatility**2),
        alpha=f(0.0),
        intensity_bid=f(p.base_intensity),
        intensity_ask=f(p.base_intensity),
        step=jnp.int32(0),
    )


def step(p: Params, s: State, action: jax.Array, key: jax.Array):
    """Advance one dt. `action` is (bid depth, ask depth) in price units.

    Returns (next_state, reward, info). The reward is the Cartea-Jaimungal
    criterion split over the episode as in mbt_gym's CjMmCriterion, so the
    episode sum is  PnL - phi * sum q^2 dt - alpha * q_T^2  (q_0 = 0).
    """
    h = dt(p)
    k_arr, k_fill, k_z, k_news, k_news_sign = jax.random.split(key, 5)

    # Order arrivals at the current intensities.
    u_arr = jax.random.uniform(k_arr, (2,))
    arr_bid = (u_arr[0] < s.intensity_bid * h).astype(jnp.float32)
    arr_ask = (u_arr[1] < s.intensity_ask * h).astype(jnp.float32)

    # Fills, blocked at the inventory limit.
    depth = jnp.asarray(action, jnp.float32)
    fill_prob = jnp.clip(jnp.exp(-p.fill_exponent * depth), 0.0, 1.0)
    u_fill = jax.random.uniform(k_fill, (2,))
    can_buy = (s.inventory < p.max_inventory).astype(jnp.float32)
    can_sell = (s.inventory > -p.max_inventory).astype(jnp.float32)
    fill_bid = arr_bid * (u_fill[0] < fill_prob[0]) * can_buy
    fill_ask = arr_ask * (u_fill[1] < fill_prob[1]) * can_sell

    # Agent's book: buy at price - bid depth, sell at price + ask depth.
    inventory = s.inventory + fill_bid - fill_ask
    cash = s.cash - fill_bid * (s.price - depth[0]) + fill_ask * (s.price + depth[1])

    # Midprice with stochastic variance, short-term alpha and news jumps.
    z = jax.random.normal(k_z, (3,))
    z_var = p.vol_correlation * z[0] + jnp.sqrt(1.0 - p.vol_correlation**2) * z[1]
    sqrt_v = jnp.sqrt(jnp.maximum(s.variance, 0.0))
    news = (jax.random.uniform(k_news) < p.news_rate * h).astype(jnp.float32)
    news_sign = jnp.where(jax.random.uniform(k_news_sign) < 0.5, -1.0, 1.0)
    price = s.price + s.alpha * h + sqrt_v * jnp.sqrt(h) * z[0] + news * news_sign * p.news_size
    # Full-truncation Euler keeps the variance non-negative.
    variance = jnp.maximum(
        s.variance
        + p.vol_mean_reversion * (p.volatility**2 - jnp.maximum(s.variance, 0.0)) * h
        + p.vol_of_vol * sqrt_v * jnp.sqrt(h) * z_var,
        0.0,
    )
    # Buy market orders push the drift up, sell orders push it down.
    alpha = (
        s.alpha
        - p.alpha_mean_reversion * s.alpha * h
        + p.alpha_vol * jnp.sqrt(h) * z[2]
        + p.alpha_jump * (arr_ask - arr_bid)
    )
    # Self-exciting order flow (Hawkes, exponential kernel).
    intensity_bid = s.intensity_bid + p.hawkes_decay * (p.base_intensity - s.intensity_bid) * h + p.hawkes_jump * arr_bid
    intensity_ask = s.intensity_ask + p.hawkes_decay * (p.base_intensity - s.intensity_ask) * h + p.hawkes_jump * arr_ask

    nxt = State(
        cash=cash,
        inventory=inventory,
        time=s.time + h,
        price=price,
        variance=variance,
        alpha=alpha,
        intensity_bid=intensity_bid,
        intensity_ask=intensity_ask,
        step=s.step + 1,
    )
    pnl = (cash + inventory * price) - (s.cash + s.inventory * s.price)
    # The terminal penalty alpha * q_T^2 is paid as it accrues, alpha * d(q^2),
    # which sums to the same total but gives a denser learning signal.
    reward = pnl - h * p.running_penalty * inventory**2 - p.terminal_penalty * (inventory**2 - s.inventory**2)
    return nxt, reward, StepInfo(pnl, fill_bid, fill_ask, arr_bid, arr_ask)


def observe(p: Params, s: State) -> jax.Array:
    """The full Markov state, scaled to O(1), for learning agents."""
    return jnp.stack(
        [
            s.inventory / p.max_inventory,
            s.time / p.terminal_time,
            jnp.sqrt(jnp.maximum(s.variance, 0.0)) / p.volatility - 1.0,
            s.alpha / (p.volatility * 5.0),
            s.intensity_bid / p.base_intensity - 1.0,
            s.intensity_ask / p.base_intensity - 1.0,
        ]
    )


OBS_DIM = 6


def rollout(p: Params, policy, key: jax.Array):
    """Run one episode. `policy(p, state, key) -> depths`.

    Returns per-step arrays (rewards, info, states before each step).
    `p.n_steps` must be a concrete Python int.
    """

    def body(s, k):
        k_pol, k_env = jax.random.split(k)
        a = policy(p, s, k_pol)
        s2, r, info = step(p, s, a, k_env)
        return s2, (r, info, s, a)

    keys = jax.random.split(key, p.n_steps)
    final, (rewards, info, states, actions) = jax.lax.scan(body, reset(p), keys)
    return final, rewards, info, states, actions
