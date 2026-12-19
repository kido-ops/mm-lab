"""PPO for the market maker, entirely in JAX.

Data collection, advantage estimation and the gradient updates all run inside
one jitted `lax.scan`, so a training run never returns to Python between
updates (the PureJaxRL pattern). Thousands of markets are simulated at once.

The policy is a small ReLU MLP. ReLU, not tanh, so the same network can later
run inside Mercury's C++ engine with bit-identical results on native and
WebAssembly (no libm calls).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .env import OBS_DIM, Params, State, observe, reset, step


@dataclass(frozen=True)
class Config:
    num_envs: int = 2048
    updates: int = 300
    hidden: int = 64
    lr: float = 3e-4
    epochs: int = 4
    minibatches: int = 8
    clip: float = 0.2
    gae_lambda: float = 0.95
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    reward_scale: float = 0.1
    init_log_std: float = -1.0
    max_grad_norm: float = 0.5
    # Which observation features the agent sees (indices into env.observe).
    features: tuple = field(default=tuple(range(OBS_DIM)))


# --- a tiny MLP without dependencies -------------------------------------------------


def _dense(key, n_in, n_out, scale):
    w = jax.random.orthogonal(key, max(n_in, n_out))[:n_in, :n_out] * scale
    return {"w": w.astype(jnp.float32), "b": jnp.zeros((n_out,), jnp.float32)}


def init_mlp(key, sizes, out_scale):
    keys = jax.random.split(key, len(sizes) - 1)
    layers = []
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        last = i == len(sizes) - 2
        layers.append(_dense(keys[i], a, b, out_scale if last else np.sqrt(2.0)))
    return layers


def mlp(layers, x):
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if i < len(layers) - 1:
            x = jax.nn.relu(x)
    return x


def init_params(key, cfg: Config):
    k1, k2 = jax.random.split(key)
    n = len(cfg.features)
    return {
        "actor": init_mlp(k1, [n, cfg.hidden, cfg.hidden, 2], 0.01),
        "critic": init_mlp(k2, [n, cfg.hidden, cfg.hidden, 1], 1.0),
        "log_std": jnp.full((2,), cfg.init_log_std, jnp.float32),
    }


# --- policy --------------------------------------------------------------------------


def features(p: Params, s: State, cfg: Config):
    return observe(p, s)[jnp.asarray(cfg.features)]


def to_depth(p: Params, raw):
    """Map an unbounded output to a depth in [0, max_depth]."""
    return p.max_depth * jax.nn.sigmoid(raw)


def make_policy(net, cfg: Config):
    """Deterministic policy (the mean action) for evaluation."""

    def policy(p: Params, s: State, key=None):
        return to_depth(p, mlp(net["actor"], features(p, s, cfg)))

    return policy


class Transition(NamedTuple):
    obs: jax.Array
    raw: jax.Array
    logp: jax.Array
    value: jax.Array
    reward: jax.Array
    done: jax.Array


def _logp(mean, log_std, raw):
    z = (raw - mean) / jnp.exp(log_std)
    return jnp.sum(-0.5 * z**2 - log_std - 0.5 * jnp.log(2 * jnp.pi), axis=-1)


def train(p: Params, cfg: Config, seed: int = 0, params_sampler=None):
    """Train a market maker. Returns (network, history of mean episode objective).

    `params_sampler(key) -> Params`, if given, draws a fresh market for every
    environment at every episode start (domain randomisation / an adversary).
    """
    n_steps = p.n_steps
    batch = cfg.num_envs * n_steps
    mb = batch // cfg.minibatches
    opt = optax.chain(
        optax.clip_by_global_norm(cfg.max_grad_norm),
        optax.adam(optax.linear_schedule(cfg.lr, cfg.lr * 0.1, cfg.updates * cfg.epochs * cfg.minibatches)),
    )
    key = jax.random.PRNGKey(seed)
    key, k_init = jax.random.split(key)
    net = init_params(k_init, cfg)
    opt_state = opt.init(net)

    def sample_markets(k):
        if params_sampler is None:
            return jax.tree.map(lambda x: jnp.broadcast_to(jnp.asarray(x, jnp.float32), (cfg.num_envs,)), p._replace(n_steps=0))
        return jax.vmap(params_sampler)(jax.random.split(k, cfg.num_envs))

    def env_step_fn(pp, s, a, k):
        return step(pp._replace(n_steps=n_steps), s, a, k)

    def collect(net, k):
        k_mk, k_run = jax.random.split(k)
        markets = sample_markets(k_mk)
        states = jax.vmap(lambda pp: reset(pp._replace(n_steps=n_steps)))(markets)

        def body(carry, kk):
            states = carry
            obs = jax.vmap(lambda pp, s: features(pp._replace(n_steps=n_steps), s, cfg))(markets, states)
            mean = mlp(net["actor"], obs)
            value = mlp(net["critic"], obs)[:, 0]
            k_a, k_e = jax.random.split(kk)
            raw = mean + jnp.exp(net["log_std"]) * jax.random.normal(k_a, mean.shape)
            logp = _logp(mean, net["log_std"], raw)
            depth = jax.vmap(lambda pp, r: to_depth(pp, r))(markets, raw)
            nxt, reward, _ = jax.vmap(env_step_fn)(markets, states, depth, jax.random.split(k_e, cfg.num_envs))
            done = (nxt.step == n_steps).astype(jnp.float32)
            return nxt, Transition(obs, raw, logp, value, reward * cfg.reward_scale, done)

        _, traj = jax.lax.scan(body, states, jax.random.split(k_run, n_steps))
        return traj  # leaves shaped (n_steps, num_envs, ...)

    def gae(traj):
        def body(carry, t):
            adv_next, v_next = carry
            nonterminal = 1.0 - t.done
            delta = t.reward + v_next * nonterminal - t.value
            adv = delta + cfg.gae_lambda * nonterminal * adv_next
            return (adv, t.value), adv

        zeros = jnp.zeros_like(traj.value[0])
        _, adv = jax.lax.scan(body, (zeros, zeros), traj, reverse=True)
        return adv, adv + traj.value

    def loss_fn(net, t: Transition, adv, ret):
        mean = mlp(net["actor"], t.obs)
        value = mlp(net["critic"], t.obs)[:, 0]
        logp = _logp(mean, net["log_std"], t.raw)
        ratio = jnp.exp(logp - t.logp)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        pg = -jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv).mean()
        v_clip = t.value + jnp.clip(value - t.value, -cfg.clip, cfg.clip)
        vf = 0.5 * jnp.maximum((value - ret) ** 2, (v_clip - ret) ** 2).mean()
        entropy = jnp.sum(net["log_std"] + 0.5 * jnp.log(2 * jnp.pi * jnp.e))
        return pg + cfg.value_coef * vf - cfg.entropy_coef * entropy

    def update(carry, k):
        net, opt_state = carry
        k_c, k_p = jax.random.split(k)
        traj = collect(net, k_c)
        adv, ret = gae(traj)
        objective = traj.reward.sum(axis=0).mean() / cfg.reward_scale
        flat = jax.tree.map(lambda x: x.reshape((batch,) + x.shape[2:]), (traj, adv, ret))

        def epoch(c, ke):
            perm = jax.random.permutation(ke, batch)
            shuffled = jax.tree.map(lambda x: x[perm].reshape((cfg.minibatches, mb) + x.shape[1:]), flat)

            def minibatch(c2, data):
                net, opt_state = c2
                t, a, r = data
                grads = jax.grad(loss_fn)(net, t, a, r)
                upd, opt_state = opt.update(grads, opt_state, net)
                return (optax.apply_updates(net, upd), opt_state), None

            c, _ = jax.lax.scan(minibatch, c, shuffled)
            return c, None

        (net, opt_state), _ = jax.lax.scan(epoch, (net, opt_state), jax.random.split(k_p, cfg.epochs))
        return (net, opt_state), objective

    run = jax.jit(lambda net, opt_state, k: jax.lax.scan(update, (net, opt_state), jax.random.split(k, cfg.updates)))
    (net, _), history = run(net, opt_state, key)
    return net, np.asarray(history)
