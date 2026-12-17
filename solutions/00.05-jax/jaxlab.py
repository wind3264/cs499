"""Reference solution for lab 00.05."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------------------
# Part 1: pure functions, explicit randomness, pytrees
# ---------------------------------------------------------------------------


def dropout(key: jax.Array, x: jax.Array, rate: float) -> jax.Array:
    if rate == 0.0:
        return x
    keep = jax.random.bernoulli(key, 1.0 - rate, x.shape)
    return jnp.where(keep, x / (1.0 - rate), 0.0)


def init_mlp(key: jax.Array, sizes: list[int]) -> list[dict]:
    params = []
    for k, (d_in, d_out) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        kw, kb = jax.random.split(k)
        bound = 1.0 / math.sqrt(d_in)
        params.append(
            {
                "w": jax.random.uniform(kw, (d_in, d_out), minval=-bound, maxval=bound),
                "b": jax.random.uniform(kb, (d_out,), minval=-bound, maxval=bound),
            }
        )
    return params


def mlp(params: list[dict], x: jax.Array) -> jax.Array:
    for layer in params[:-1]:
        x = jax.nn.relu(x @ layer["w"] + layer["b"])
    return x @ params[-1]["w"] + params[-1]["b"]


def tree_l2_norm(tree) -> jax.Array:
    return jnp.sqrt(sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(tree)))


# ---------------------------------------------------------------------------
# Part 2: grad, jit, vmap
# ---------------------------------------------------------------------------


def loss_fn(params: list[dict], x: jax.Array, y: jax.Array) -> jax.Array:
    logp = jax.nn.log_softmax(mlp(params, x))
    return -jnp.mean(jnp.take_along_axis(logp, y[:, None], axis=1))


def sgd_step(params: list[dict], x: jax.Array, y: jax.Array, lr: float):
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    params = jax.tree.map(lambda p, g: p - lr * g, params, grads)
    return params, loss


def per_example_grads(params: list[dict], x: jax.Array, y: jax.Array):
    def single(p, xi, yi):
        return jax.grad(loss_fn)(p, xi[None], yi[None])

    return jax.vmap(single, in_axes=(None, 0, 0))(params, x, y)


def per_example_grad_norms(params: list[dict], x: jax.Array, y: jax.Array) -> jax.Array:
    grads = per_example_grads(params, x, y)
    squares = jax.tree.map(lambda g: jnp.sum(g**2, axis=tuple(range(1, g.ndim))), grads)
    return jnp.sqrt(sum(jax.tree.leaves(squares)))


def clipped_mean_grad(params: list[dict], x: jax.Array, y: jax.Array, max_norm: float):
    grads = per_example_grads(params, x, y)
    norms = per_example_grad_norms(params, x, y)
    scale = jnp.minimum(1.0, max_norm / jnp.maximum(norms, 1e-12))  # (N,)

    def clip_and_average(g):
        return jnp.mean(g * scale.reshape((-1,) + (1,) * (g.ndim - 1)), axis=0)

    return jax.tree.map(clip_and_average, grads)


# ---------------------------------------------------------------------------
# Part 3: control flow under tracing
# ---------------------------------------------------------------------------


def piecewise(x: jax.Array) -> jax.Array:
    return jnp.where(x > 0, x**2, jnp.sin(x))


def rnn(W: jax.Array, U: jax.Array, h0: jax.Array, xs: jax.Array) -> jax.Array:
    def step(h, x):
        h = jnp.tanh(W @ h + U @ x)
        return h, h

    _, hs = jax.lax.scan(step, h0, xs)
    return hs


# ---------------------------------------------------------------------------
# Part 4: Adam and a full training run
# ---------------------------------------------------------------------------


def adam_init(params):
    zeros = jax.tree.map(jnp.zeros_like, params)
    return {"m": zeros, "v": zeros, "t": jnp.zeros((), jnp.int32)}


def adam_update(params, grads, state, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    t = state["t"] + 1
    m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g, state["m"], grads)
    v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g**2, state["v"], grads)
    m_hat_scale = 1 / (1 - b1**t)
    v_hat_scale = 1 / (1 - b2**t)
    params = jax.tree.map(
        lambda p, m, v: p - lr * (m * m_hat_scale) / (jnp.sqrt(v * v_hat_scale) + eps), params, m, v
    )
    return params, {"m": m, "v": v, "t": t}


def make_spirals(n_per_class: int, n_classes: int = 3, noise: float = 0.2, seed: int = 0):
    rng = np.random.default_rng(seed)
    r = np.tile(np.linspace(0.0, 1.0, n_per_class), n_classes)
    labels = np.repeat(np.arange(n_classes), n_per_class)
    theta = labels * (2 * np.pi / n_classes) + r * 4 * np.pi + noise * rng.normal(size=r.shape)
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    return jnp.asarray(X, jnp.float32), jnp.asarray(labels, jnp.int32)


def accuracy(params, x, y) -> float:
    return float(jnp.mean(jnp.argmax(mlp(params, x), axis=1) == y))


def fit(seed: int = 0, steps: int = 2000, batch_size: int = 128, lr: float = 3e-3):
    X, y = make_spirals(1000, seed=seed)
    key = jax.random.key(seed)
    key, init_key = jax.random.split(key)
    params = init_mlp(init_key, [2, 128, 128, 3])
    state = adam_init(params)

    @jax.jit
    def step(params, state, key):
        idx = jax.random.randint(key, (batch_size,), 0, X.shape[0])
        loss, grads = jax.value_and_grad(loss_fn)(params, X[idx], y[idx])
        params, state = adam_update(params, grads, state, lr=lr)
        return params, state, loss

    losses = []
    for k in jax.random.split(key, steps):
        params, state, loss = step(params, state, k)
        losses.append(loss)
    return params, [float(v) for v in losses]
