"""Lab 00.05: JAX fundamentals.

Part 1: pure functions, explicit random keys, and pytrees.
Part 2: grad, jit, and vmap, including per-example gradients.
Part 3: control flow that survives tracing (jnp.where, lax.scan).
Part 4: Adam written as a pure function on pytrees, and a full training run.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/00.05-jax
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np

# ---------------------------------------------------------------------------
# Part 1: pure functions, explicit randomness, pytrees
# ---------------------------------------------------------------------------


def dropout(key: jax.Array, x: jax.Array, rate: float) -> jax.Array:
    """Inverted dropout: zero each entry with probability `rate`, and scale survivors by 1 / (1 - rate).

    A pure function: the same key gives the same mask. rate == 0 must return x unchanged.
    (jax.random.bernoulli helps.)
    """
    raise NotImplementedError  # TODO


def init_mlp(key: jax.Array, sizes: list[int]) -> list[dict]:
    """Parameters for an MLP with layer sizes `sizes`, as a list of {"w", "b"} dicts.

    Layer i has w of shape (sizes[i], sizes[i + 1]) and b of shape (sizes[i + 1],), both drawn
    uniformly from [-1/sqrt(fan_in), 1/sqrt(fan_in)] like nn.Linear. Every array must get its own
    random numbers: split the key, and never use one key twice.
    """
    raise NotImplementedError  # TODO


def mlp(params: list[dict], x: jax.Array) -> jax.Array:
    """Forward pass: x @ w + b for each layer, with ReLU between layers (not after the last)."""
    raise NotImplementedError  # TODO


def tree_l2_norm(tree) -> jax.Array:
    """The L2 norm of all entries of all leaves of a pytree, as if they were one long vector."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: grad, jit, vmap
# ---------------------------------------------------------------------------


def loss_fn(params: list[dict], x: jax.Array, y: jax.Array) -> jax.Array:
    """Mean cross-entropy of mlp(params, x) against integer labels y (jax.nn.log_softmax is allowed)."""
    raise NotImplementedError  # TODO


def sgd_step(params: list[dict], x: jax.Array, y: jax.Array, lr: float):
    """One SGD step: return (new_params, loss), where loss is the loss BEFORE the update.

    Must be pure, so that jax.jit(sgd_step) works. Use jax.value_and_grad and jax.tree.map.
    """
    raise NotImplementedError  # TODO


def per_example_grads(params: list[dict], x: jax.Array, y: jax.Array):
    """The gradient of the loss on each example separately, as one pytree with a leading axis of size N.

    For example, the "w" leaf of layer 0 has shape (N, d_in, d_out). Use jax.vmap over a function that
    computes the gradient for a single example (treat it as a batch of one). No Python loops over examples.
    """
    raise NotImplementedError  # TODO


def per_example_grad_norms(params: list[dict], x: jax.Array, y: jax.Array) -> jax.Array:
    """Shape (N,): the L2 norm of each example's full gradient (over all parameters)."""
    raise NotImplementedError  # TODO


def clipped_mean_grad(params: list[dict], x: jax.Array, y: jax.Array, max_norm: float):
    """The core of differentially private SGD: clip each example's gradient to norm at most max_norm,
    then average over examples.

    Clipping scales a gradient g to g * min(1, max_norm / ||g||). Returns a pytree shaped like params.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: control flow under tracing
# ---------------------------------------------------------------------------


def piecewise(x: jax.Array) -> jax.Array:
    """f(x) = x**2 for x > 0 and sin(x) otherwise, elementwise.

    It must work under jax.jit and jax.vmap and give correct gradients, so no Python `if` on x.
    """
    raise NotImplementedError  # TODO


def rnn(W: jax.Array, U: jax.Array, h0: jax.Array, xs: jax.Array) -> jax.Array:
    """A simple recurrent network: h_t = tanh(W h_{t-1} + U x_t) for t = 1..T.

    W: (d, d), U: (d, k), h0: (d,), xs: (T, k). Return all hidden states h_1..h_T, shape (T, d).
    Use jax.lax.scan (a Python loop would unroll T copies of the step into the compiled program).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: Adam and a full training run
# ---------------------------------------------------------------------------


def adam_init(params):
    """Adam's state for these params: first and second moment estimates (zeros shaped like params)
    and the step count t = 0."""
    raise NotImplementedError  # TODO


def adam_update(params, grads, state, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step (Kingma and Ba, 2015). Return (new_params, new_state).

    t <- t + 1
    m <- b1 m + (1 - b1) g            v <- b2 v + (1 - b2) g^2
    m_hat = m / (1 - b1^t)            v_hat = v / (1 - b2^t)
    p <- p - lr * m_hat / (sqrt(v_hat) + eps)
    Everything elementwise, for every leaf. Must be pure and jittable.
    """
    raise NotImplementedError  # TODO


def make_spirals(n_per_class: int, n_classes: int = 3, noise: float = 0.2, seed: int = 0):
    """The spirals dataset from lab 00.04, as JAX arrays. (Given.)"""
    rng = np.random.default_rng(seed)
    r = np.tile(np.linspace(0.0, 1.0, n_per_class), n_classes)
    labels = np.repeat(np.arange(n_classes), n_per_class)
    theta = labels * (2 * np.pi / n_classes) + r * 4 * np.pi + noise * rng.normal(size=r.shape)
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    return jnp.asarray(X, jnp.float32), jnp.asarray(labels, jnp.int32)


def accuracy(params, x, y) -> float:
    """Fraction of examples whose highest logit is the label. (Given.)"""
    return float(jnp.mean(jnp.argmax(mlp(params, x), axis=1) == y))


def fit(seed: int = 0, steps: int = 2000, batch_size: int = 128, lr: float = 3e-3):
    """Train an MLP on spirals with your Adam and return (params, losses), losses as Python floats.

    Use make_spirals(1000, seed=seed). Jit the training step. The tests require at least 95%
    accuracy on fresh spirals in under 60 seconds. Hint: calling float() on the loss every step
    forces a wait for the computation; collect the arrays and convert them at the end.
    """
    raise NotImplementedError  # TODO


