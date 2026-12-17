import ast
import inspect
import math
import textwrap
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

import jaxlab as J

KEY = jax.random.key(0)


def small_problem(n=6, sizes=(3, 5, 4)):
    k1, k2, k3 = jax.random.split(jax.random.key(1), 3)
    params = J.init_mlp(k1, list(sizes))
    x = jax.random.normal(k2, (n, sizes[0]))
    y = jax.random.randint(k3, (n,), 0, sizes[-1])
    return params, x, y


def close(a, b, **kw):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), **{"rtol": 1e-5, "atol": 1e-6, **kw})


def has_loop(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return any(isinstance(n, (ast.For, ast.While, ast.ListComp, ast.GeneratorExp)) for n in ast.walk(tree))


# --- Part 1 --------------------------------------------------------------------


def test_dropout_pure_and_scaled():
    x = jnp.ones((200, 200))
    a, b = J.dropout(KEY, x, 0.3), J.dropout(KEY, x, 0.3)
    assert jnp.array_equal(a, b), "same key must give the same mask"
    assert not jnp.array_equal(a, J.dropout(jax.random.key(1), x, 0.3))
    kept = a != 0
    assert abs(float(kept.mean()) - 0.7) < 0.01
    close(a[kept], 1 / 0.7)
    assert abs(float(a.mean()) - 1.0) < 0.02, "inverted dropout preserves the mean"
    assert jnp.array_equal(J.dropout(KEY, x, 0.0), x)


def test_dropout_jits():
    x = jnp.ones(10)
    out = jax.jit(J.dropout, static_argnums=2)(KEY, x, 0.5)
    assert out.shape == (10,)


def test_init_mlp_shapes_bounds_and_keys():
    params = J.init_mlp(KEY, [4, 8, 3])
    assert [{k: v.shape for k, v in layer.items()} for layer in params] == [{"w": (4, 8), "b": (8,)}, {"w": (8, 3), "b": (3,)}]
    for layer, fan_in in zip(params, (4, 8)):
        for leaf in layer.values():
            assert float(jnp.abs(leaf).max()) <= 1 / math.sqrt(fan_in) + 1e-7
    again = J.init_mlp(KEY, [4, 8, 3])
    assert all(jnp.array_equal(a, b) for a, b in zip(jax.tree.leaves(params), jax.tree.leaves(again)))


def test_init_mlp_never_reuses_a_key():
    params = J.init_mlp(KEY, [5, 5, 5, 5])
    ws = [layer["w"] for layer in params]
    bs = [layer["b"] for layer in params]
    for i in range(3):
        for j in range(i + 1, 3):
            assert not jnp.allclose(ws[i], ws[j]), f"layers {i} and {j} got the same weights"
            assert not jnp.allclose(bs[i], bs[j]), f"layers {i} and {j} got the same biases"
    for w, b in zip(ws, bs):
        assert not jnp.allclose(w[0], b) and not jnp.allclose(w[:, 0], b), "weight and bias share random numbers"


def test_mlp_forward():
    params, x, _ = small_problem()
    h = jnp.maximum(x @ params[0]["w"] + params[0]["b"], 0)
    close(J.mlp(params, x), h @ params[1]["w"] + params[1]["b"])


def test_tree_l2_norm():
    tree = {"a": jnp.array([3.0]), "b": [jnp.array([[4.0, 0.0]]), jnp.array(12.0)]}
    close(J.tree_l2_norm(tree), 13.0)


# --- Part 2 --------------------------------------------------------------------


def test_loss_fn():
    params, x, y = small_problem()
    logits = np.asarray(J.mlp(params, x))
    logp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    close(J.loss_fn(params, x, y), -logp[np.arange(len(y)), np.asarray(y)].mean())


def test_sgd_step_matches_manual_and_jits():
    params, x, y = small_problem()
    grads = jax.grad(J.loss_fn)(params, x, y)
    new, loss = jax.jit(J.sgd_step)(params, x, y, 0.1)
    close(loss, J.loss_fn(params, x, y))
    for p, g, q in zip(jax.tree.leaves(params), jax.tree.leaves(grads), jax.tree.leaves(new)):
        close(q, p - 0.1 * g)
    assert jax.tree.structure(new) == jax.tree.structure(params)


def loop_grads(params, x, y):
    return [jax.grad(J.loss_fn)(params, x[i : i + 1], y[i : i + 1]) for i in range(len(y))]


def test_per_example_grads():
    params, x, y = small_problem()
    grads = J.per_example_grads(params, x, y)
    assert grads[0]["w"].shape == (6, 3, 5)
    expected = loop_grads(params, x, y)
    for i, g in enumerate(expected):
        for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(grads)):
            close(b[i], a)
    assert not has_loop(J.per_example_grads)


def test_per_example_grad_norms():
    params, x, y = small_problem()
    norms = J.per_example_grad_norms(params, x, y)
    expected = [np.sqrt(sum(float(jnp.sum(l**2)) for l in jax.tree.leaves(g))) for g in loop_grads(params, x, y)]
    close(norms, expected)


def test_clipped_mean_grad():
    params, x, y = small_problem(n=8)
    max_norm = 0.5 * float(jnp.median(J.per_example_grad_norms(params, x, y)))
    out = J.clipped_mean_grad(params, x, y, max_norm)
    clipped = []
    for g in loop_grads(params, x, y):
        n = np.sqrt(sum(float(jnp.sum(l**2)) for l in jax.tree.leaves(g)))
        clipped.append(jax.tree.map(lambda l: l * min(1.0, max_norm / n), g))
    expected = jax.tree.map(lambda *ls: sum(ls) / len(ls), *clipped)
    for a, b in zip(jax.tree.leaves(out), jax.tree.leaves(expected)):
        close(a, b)
    # With a huge max_norm nothing is clipped, so the result is the ordinary mean gradient.
    for a, b in zip(jax.tree.leaves(J.clipped_mean_grad(params, x, y, 1e9)), jax.tree.leaves(jax.grad(J.loss_fn)(params, x, y))):
        close(a, b)


# --- Part 3 --------------------------------------------------------------------


def test_piecewise_values_jit_vmap_grad():
    xs = jnp.array([-2.0, -0.5, 0.0, 0.5, 3.0])
    expected = np.where(np.asarray(xs) > 0, np.asarray(xs) ** 2, np.sin(np.asarray(xs)))
    close(jax.jit(J.piecewise)(xs), expected)
    grad = jax.vmap(jax.grad(J.piecewise))(xs)
    close(grad, np.where(np.asarray(xs) > 0, 2 * np.asarray(xs), np.cos(np.asarray(xs))))


def test_rnn_matches_loop_and_uses_scan():
    k = jax.random.split(KEY, 4)
    d, kdim, T = 4, 3, 7
    W = jax.random.normal(k[0], (d, d)) * 0.5
    U = jax.random.normal(k[1], (d, kdim))
    h0 = jax.random.normal(k[2], (d,))
    xs = jax.random.normal(k[3], (T, kdim))
    h, expected = h0, []
    for t in range(T):
        h = jnp.tanh(W @ h + U @ xs[t])
        expected.append(h)
    close(jax.jit(J.rnn)(W, U, h0, xs), jnp.stack(expected))
    jaxpr = str(jax.make_jaxpr(J.rnn)(W, U, h0, xs))
    assert "scan" in jaxpr, "use jax.lax.scan"
    assert jaxpr.count("tanh") == 1, "the step should appear once in the program, not unrolled"


# --- Part 4 --------------------------------------------------------------------


def test_adam_matches_torch():
    params, x, y = small_problem()
    state = J.adam_init(params)
    tparams = [torch.tensor(np.asarray(l), requires_grad=True) for l in jax.tree.leaves(params)]
    opt = torch.optim.Adam(tparams, lr=0.01, betas=(0.9, 0.99), eps=1e-6)
    update = jax.jit(lambda p, g, s: J.adam_update(p, g, s, lr=0.01, b1=0.9, b2=0.99, eps=1e-6))
    for step in range(5):
        grads = jax.grad(J.loss_fn)(params, x, y)
        params, state = update(params, grads, state)
        for t, g in zip(tparams, jax.tree.leaves(grads)):
            t.grad = torch.tensor(np.asarray(g))
        opt.step()
    for a, t in zip(jax.tree.leaves(params), tparams):
        close(a, t.detach().numpy(), rtol=1e-4, atol=1e-6)
    assert int(state["t"]) == 5


def test_adam_init():
    params, _, _ = small_problem()
    state = J.adam_init(params)
    assert int(state["t"]) == 0
    for name in ("m", "v"):
        assert jax.tree.structure(state[name]) == jax.tree.structure(params)
        assert all(float(jnp.abs(l).max()) == 0 for l in jax.tree.leaves(state[name]))


def test_fit():
    start = time.perf_counter()
    params, losses = J.fit(seed=0)
    elapsed = time.perf_counter() - start
    assert elapsed < 60, f"fit took {elapsed:.0f} s"
    assert all(isinstance(v, float) for v in losses)
    X, y = J.make_spirals(300, seed=99)
    acc = J.accuracy(params, X, y)
    assert acc >= 0.95, f"accuracy on fresh spirals {acc:.3f}"
