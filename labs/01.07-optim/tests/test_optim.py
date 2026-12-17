import math

import numpy as np
import pytest
import torch

import optim as O

RNG = np.random.default_rng(0)


# --- Part 1 --------------------------------------------------------------------


def test_gradient_descent_shape_and_steps():
    xs = O.gradient_descent(lambda x: 2 * x, np.array([1.0, -2.0]), 0.25, 3)
    assert xs.shape == (4, 2)
    np.testing.assert_allclose(xs[-1], np.array([1.0, -2.0]) * 0.5**3)


def test_linear_rate_on_strongly_convex_quadratic():
    Q, _ = np.linalg.qr(RNG.normal(size=(5, 5)))
    H = Q @ np.diag([1.0, 2.0, 5.0, 20.0, 50.0]) @ Q.T
    L, mu = O.smoothness_and_strong_convexity(H)
    assert (L, mu) == pytest.approx((50.0, 1.0))
    x0 = RNG.normal(size=5)
    xs = O.gradient_descent(lambda x: H @ x, x0, 2 / (L + mu), 200)
    rate = (L / mu - 1) / (L / mu + 1)
    errs = np.linalg.norm(xs, axis=1)
    assert np.all(errs <= np.linalg.norm(x0) * rate ** np.arange(201) * (1 + 1e-9))


def test_sublinear_rate_without_strong_convexity():
    # Rank-deficient least squares: convex, L-smooth, not strongly convex.
    X = RNG.normal(size=(30, 3)) @ RNG.normal(size=(3, 8))
    y = RNG.normal(size=30)
    H = X.T @ X
    L, mu = O.smoothness_and_strong_convexity(H)
    assert mu == 0.0
    f = lambda w: 0.5 * np.sum((X @ w - y) ** 2)  # noqa: E731
    x_star = np.linalg.pinv(X) @ y
    xs = O.gradient_descent(lambda w: X.T @ (X @ w - y), np.zeros(8), 1 / L, 300)
    gaps = np.array([f(x) - f(x_star) for x in xs])
    t = np.arange(1, 301)
    assert np.all(gaps[1:] <= L * np.sum(x_star**2) / (2 * t) + 1e-9)  # f(x_t) - f* <= L ||x0 - x*||^2 / 2t


# --- Part 2 --------------------------------------------------------------------


def regression(n=1000, d=10, seed=0):
    r = np.random.default_rng(seed)
    X = r.normal(size=(n, d))
    return X, X @ r.normal(size=d) + 0.5 * r.normal(size=n)


def test_minibatch_grad():
    X, y = regression()
    w = RNG.normal(size=10)
    idx = np.arange(1000)
    np.testing.assert_allclose(O.minibatch_grad(X, y, w, idx), X.T @ (X @ w - y) / 1000)


def test_gradient_noise_scales_inversely_with_batch():
    X, y = regression()
    v = [O.minibatch_grad_variance(X, y, np.zeros(10), b, 3000, np.random.default_rng(b)) for b in (1, 4, 16, 64)]
    for small, big in zip(v, v[1:]):
        assert small / big == pytest.approx(4.0, rel=0.15)


def test_sgd_noise_floor():
    X, y = regression()
    opt = 0.5 * np.mean((X @ np.linalg.lstsq(X, y, rcond=None)[0] - y) ** 2)
    excess = {}
    for lr in (0.04, 0.01):
        _, losses = O.sgd_least_squares(X, y, lambda t, lr=lr: lr, 4000, 8, np.random.default_rng(1))
        excess[lr] = losses[-1000:].mean() - opt
    assert 2.5 < excess[0.04] / excess[0.01] < 6  # the floor is proportional to the step size
    _, losses = O.sgd_least_squares(X, y, lambda t: 0.04 / (1 + t / 200), 4000, 8, np.random.default_rng(1))
    assert losses[-1000:].mean() - opt < excess[0.01]


def test_lr_schedules():
    s = lambda t, kind: O.lr_schedule(t, 1000, 1.0, 100, kind)  # noqa: E731
    assert s(0, "cosine") == pytest.approx(0.01)
    assert s(99, "cosine") == pytest.approx(1.0)
    assert s(100, "cosine") == pytest.approx(1.0)
    assert s(550, "cosine") == pytest.approx(0.5)
    assert s(999, "cosine") < 1e-4
    assert s(550, "linear") == pytest.approx(0.5)
    assert s(500, "constant") == 1.0
    assert s(799, "wsd") == 1.0 and s(900, "wsd") == pytest.approx(0.5)
    with pytest.raises(ValueError):
        s(500, "nope")


# --- Part 3 --------------------------------------------------------------------


def test_project_simplex():
    np.testing.assert_allclose(O.project_simplex(np.array([0.5, 0.5, 0.5])), [1 / 3] * 3)
    np.testing.assert_allclose(O.project_simplex(np.array([2.0, 0.0, 0.0])), [1, 0, 0])
    np.testing.assert_allclose(O.project_simplex(np.array([0.3, -1.0, 0.2])), [0.55, 0, 0.45])
    for _ in range(100):
        v = RNG.normal(size=7) * 3
        p = O.project_simplex(v)
        assert p.sum() == pytest.approx(1.0) and np.all(p >= 0)
        # Optimality of a projection onto a convex set: (v - p) . (z - p) <= 0 for all z in the set.
        for _ in range(10):
            z = RNG.dirichlet(np.ones(7))
            assert (v - p) @ (z - p) <= 1e-10


def test_project_l2_ball():
    np.testing.assert_allclose(O.project_l2_ball(np.array([3.0, 4.0]), 1.0), [0.6, 0.8])
    np.testing.assert_allclose(O.project_l2_ball(np.array([0.3, 0.4]), 1.0), [0.3, 0.4])


def test_projected_gd_and_kkt():
    A = RNG.normal(size=(6, 6))
    Q = A @ A.T + 0.1 * np.eye(6)
    c = RNG.normal(size=6) * 3
    L = np.linalg.eigvalsh(Q)[-1]
    x = O.projected_gradient_descent(lambda x: Q @ x + c, O.project_simplex, np.zeros(6), 1 / L, 20_000)
    assert O.simplex_kkt_residual(Q, c, x) < 1e-6
    assert np.sum(x > 1e-8) < 6  # some constraints are active
    # A different feasible point violates KKT.
    assert O.simplex_kkt_residual(Q, c, np.full(6, 1 / 6)) > 1e-2


# --- Part 4 --------------------------------------------------------------------


def test_sharpness_quadratic():
    H = torch.diag(torch.tensor([1.0, 3.0, 7.0], dtype=torch.float64))
    loss = lambda ps: 0.5 * ps[0] @ H @ ps[0]  # noqa: E731
    assert O.sharpness(loss, [torch.ones(3, dtype=torch.float64)], iters=100) == pytest.approx(7.0, rel=1e-4)


def test_sharpness_matches_hessian_on_network():
    X, y = O.make_regression(64)
    params = O.init_mlp()
    loss = lambda ps: O.mlp_loss(ps, X, y)  # noqa: E731
    flat = torch.cat([p.reshape(-1) for p in params])

    def flat_loss(v):
        out, i = [], 0
        for p in params:
            out.append(v[i : i + p.numel()].reshape(p.shape))
            i += p.numel()
        return loss(out)

    top = torch.linalg.eigvalsh(torch.autograd.functional.hessian(flat_loss, flat))[-1].item()
    assert O.sharpness(loss, params, iters=60) == pytest.approx(top, rel=0.02)


@pytest.mark.parametrize("lr", [0.1, 0.2])
def test_edge_of_stability(lr):
    log = O.train_and_track(lr, 2000, 500)
    assert [s for s, _, _ in log] == [0, 500, 1000, 1500, 2000]
    assert log[0][2] > 15  # initial sharpness is above 2 / lr = 10 for lr = 0.2
    for _, _, sharp in log[2:]:
        assert sharp == pytest.approx(2 / lr, rel=0.1)  # sharpness hovers at the stability threshold
    assert log[-1][1] < 0.05 * log[0][1]  # and the loss still goes down
