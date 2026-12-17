import numpy as np
import pytest

import linear as L

# --- Part 1 --------------------------------------------------------------------


def test_conditioning():
    rng = np.random.default_rng(0)
    X = L.vandermonde(np.linspace(0, 1, 200), 15)
    w_true = rng.standard_normal(16)
    y = X @ w_true
    err = lambda w: np.linalg.norm(w - w_true) / np.linalg.norm(w_true)
    assert err(L.lstsq_qr(X, y)) < 1e-4
    assert err(L.lstsq_normal(X, y)) > 1e-2  # squaring the condition number costs ~11 digits


def test_leverage_and_loo():
    rng = np.random.default_rng(1)
    X = np.c_[np.ones(30), rng.standard_normal((30, 3))]
    y = X @ np.array([1.0, 2.0, 0.0, -1.0]) + rng.standard_normal(30)
    h = L.hat_diagonal(X)
    assert np.isclose(h.sum(), 4) and np.all((h > 0) & (h < 1))
    brute = [y[i] - X[i] @ L.lstsq_qr(np.delete(X, i, 0), np.delete(y, i)) for i in range(30)]
    assert np.allclose(L.loo_residuals(X, y), brute)


# --- Part 2 --------------------------------------------------------------------


def test_ridge():
    rng = np.random.default_rng(2)
    X, y = rng.standard_normal((40, 6)), rng.standard_normal(40)
    for lam in (0.1, 3.0):
        assert np.allclose(L.ridge(X, y, lam), np.linalg.solve(X.T @ X + lam * np.eye(6), X.T @ y))
    assert np.isclose(L.ridge_df(X, 0.0), 6)
    dfs = [L.ridge_df(X, lam) for lam in (0.1, 1, 10, 100)]
    assert all(a > b for a, b in zip(dfs, dfs[1:]))


def test_ridge_rescues_polynomial_fit():
    rng = np.random.default_rng(2)
    xtr = rng.uniform(0, 1, 30)
    ytr = np.sin(2 * np.pi * xtr) + 0.3 * rng.standard_normal(30)
    xte = np.linspace(0, 1, 500)
    Xtr, Xte = L.vandermonde(2 * xtr - 1, 15), L.vandermonde(2 * xte - 1, 15)
    rmse = lambda w: np.sqrt(np.mean((Xte @ w - np.sin(2 * np.pi * xte)) ** 2))
    assert rmse(L.lstsq_qr(Xtr, ytr)) > 1.0
    assert rmse(L.ridge(Xtr, ytr, 0.1)) < 0.2


def test_soft_threshold():
    assert np.allclose(L.soft_threshold(np.array([-3.0, -0.5, 0.0, 0.5, 3.0]), 1.0), [-2, 0, 0, 0, 2])


def sparse_problem():
    rng = np.random.default_rng(0)
    n, d, k = 100, 200, 10
    X = rng.standard_normal((n, d))
    w = np.zeros(d)
    S = rng.choice(d, k, replace=False)
    w[S] = rng.choice([-1, 1], k) * rng.uniform(1, 3, k)
    return X, X @ w + 0.5 * rng.standard_normal(n), w, S, rng


def test_lasso_kkt():
    X, y, *_ = sparse_problem()
    lmax = L.lasso_lambda_max(X, y)
    assert np.count_nonzero(L.lasso_cd(X, y, lmax * 1.001)) == 0
    lam = 0.05 * lmax
    w = L.lasso_cd(X, y, lam)
    g = X.T @ (y - X @ w)
    active = w != 0
    assert np.allclose(g[active], lam * np.sign(w[active]), atol=1e-5)  # optimality on the support
    assert np.all(np.abs(g[~active]) <= lam * (1 + 1e-6))  # and off it


def test_lasso_finds_sparse_signal():
    X, y, w_true, S, rng = sparse_problem()
    w = L.lasso_cd(X, y, 0.02 * L.lasso_lambda_max(X, y))
    assert set(S) <= set(np.flatnonzero(w))
    Xte = rng.standard_normal((2000, X.shape[1]))
    lasso_err = np.sqrt(np.mean((Xte @ (w - w_true)) ** 2))
    ridge_err = min(np.sqrt(np.mean((Xte @ (L.ridge(X, y, lam) - w_true)) ** 2)) for lam in (0.1, 1, 10, 100))
    assert lasso_err < 0.6 and ridge_err > 3 * lasso_err


# --- Part 3 --------------------------------------------------------------------


def logistic_data(scale=None):
    rng = np.random.default_rng(0)
    n = 1000
    Z = rng.standard_normal((n, 5))
    w = np.array([0.5, 2, -1, 0, 1, 0.5])
    y = (rng.random(n) < L.sigmoid(np.c_[np.ones(n), Z] @ w)).astype(float)
    if scale is not None:
        Z = Z * scale
    return np.c_[np.ones(n), Z], y


def test_logistic_loss_and_grad():
    X, y = logistic_data()
    w = np.random.default_rng(3).standard_normal(6)
    e = np.zeros(6)
    e[2] = 1e-6
    fd = (L.logistic_loss(w + e, X, y, 0.1) - L.logistic_loss(w - e, X, y, 0.1)) / 2e-6
    assert np.isclose(fd, L.logistic_grad(w, X, y, 0.1)[2], atol=1e-6)
    big = np.array([[1000.0], [-1000.0]])
    assert np.isclose(L.logistic_loss(np.array([1.0]), big, np.array([0.0, 0.0])), 500.0)


def test_newton_vs_gd():
    X, y = logistic_data(scale=np.array([1, 10, 1, 1, 0.1]))
    w, losses = L.logistic_newton(X, y)
    assert len(losses) <= 12 and np.linalg.norm(L.logistic_grad(w, X, y)) < 1e-8
    assert all(a >= b - 1e-12 for a, b in zip(losses, losses[1:]))
    _, gd = L.logistic_gd(X, y, 0.07, 2000)
    assert gd[-1] - losses[-1] > 1e-3  # badly scaled features: gradient descent is still far away


def test_separable_data():
    rng = np.random.default_rng(4)
    X = np.c_[np.ones(200), rng.standard_normal((200, 2))]
    y = (X[:, 1] + X[:, 2] > 0).astype(float)
    norms = [np.linalg.norm(L.logistic_gd(X, y, 1.0, T)[0]) for T in (100, 1000, 10000)]
    assert norms[0] < norms[1] < norms[2]  # the weights never converge
    _, losses = L.logistic_newton(X, y, lam=1e-2)
    assert losses[-1] > 0.01  # regularization restores a finite minimizer


def test_softmax():
    rng = np.random.default_rng(5)
    W, X, y = rng.standard_normal((4, 3)), rng.standard_normal((50, 4)), rng.integers(0, 3, 50)
    loss, g = L.softmax_loss_grad(W, X, y)
    for i, j in [(0, 0), (1, 2), (3, 1)]:
        E = np.zeros_like(W)
        E[i, j] = 1e-6
        fd = (L.softmax_loss_grad(W + E, X, y)[0] - L.softmax_loss_grad(W - E, X, y)[0]) / 2e-6
        assert np.isclose(fd, g[i, j], atol=1e-6)
    assert np.allclose(L.log_softmax(np.array([[1000.0, 0.0, -1000.0]])), [[0, -1000, -2000]])
    # Two classes with W = [0, w] is logistic regression.
    yb = (y > 0).astype(int)
    w = rng.standard_normal(4)
    assert np.isclose(L.softmax_loss_grad(np.c_[np.zeros(4), w], X, yb)[0], L.logistic_loss(w, X, yb))


# --- Part 4 --------------------------------------------------------------------


def test_poisson_irls():
    rng = np.random.default_rng(6)
    n = 2000
    X = np.c_[np.ones(n), 0.5 * rng.standard_normal((n, 3))]
    w_true = np.array([1.0, 0.5, -0.3, 0.8])
    y = rng.poisson(np.exp(X @ w_true))
    w, iters = L.poisson_irls(X, y)
    assert iters < 20 and np.allclose(w, w_true, atol=0.08)
    assert np.allclose(X.T @ (y - np.exp(X @ w)), 0, atol=1e-6)  # the score equations hold
