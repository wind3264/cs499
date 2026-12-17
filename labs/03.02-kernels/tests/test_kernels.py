import numpy as np
import pytest

import kernels as Kn

# --- Part 1 --------------------------------------------------------------------


def test_kernels():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((7, 3)), rng.standard_normal((5, 3))
    brute = np.array([[np.sum((a - b) ** 2) for b in B] for a in A])
    assert np.allclose(Kn.sq_dists(A, B), brute) and np.all(Kn.sq_dists(A, A) >= 0)
    assert np.allclose(Kn.linear_kernel(A, B), A @ B.T)
    assert np.allclose(Kn.poly_kernel(A, B, 3, 2.0), (A @ B.T + 2.0) ** 3)
    K = Kn.rbf_kernel(A, A, 0.7)
    assert np.allclose(np.diag(K), 1) and np.isclose(K[0, 1], np.exp(-0.7 * np.sum((A[0] - A[1]) ** 2)))
    X = rng.standard_normal((200, 2))
    assert np.linalg.eigvalsh(Kn.rbf_kernel(X, X, 1.0)).min() > -1e-10  # positive semidefinite


def test_poly2_features():
    X = np.random.default_rng(1).standard_normal((6, 4))
    F = Kn.poly2_features(X)
    assert F.shape == (6, 1 + 4 + 4 + 6)
    assert np.allclose(F @ F.T, Kn.poly_kernel(X, X, 2, 1.0))


# --- Part 2 --------------------------------------------------------------------


def blobs_svm(C):
    X, y = Kn.make_blobs(200, 3.0, np.random.default_rng(1))
    K = Kn.linear_kernel(X, X)
    a, b, _ = Kn.svm_smo(K, y, C)
    return X, y, K, a, b


def test_smo_optimality():
    C = 1.0
    X, y, K, a, b = blobs_svm(C)
    assert np.all((a >= 0) & (a <= C)) and abs(a @ y) < 1e-8
    w = (a * y) @ X
    P, D = Kn.svm_primal_objective(w, b, X, y, C), Kn.svm_dual_objective(a, y, K)
    assert D <= P + 1e-9 and (P - D) / P < 1e-3  # strong duality, up to the tolerance
    m = y * Kn.svm_decision(a, b, y, K)
    free = (a > 1e-8) & (a < C - 1e-8)
    assert free.any() and np.allclose(m[free], 1, atol=1e-2)  # free support vectors sit on the margin
    assert np.all(m[a < 1e-8] >= 1 - 1e-2) and np.all(m[a > C - 1e-8] <= 1 + 1e-2)


def test_C_tradeoff():
    counts, margins = [], []
    for C in (0.01, 1.0, 100.0):
        X, y, K, a, b = blobs_svm(C)
        counts.append(int((a > 1e-8).sum()))
        margins.append(2 / np.linalg.norm((a * y) @ X))
    assert counts[0] > counts[1] >= counts[2] and margins[0] > margins[1] > margins[2]


def test_hard_margin():
    X, y = Kn.make_blobs(100, 8.0, np.random.default_rng(2))
    a, b, _ = Kn.svm_smo(Kn.linear_kernel(X, X), y, 1e6)
    w = (a * y) @ X
    assert (a > 1e-8).sum() <= 4
    assert np.isclose((y * (X @ w + b)).min(), 1, atol=1e-2)


def test_rbf_on_moons():
    Xtr, ytr = Kn.make_moons(300, 0.2, np.random.default_rng(3))
    Xte, yte = Kn.make_moons(2000, 0.2, np.random.default_rng(4))

    def fit(kernel, C):
        a, b, _ = Kn.svm_smo(kernel(Xtr, Xtr), ytr, C)
        test = np.mean(np.sign(Kn.svm_decision(a, b, ytr, kernel(Xte, Xtr))) == yte)
        train = np.mean(np.sign(Kn.svm_decision(a, b, ytr, kernel(Xtr, Xtr))) == ytr)
        return train, test, int((a > 1e-8).sum())

    assert fit(Kn.linear_kernel, 1.0)[1] < 0.9
    assert fit(lambda A, B: Kn.rbf_kernel(A, B, 1.0), 10.0)[1] > 0.95
    train, test, nsv = fit(lambda A, B: Kn.rbf_kernel(A, B, 100.0), 10.0)
    assert train == 1.0 and nsv > 200 and test < 0.95  # a very narrow kernel memorizes


def test_pegasos():
    X, y = Kn.make_blobs(1000, 2.0, np.random.default_rng(5))
    Xb = np.c_[X, np.ones(1000)]  # bias as a (penalized) constant feature
    C = 1.0
    a, b, _ = Kn.svm_smo(Kn.linear_kernel(Xb, Xb), y, C)
    best = Kn.svm_primal_objective((a * y) @ Xb, b, Xb, y, C)
    lam = 1 / (1000 * C)
    obj = lambda ep: Kn.svm_primal_objective(Kn.pegasos(Xb, y, lam, ep, np.random.default_rng(6)), 0.0, Xb, y, C)
    assert obj(1) > 1.3 * best and obj(30) < 1.03 * best


# --- Part 3 --------------------------------------------------------------------


def test_kernel_ridge_equals_explicit_features():
    rng = np.random.default_rng(7)
    X, Xt = rng.standard_normal((100, 3)), rng.standard_normal((50, 3))
    y = np.sin(X[:, 0]) + X[:, 1] * X[:, 2]
    alpha = Kn.kernel_ridge_fit(Kn.poly_kernel(X, X), y, 0.5)
    F = Kn.poly2_features(X)
    w = np.linalg.solve(F.T @ F + 0.5 * np.eye(F.shape[1]), F.T @ y)
    assert np.allclose(Kn.kernel_ridge_predict(alpha, Kn.poly_kernel(Xt, X)), Kn.poly2_features(Xt) @ w)


def test_random_fourier_features():
    X = np.random.default_rng(8).standard_normal((300, 5))
    K = Kn.rbf_kernel(X, X, 0.1)
    errs = []
    for D in (10, 100, 1000, 5000):
        Z, params = Kn.random_fourier_features(X, 0.1, D, np.random.default_rng(9))
        assert np.allclose(Kn.rff_transform(X, params), Z)
        errs.append(np.sqrt(np.mean((Z @ Z.T - K) ** 2)))
    assert errs[0] > errs[1] > errs[2] > errs[3] and errs[3] < 0.015


def test_rff_regression():
    rng = np.random.default_rng(10)
    n = 2000
    X, Xt = rng.uniform(-3, 3, (n, 2)), rng.uniform(-3, 3, (1000, 2))
    f = lambda Z: np.sin(Z[:, 0]) * np.cos(Z[:, 1])
    y = f(X) + 0.1 * rng.standard_normal(n)
    exact = Kn.kernel_ridge_predict(Kn.kernel_ridge_fit(Kn.rbf_kernel(X, X, 1.0), y, 1.0), Kn.rbf_kernel(Xt, X, 1.0))
    Z, params = Kn.random_fourier_features(X, 1.0, 500, rng)
    w = np.linalg.solve(Z.T @ Z + np.eye(500), Z.T @ y)
    approx = Kn.rff_transform(Xt, params) @ w
    rmse = lambda p: np.sqrt(np.mean((p - f(Xt)) ** 2))
    assert rmse(exact) < 0.03 and rmse(approx) < 1.5 * rmse(exact)
