import numpy as np
import pytest
from scipy.stats import multivariate_normal

import gp as G


def poly_data():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 30)
    y = np.sin(2 * np.pi * x) + 0.2 * rng.standard_normal(30)
    xt = np.linspace(0, 1, 50)
    return np.vander(2 * x - 1, 4, increasing=True), y, np.vander(2 * xt - 1, 4, increasing=True)


# --- Part 1 --------------------------------------------------------------------


def test_blr():
    Phi, y, Pt = poly_data()
    m, S = G.blr_posterior(Phi, y, 2.0, 25.0)
    assert np.allclose(S, np.linalg.inv(2.0 * np.eye(4) + 25.0 * Phi.T @ Phi))
    # The posterior mean is ridge regression with lambda = alpha / beta.
    assert np.allclose(m, np.linalg.solve(Phi.T @ Phi + (2.0 / 25.0) * np.eye(4), Phi.T @ y))
    mean, var = G.blr_predict(Pt, m, S, 25.0)
    assert np.allclose(mean, Pt @ m) and np.all(var > 1 / 25.0)
    cov = Phi @ Phi.T / 2.0 + np.eye(30) / 25.0
    assert np.isclose(G.blr_log_evidence(Phi, y, 2.0, 25.0), multivariate_normal(np.zeros(30), cov).logpdf(y))


def test_linear_kernel_gp_is_blr():
    Phi, y, Pt = poly_data()
    m, S = G.blr_posterior(Phi, y, 2.0, 25.0)
    mean, var = G.blr_predict(Pt, m, S, 25.0)
    gm, gv, lml = G.gp_posterior(Phi, y, Pt, lambda A, B: A @ B.T / 2.0, 1 / 25.0)
    assert np.allclose(gm, mean) and np.allclose(gv + 1 / 25.0, var)
    assert np.isclose(lml, G.blr_log_evidence(Phi, y, 2.0, 25.0))


# --- Part 2 --------------------------------------------------------------------

K_TRUE = lambda A, B: G.rbf(A, B, 1.0, 2.0)


def test_rbf_and_prior_samples():
    A = np.array([[0.0], [1.0], [3.0]])
    K = G.rbf(A, A, 1.0, 2.0)
    assert np.isclose(K[0, 1], 2.0 * np.exp(-0.5)) and np.allclose(np.diag(K), 2.0)
    F = G.sample_prior(A, K_TRUE, 20000, np.random.default_rng(1))
    assert F.shape == (20000, 3) and np.allclose(np.cov(F.T), K, atol=0.08)


def test_posterior_basics():
    rng = np.random.default_rng(2)
    X = rng.uniform(0, 10, (15, 1))
    y = np.sin(X[:, 0])
    m, v, lml = G.gp_posterior(X, y, X, K_TRUE, 1e-8)
    assert np.allclose(m, y, atol=1e-4) and np.all(v < 1e-4)  # interpolates with tiny noise
    _, v_far, _ = G.gp_posterior(X, y, np.array([[100.0]]), K_TRUE, 1e-8)
    assert np.isclose(v_far[0], 2.0)  # far from the data: back to the prior variance
    _, _, lml = G.gp_posterior(X, y, X, K_TRUE, 0.1)
    assert np.isclose(lml, multivariate_normal(np.zeros(15), K_TRUE(X, X) + 0.1 * np.eye(15)).logpdf(y))


def test_calibration():
    Xt = np.linspace(0, 10, 200)[:, None]
    coverage = []
    for s in range(30):
        rng = np.random.default_rng(s)
        X = rng.uniform(0, 10, (40, 1))
        f = G.sample_prior(np.vstack([X, Xt]), K_TRUE, 1, rng)[0]
        y = f[:40] + np.sqrt(0.1) * rng.standard_normal(40)
        m, v, _ = G.gp_posterior(X, y, Xt, K_TRUE, 0.1)
        coverage.append(np.mean(np.abs(m - f[40:]) <= 1.96 * np.sqrt(v)))
    assert 0.9 < np.mean(coverage) < 0.98  # 95% intervals cover about 95% when the prior is right


# --- Part 3 --------------------------------------------------------------------


def gp_data(n, seed):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 10, (n, 1))
    return X, G.sample_prior(X, K_TRUE, 1, rng)[0] + np.sqrt(0.1) * rng.standard_normal(n)


def test_lml_gradient():
    X, y = gp_data(50, 3)
    lp = np.log([0.7, 1.5, 0.2])
    val, g = G.neg_lml_and_grad(lp, X, y)
    _, _, lml = G.gp_posterior(X, y, X, lambda A, B: G.rbf(A, B, 0.7, 1.5), 0.2)
    assert np.isclose(val, -lml)
    fd = [(G.neg_lml_and_grad(lp + e, X, y)[0] - G.neg_lml_and_grad(lp - e, X, y)[0]) / 2e-6 for e in 1e-6 * np.eye(3)]
    assert np.allclose(g, fd, rtol=1e-4, atol=1e-5)


def test_hyperparameter_learning():
    X, y = gp_data(80, 4)
    lmls = [G.gp_posterior(X, y, X, lambda A, B: G.rbf(A, B, ell, 2.0), 0.1)[2] for ell in (0.1, 1.0, 3.0)]
    assert lmls[1] > lmls[0] and lmls[1] > lmls[2]  # the evidence prefers the true lengthscale
    X, y = gp_data(400, 5)
    ell, sf2, sn2 = G.fit_hyperparameters(X, y)
    assert abs(ell - 1.0) < 0.3 and abs(sn2 - 0.1) < 0.03


# --- Part 4 --------------------------------------------------------------------


def test_expected_improvement():
    rng = np.random.default_rng(6)
    mean, var, best = np.array([0.0, 0.5, -0.3]), np.array([1.0, 0.25, 0.04]), 0.2
    f = mean + np.sqrt(var) * rng.standard_normal((200000, 3))
    mc = np.maximum(best - f, 0).mean(0)
    assert np.allclose(G.expected_improvement(mean, var, best), mc, atol=5e-3)
    ei = G.expected_improvement(np.zeros(3), np.array([0.01, 1.0, 4.0]), 0.0)
    assert ei[0] < ei[1] < ei[2]  # uncertainty is worth something


def wiggly(x):
    return np.sin(3 * x) + 0.5 * np.sin(10 * x) + 0.1 * (x - 2) ** 2


def test_bayes_opt():
    grid = np.linspace(0, 6, 2001)
    fmin = wiggly(grid).min()
    ys = G.bayes_opt(wiggly, grid, 3, 22, np.random.default_rng(0))
    assert len(ys) == 25 and min(ys) - fmin < 1e-3
    hits = [wiggly(np.random.default_rng(s).choice(grid, 25, replace=False)).min() - fmin < 1e-3 for s in range(50)]
    assert np.mean(hits) < 0.3  # random search with the same budget usually misses
