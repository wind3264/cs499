"""Reference solution for lab 03.03."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Part 1: Bayesian linear regression
# ---------------------------------------------------------------------------


def blr_posterior(Phi: np.ndarray, y: np.ndarray, alpha: float, beta: float):
    """Posterior N(m, S) over weights for prior N(0, I/alpha) and noise precision beta."""
    d = Phi.shape[1]
    S_inv = alpha * np.eye(d) + beta * Phi.T @ Phi
    S = np.linalg.inv(S_inv)
    m = beta * S @ Phi.T @ y
    return m, S


def blr_predict(Phi_test: np.ndarray, m: np.ndarray, S: np.ndarray, beta: float):
    """Predictive mean and variance of y at the test features (noise included)."""
    mean = Phi_test @ m
    var = 1.0 / beta + np.einsum("ij,jk,ik->i", Phi_test, S, Phi_test)
    return mean, var


def blr_log_evidence(Phi: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> float:
    """log p(y | alpha, beta): y ~ N(0, Phi Phi^T / alpha + I / beta)."""
    n = len(y)
    C = Phi @ Phi.T / alpha + np.eye(n) / beta
    L = cholesky(C, lower=True)
    a = solve_triangular(L, y, lower=True)
    return float(-0.5 * a @ a - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi))


# ---------------------------------------------------------------------------
# Part 2: Gaussian process regression
# ---------------------------------------------------------------------------


def rbf(A: np.ndarray, B: np.ndarray, lengthscale: float, variance: float) -> np.ndarray:
    d = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return variance * np.exp(-0.5 * np.maximum(d, 0) / lengthscale**2)


def sample_prior(X: np.ndarray, kernel, n_samples: int, rng: np.random.Generator, jitter: float = 1e-8):
    """Draw functions from GP(0, kernel) at the rows of X; returns (n_samples, len(X))."""
    K = kernel(X, X) + jitter * np.eye(len(X))
    L = cholesky(K, lower=True)
    return (L @ rng.standard_normal((len(X), n_samples))).T


def gp_posterior(X: np.ndarray, y: np.ndarray, X_test: np.ndarray, kernel, noise: float):
    """Posterior mean and variance of f at X_test (noise variance `noise`), and the log marginal
    likelihood of y, via a Cholesky factorization (Rasmussen and Williams, Algorithm 2.1)."""
    n = len(y)
    K = kernel(X, X) + noise * np.eye(n)
    L = cholesky(K, lower=True)
    alpha = cho_solve((L, True), y)
    Ks = kernel(X_test, X)
    mean = Ks @ alpha
    V = solve_triangular(L, Ks.T, lower=True)
    var = np.diag(kernel(X_test, X_test)) - (V**2).sum(0)
    lml = -0.5 * y @ alpha - np.log(np.diag(L)).sum() - 0.5 * n * np.log(2 * np.pi)
    return mean, np.maximum(var, 0.0), float(lml)


# ---------------------------------------------------------------------------
# Part 3: learning hyperparameters
# ---------------------------------------------------------------------------


def neg_lml_and_grad(log_params: np.ndarray, X: np.ndarray, y: np.ndarray):
    """Negative log marginal likelihood of an RBF GP and its gradient with respect to
    log_params = (log lengthscale, log variance, log noise)."""
    ell, sf2, sn2 = np.exp(log_params)
    n = len(y)
    D = (X**2).sum(1)[:, None] + (X**2).sum(1)[None, :] - 2 * X @ X.T
    D = np.maximum(D, 0)
    Kf = sf2 * np.exp(-0.5 * D / ell**2)
    K = Kf + sn2 * np.eye(n)
    L = cholesky(K, lower=True)
    alpha = cho_solve((L, True), y)
    nlml = 0.5 * y @ alpha + np.log(np.diag(L)).sum() + 0.5 * n * np.log(2 * np.pi)
    W = np.outer(alpha, alpha) - cho_solve((L, True), np.eye(n))  # alpha alpha^T - K^-1
    dK = [Kf * D / ell**2, Kf, sn2 * np.eye(n)]  # derivatives with respect to the log parameters
    grad = np.array([-0.5 * np.sum(W * dk) for dk in dK])
    return float(nlml), grad


def fit_hyperparameters(X, y, init=(0.0, 0.0, -2.0), min_noise: float = 1e-6, lengthscale_range=(1e-4, 1e4)):
    """Minimize neg_lml_and_grad with L-BFGS from init, keeping the noise variance at least min_noise and
    the lengthscale inside lengthscale_range. Returns exp(optimal log params). (Given.)"""
    bounds = [tuple(np.log(lengthscale_range)), (-10, 10), (np.log(min_noise), 10)]
    res = minimize(neg_lml_and_grad, np.array(init, dtype=float), args=(X, y), jac=True, method="L-BFGS-B", bounds=bounds)
    return np.exp(res.x)


# ---------------------------------------------------------------------------
# Part 4: Bayesian optimization
# ---------------------------------------------------------------------------


def expected_improvement(mean: np.ndarray, var: np.ndarray, best: float, xi: float = 0.0) -> np.ndarray:
    """EI for minimization: E[max(best - xi - f, 0)] with f ~ N(mean, var)."""
    sd = np.sqrt(np.maximum(var, 1e-18))
    z = (best - xi - mean) / sd
    return (best - xi - mean) * norm.cdf(z) + sd * norm.pdf(z)


def bayes_opt(f, grid: np.ndarray, n_init: int, n_iter: int, rng: np.random.Generator, noise: float = 1e-6):
    """Minimize f over the 1-D grid points: n_init random evaluations, then n_iter steps that each fit a
    GP to the standardized observations (hyperparameters by fit_hyperparameters, with the lengthscale kept
    between 1% and 100% of the grid's range) and evaluate the grid point with the largest EI.
    Returns the list of values observed, in order."""
    X = list(rng.choice(grid, n_init, replace=False))
    ys = [f(x) for x in X]
    for _ in range(n_iter):
        Xa, ya = np.array(X)[:, None], np.array(ys)
        mu, sd = ya.mean(), ya.std() + 1e-12
        z = (ya - mu) / sd
        ell, sf2, sn2 = fit_hyperparameters(Xa, z, init=(np.log(0.1 * np.ptp(grid)), 0.0, np.log(noise)), min_noise=noise,
                                            lengthscale_range=(0.01 * np.ptp(grid), np.ptp(grid)))
        kern = lambda A, B: rbf(A, B, ell, sf2)
        m, v, _ = gp_posterior(Xa, z, grid[:, None], kern, sn2)
        ei = expected_improvement(m, v, z.min())
        x = grid[int(np.argmax(ei))]
        X.append(x)
        ys.append(f(x))
    return ys
