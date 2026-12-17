"""Reference solution for lab 01.03."""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

# ---------------------------------------------------------------------------
# Part 1: multivariate Gaussians
# ---------------------------------------------------------------------------


def sample_mvn(mu: np.ndarray, Sigma: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    L = np.linalg.cholesky(Sigma)
    z = rng.standard_normal((n, mu.shape[0]))
    return mu + z @ L.T


def mvn_logpdf(X: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    X = np.atleast_2d(X)
    d = mu.shape[0]
    L = np.linalg.cholesky(Sigma)
    # Solve L z = (x - mu) for every row at once: z has squared norm (x-mu)^T Sigma^{-1} (x-mu).
    Z = solve_triangular(L, (X - mu).T, lower=True)
    maha = np.sum(Z**2, axis=0)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * (d * np.log(2 * np.pi) + logdet + maha)


def condition_gaussian(mu: np.ndarray, Sigma: np.ndarray, obs: np.ndarray, x_obs: np.ndarray):
    obs = np.asarray(obs)
    free = np.setdiff1d(np.arange(mu.shape[0]), obs)
    S11 = Sigma[np.ix_(free, free)]
    S12 = Sigma[np.ix_(free, obs)]
    S22 = Sigma[np.ix_(obs, obs)]
    K = np.linalg.solve(S22, S12.T).T  # S12 S22^{-1}
    mu_c = mu[free] + K @ (x_obs - mu[obs])
    Sigma_c = S11 - K @ S12.T
    return mu_c, Sigma_c


# ---------------------------------------------------------------------------
# Part 2: maximum likelihood
# ---------------------------------------------------------------------------


def fit_gaussian(X: np.ndarray):
    mu = X.mean(axis=0)
    D = X - mu
    return mu, D.T @ D / X.shape[0]


def sigmoid(z):
    """The logistic function, written with tanh so it never overflows. (Given.)"""
    return 0.5 * (1 + np.tanh(0.5 * z))


def logistic_nll(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.0) -> float:
    z = X @ w
    # -[y log s(z) + (1-y) log(1 - s(z))] = softplus(z) - y z, computed stably.
    softplus = np.logaddexp(0.0, z)
    return float(np.sum(softplus - y * z) + 0.5 * lam * w @ w)


def fit_logistic_newton(X: np.ndarray, y: np.ndarray, lam: float = 0.0, iters: int = 50, tol: float = 1e-10):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) + lam * w
        H = (X * (p * (1 - p))[:, None]).T @ X + lam * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        w -= step
        if np.linalg.norm(step) < tol:
            break
    return w


# ---------------------------------------------------------------------------
# Part 3: Bayesian inference
# ---------------------------------------------------------------------------


def beta_bernoulli_update(a: float, b: float, data: np.ndarray) -> tuple[float, float]:
    data = np.asarray(data)
    heads = int(data.sum())
    return a + heads, b + data.size - heads


def beta_bernoulli_predictive(a: float, b: float) -> float:
    return a / (a + b)


def blr_posterior(X: np.ndarray, y: np.ndarray, alpha: float, beta: float):
    d = X.shape[1]
    precision = alpha * np.eye(d) + beta * X.T @ X
    cov = np.linalg.inv(precision)
    mean = beta * cov @ X.T @ y
    return mean, cov


def blr_predictive(Xstar: np.ndarray, mean: np.ndarray, cov: np.ndarray, beta: float):
    m = Xstar @ mean
    var = 1.0 / beta + np.einsum("ij,jk,ik->i", Xstar, cov, Xstar)
    return m, var


def blr_log_evidence(X: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> float:
    n, d = X.shape
    C = np.eye(n) / beta + X @ X.T / alpha  # marginal covariance of y
    return float(mvn_logpdf(y[None, :], np.zeros(n), C)[0])
