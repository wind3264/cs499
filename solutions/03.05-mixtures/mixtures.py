"""Reference solution for lab 03.05."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Data (given)
# ---------------------------------------------------------------------------

TRUE_WEIGHTS = np.array([0.5, 0.3, 0.2])
TRUE_MEANS = np.array([[0.0, 0.0], [4.0, 1.0], [1.0, 4.0]])
TRUE_COVS = np.array([[[3.0, 2.4], [2.4, 2.2]], [[0.4, 0.0], [0.0, 0.4]], [[1.0, -0.6], [-0.6, 0.8]]])


def sample_gmm(n: int, rng: np.random.Generator, weights=TRUE_WEIGHTS, means=TRUE_MEANS, covs=TRUE_COVS):
    """n points from a Gaussian mixture; returns (X, component labels). (Given.)"""
    z = rng.choice(len(weights), n, p=weights)
    X = np.empty((n, means.shape[1]))
    for k in range(len(weights)):
        m = z == k
        X[m] = rng.multivariate_normal(means[k], covs[k], m.sum())
    return X, z


def grid_blobs(side: int, n_per: int, rng: np.random.Generator, spread: float = 0.15):
    """side x side tight round clusters on a unit grid; returns (X, labels). (Given.)"""
    centers = np.array([(i, j) for i in range(side) for j in range(side)], dtype=float)
    X = np.repeat(centers, n_per, axis=0) + spread * rng.standard_normal((side * side * n_per, 2))
    return X, np.repeat(np.arange(side * side), n_per)


# ---------------------------------------------------------------------------
# Part 1: k-means
# ---------------------------------------------------------------------------


def sq_dists(X: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.maximum((X**2).sum(1)[:, None] + (C**2).sum(1)[None, :] - 2 * X @ C.T, 0.0)


def lloyd(X: np.ndarray, centers: np.ndarray, max_iter: int = 300):
    """Lloyd's algorithm from the given centers. An empty cluster keeps its old center.
    Returns (centers, labels, inertia history), the history recording the inertia after each assignment."""
    C = centers.astype(float).copy()
    history = []
    labels = None
    for _ in range(max_iter):
        D = sq_dists(X, C)
        new = D.argmin(1)
        history.append(float(D[np.arange(len(X)), new].sum()))
        if labels is not None and np.array_equal(new, labels):
            break
        labels = new
        for k in range(len(C)):
            m = labels == k
            if m.any():
                C[k] = X[m].mean(0)
    return C, labels, history


def random_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    return X[rng.choice(len(X), k, replace=False)].copy()


def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding: the first center uniformly at random, each next one with probability proportional
    to the squared distance to the nearest center chosen so far."""
    idx = [int(rng.integers(len(X)))]
    d2 = sq_dists(X, X[idx]).ravel()
    for _ in range(1, k):
        i = int(rng.choice(len(X), p=d2 / d2.sum()))
        idx.append(i)
        d2 = np.minimum(d2, sq_dists(X, X[[i]]).ravel())
    return X[idx].copy()


# ---------------------------------------------------------------------------
# Part 2: Gaussian mixtures and EM
# ---------------------------------------------------------------------------


def log_gaussian(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """log N(x; mean, cov) for every row, via a Cholesky factor."""
    d = X.shape[1]
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mean).T)
    return -0.5 * (z**2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * d * np.log(2 * np.pi)


def e_step(X, weights, means, covs):
    """Responsibilities r[i, k] = p(z_i = k | x_i) and the log-likelihood sum_i log p(x_i)."""
    logp = np.column_stack([np.log(weights[k]) + log_gaussian(X, means[k], covs[k]) for k in range(len(weights))])
    lse = logsumexp(logp, axis=1)
    return np.exp(logp - lse[:, None]), float(lse.sum())


def m_step(X, r, reg: float = 1e-6):
    """Weighted maximum-likelihood updates; reg * I is added to each covariance."""
    nk = r.sum(0)
    weights = nk / len(X)
    means = (r.T @ X) / nk[:, None]
    covs = []
    for k in range(r.shape[1]):
        D = X - means[k]
        covs.append((r[:, k, None] * D).T @ D / nk[k] + reg * np.eye(X.shape[1]))
    return weights, means, np.array(covs)


def elbo(X, q, weights, means, covs) -> float:
    """sum_i sum_k q[i, k] (log pi_k + log N(x_i | mu_k, Sigma_k) - log q[i, k]), with 0 log 0 = 0."""
    logp = np.column_stack([np.log(weights[k]) + log_gaussian(X, means[k], covs[k]) for k in range(len(weights))])
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = np.where(q > 0, q * np.log(q), 0.0)
    return float((q * logp).sum() - ent.sum())


def em_gmm(X, k: int, rng: np.random.Generator, n_iter: int = 200, tol: float = 1e-8, reg: float = 1e-6):
    """EM for a k-component GMM. Initialize responsibilities from k-means++ seeding followed by Lloyd
    (one-hot on the k-means labels), then alternate M and E steps. Returns
    (weights, means, covs, responsibilities, log-likelihood history)."""
    C, labels, _ = lloyd(X, kmeans_pp_init(X, k, rng))
    r = np.eye(k)[labels]
    history = []
    for _ in range(n_iter):
        weights, means, covs = m_step(X, r, reg)
        r, ll = e_step(X, weights, means, covs)
        history.append(ll)
        if len(history) > 1 and history[-1] - history[-2] < tol * abs(history[-1]):
            break
    return weights, means, covs, r, history


# ---------------------------------------------------------------------------
# Part 3: model selection
# ---------------------------------------------------------------------------


def n_params(k: int, d: int) -> int:
    """Free parameters of a k-component full-covariance GMM in d dimensions."""
    return (k - 1) + k * d + k * d * (d + 1) // 2


def bic(log_lik: float, k: int, d: int, n: int) -> float:
    """Bayesian information criterion -2 log L + p log n (lower is better)."""
    return float(-2 * log_lik + n_params(k, d) * np.log(n))
