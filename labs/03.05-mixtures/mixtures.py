"""Lab 03.05: clustering, mixtures, and EM.

Part 1: k-means - Lloyd's algorithm, random seeding, and k-means++ seeding.
Part 2: Gaussian mixture models fit by expectation-maximization, with stable log-densities, and the
        evidence lower bound (ELBO) that explains why EM works.
Part 3: choosing the number of components with the Bayesian information criterion.

Data are arrays with one row per point.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/03.05-mixtures
"""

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
    """Squared Euclidean distances between the rows of X and the rows of C, clipped at 0."""
    raise NotImplementedError  # TODO


def lloyd(X: np.ndarray, centers: np.ndarray, max_iter: int = 300):
    """Lloyd's algorithm from a copy of `centers`. Each iteration: assign every point to its nearest center,
    append the inertia (sum of squared distances to the assigned centers) to the history, stop if the
    assignment did not change from the previous iteration, otherwise move each center to the mean of its
    points (an empty cluster keeps its center). At most max_iter assignments.
    Returns (centers, labels, history).
    """
    raise NotImplementedError  # TODO


def random_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k distinct data points chosen by rng.choice(len(X), k, replace=False)."""
    raise NotImplementedError  # TODO


def kmeans_pp_init(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding (Arthur and Vassilvitskii): the first center is X[rng.integers(len(X))]; each next
    center is X[rng.choice(len(X), p=d2 / d2.sum())], where d2 holds each point's squared distance to the
    nearest center chosen so far.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: Gaussian mixtures and EM
# ---------------------------------------------------------------------------


def log_gaussian(X: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """log N(x; mean, cov) for every row of X. With the Cholesky factor cov = L L^T and z = L^-1 (x - mean):
    -|z|^2/2 - sum(log diag L) - (d/2) log(2 pi).
    """
    raise NotImplementedError  # TODO


def e_step(X, weights, means, covs):
    """E step. With logp[i, k] = log weights[k] + log N(x_i; means[k], covs[k]), return the responsibilities
    exp(logp - logsumexp over k) and the log-likelihood (the sum over i of the logsumexp).
    """
    raise NotImplementedError  # TODO


def m_step(X, r, reg: float = 1e-6):
    """M step: N_k = sum_i r[i, k]; weights N_k / n; means sum_i r[i, k] x_i / N_k; covariances
    sum_i r[i, k] (x_i - mean_k)(x_i - mean_k)^T / N_k + reg I.
    """
    raise NotImplementedError  # TODO


def elbo(X, q, weights, means, covs) -> float:
    """The evidence lower bound for a distribution q (n x k, rows summing to 1) over the components:
    sum_i sum_k q[i, k] (log weights[k] + log N(x_i; means[k], covs[k]) - log q[i, k]), with 0 log 0 = 0.
    """
    raise NotImplementedError  # TODO


def em_gmm(X, k: int, rng: np.random.Generator, n_iter: int = 200, tol: float = 1e-8, reg: float = 1e-6):
    """EM for a k-component GMM. Initialize: centers = kmeans_pp_init(X, k, rng), run lloyd, and set the
    responsibilities to the one-hot encoding of the k-means labels. Then repeat up to n_iter times: m_step
    (with reg), e_step, append the log-likelihood; stop once an iteration improves it by less than
    tol * |log-likelihood|. Returns (weights, means, covs, responsibilities, history).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: model selection
# ---------------------------------------------------------------------------


def n_params(k: int, d: int) -> int:
    """Free parameters of a k-component full-covariance GMM in d dimensions: k - 1 weights, k d mean entries,
    and k d (d + 1) / 2 covariance entries.
    """
    raise NotImplementedError  # TODO


def bic(log_lik: float, k: int, d: int, n: int) -> float:
    """The Bayesian information criterion -2 log L + (number of parameters) log n."""
    raise NotImplementedError  # TODO

