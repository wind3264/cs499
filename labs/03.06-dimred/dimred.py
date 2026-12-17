"""Lab 03.06: dimensionality reduction and density estimation.

Part 1: PCA by the singular value decomposition, reconstruction, and explained variance.
Part 2: probabilistic PCA - the closed-form maximum-likelihood fit and its log-likelihood, used to choose
        the number of components on held-out data.
Part 3: t-SNE from scratch - perplexity calibration by bisection, symmetric affinities, the KL gradient,
        and the optimizer with early exaggeration.
Part 4: kernel density estimation, bandwidth selection, and anomaly detection.

Data are arrays with one row per point.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/03.06-dimred
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Data and helpers (given)
# ---------------------------------------------------------------------------


def low_rank_data(n: int, d: int, k: int, noise: float, rng: np.random.Generator):
    """n points near a random k-dimensional subspace of R^d, with isotropic noise. (Given.)"""
    W = np.linalg.qr(rng.standard_normal((d, k)))[0] * np.linspace(3, 1, k)
    return rng.standard_normal((n, k)) @ W.T + noise * rng.standard_normal((n, d)) + 5.0


def two_spreads(n_per: int, d: int, rng: np.random.Generator, sep: float = 100.0):
    """Two Gaussian clusters in R^d with standard deviations 1 and 10, centers sep apart. (Given.)"""
    A = rng.standard_normal((n_per, d))
    B = 10 * rng.standard_normal((n_per, d))
    B[:, 0] += sep
    return np.vstack([A, B]), np.repeat([0, 1], n_per)


def ring_with_anomalies(n: int, n_anom: int, rng: np.random.Generator):
    """Normal points on a noisy ring of radius 3; anomalies uniform in the disk of radius 1.5 inside it.
    Returns (X, labels) with label 1 for anomalies. (Given.)"""
    t = rng.uniform(0, 2 * np.pi, n)
    normal = 3 * np.column_stack([np.cos(t), np.sin(t)]) + 0.3 * rng.standard_normal((n, 2))
    r, u = 1.5 * np.sqrt(rng.uniform(size=n_anom)), rng.uniform(0, 2 * np.pi, n_anom)
    anom = np.column_stack([r * np.cos(u), r * np.sin(u)])
    return np.vstack([normal, anom]), np.r_[np.zeros(n), np.ones(n_anom)].astype(int)


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve: the probability that a random positive outscores a random negative. (Given.)"""
    pos, neg = scores[labels == 1], scores[labels == 0]
    return float(((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean()))


def sq_dists(A, B):
    return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


# ---------------------------------------------------------------------------
# Part 1: PCA
# ---------------------------------------------------------------------------


def pca(X: np.ndarray, k: int):
    """PCA by the SVD of the centered data X - mean = U S V^T. Returns (mean, the first k rows of V^T as
    components, the first k explained variances s^2 / (n - 1), and the scores (X - mean) @ components.T).
    """
    raise NotImplementedError  # TODO


def reconstruct(mean, components, scores):
    """Map scores back to data space: mean + scores @ components."""
    raise NotImplementedError  # TODO


def explained_variance_ratio(X: np.ndarray) -> np.ndarray:
    """The fraction of the total variance captured by every principal component (s^2 / sum s^2), in
    decreasing order.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: probabilistic PCA
# ---------------------------------------------------------------------------


def ppca_mle(X: np.ndarray, k: int):
    """Closed-form maximum likelihood for probabilistic PCA (Tipping and Bishop). With mu the mean and
    lambda_1 >= ... >= lambda_d the eigenvalues (eigenvectors U) of S = (X - mu)^T (X - mu) / n:
    sigma2 is the mean of lambda_{k+1..d} and W = U_k diag(sqrt(lambda_1..k - sigma2)).
    Returns (mu, W, sigma2); k = 0 gives a (d, 0) W.
    """
    raise NotImplementedError  # TODO


def ppca_loglik(X, mu, W, sigma2) -> float:
    """Total log-likelihood of X under N(mu, W W^T + sigma2 I), computed with a Cholesky factor."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: t-SNE
# ---------------------------------------------------------------------------


def conditional_p(D2_row: np.ndarray, perplexity: float, tol: float = 1e-5, max_iter: int = 100):
    """For one point with squared distances D2_row to the other points, find beta = 1 / (2 sigma^2) by
    bisection such that p_j proportional to exp(-beta D2_j) has entropy log(perplexity) nats (within tol).
    Subtract D2_row.min() before exponentiating. Start at beta = 1; while no upper bound is known, double
    beta when the entropy is too high. Returns (p, beta).
    """
    raise NotImplementedError  # TODO


def joint_p(X: np.ndarray, perplexity: float) -> np.ndarray:
    """t-SNE input affinities: row i holds conditional_p of point i over the other points (the diagonal is 0);
    return (P_cond + P_cond^T) / (2 n).
    """
    raise NotImplementedError  # TODO


def tsne_grad(P: np.ndarray, Y: np.ndarray):
    """With w_ij = 1 / (1 + |y_i - y_j|^2) (w_ii = 0) and Q = w / sum(w), return (KL(P || Q) summed over
    p_ij > 0, the gradient 4 sum_j (p_ij - q_ij) w_ij (y_i - y_j) as an (n, 2) array).
    """
    raise NotImplementedError  # TODO


def tsne(X: np.ndarray, rng: np.random.Generator, perplexity: float = 30.0, n_iter: int = 750, lr: float = 200.0,
         exaggeration: float = 12.0, exaggeration_iters: int = 100):
    """Exact t-SNE. P = joint_p(X, perplexity); Y = 1e-4 * rng.standard_normal((n, 2)); velocity V = 0.
    For t in range(n_iter): use P * exaggeration and momentum 0.5 while t < exaggeration_iters, else P and
    momentum 0.8; V = momentum * V - lr * grad; Y = Y + V. Returns (Y, KL(P || Q) at the final Y).
    """
    raise NotImplementedError  # TODO


def knn_preservation(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """The average over points of |kNN_X(i) intersect kNN_Y(i)| / k, where kNN excludes the point itself."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: density estimation and anomaly detection
# ---------------------------------------------------------------------------


def kde_logpdf(X_train: np.ndarray, X_eval: np.ndarray, h: float) -> np.ndarray:
    """Gaussian KDE with bandwidth h: log of (1/n) sum_j N(x; x_j, h^2 I) at every evaluation row, via
    logsumexp.
    """
    raise NotImplementedError  # TODO


def kde_loo_loglik(X: np.ndarray, h: float) -> float:
    """Leave-one-out log-likelihood: sum over i of the log of the KDE built from the other n - 1 points,
    evaluated at x_i.
    """
    raise NotImplementedError  # TODO


def silverman_bandwidth(X: np.ndarray) -> float:
    """Silverman's rule (n (d + 2) / 4)^(-1 / (d + 4)) times the mean of the per-feature standard deviations
    (ddof = 1).
    """
    raise NotImplementedError  # TODO


def mahalanobis_scores(X_train: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    """(x - m)^T S^-1 (x - m) for every evaluation row, with m and S the training mean and np.cov."""
    raise NotImplementedError  # TODO

