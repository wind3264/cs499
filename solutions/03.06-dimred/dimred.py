"""Reference solution for lab 03.06."""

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
    """PCA by the SVD of the centered data. Returns (mean, components (k, d) as orthonormal rows,
    explained variances (k,) with the 1/(n-1) normalization, scores (n, k))."""
    mean = X.mean(0)
    U, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    var = s**2 / (len(X) - 1)
    return mean, Vt[:k], var[:k], (X - mean) @ Vt[:k].T


def reconstruct(mean, components, scores):
    return mean + scores @ components


def explained_variance_ratio(X: np.ndarray) -> np.ndarray:
    """Fraction of total variance captured by each principal component, all of them."""
    s = np.linalg.svd(X - X.mean(0), compute_uv=False)
    return s**2 / np.sum(s**2)


# ---------------------------------------------------------------------------
# Part 2: probabilistic PCA
# ---------------------------------------------------------------------------


def ppca_mle(X: np.ndarray, k: int):
    """Tipping and Bishop's closed-form maximum likelihood for x = W z + mu + eps, z ~ N(0, I_k),
    eps ~ N(0, sigma2 I). Uses the eigenvalues of the 1/n sample covariance. Returns (mu, W, sigma2)."""
    n, d = X.shape
    mu = X.mean(0)
    S = (X - mu).T @ (X - mu) / n
    lam, U = np.linalg.eigh(S)
    lam, U = lam[::-1], U[:, ::-1]
    sigma2 = lam[k:].mean()
    W = U[:, :k] * np.sqrt(np.maximum(lam[:k] - sigma2, 0.0))
    return mu, W, float(sigma2)


def ppca_loglik(X, mu, W, sigma2) -> float:
    """Total log-likelihood of X under N(mu, W W^T + sigma2 I)."""
    n, d = X.shape
    C = W @ W.T + sigma2 * np.eye(d)
    L = np.linalg.cholesky(C)
    Z = np.linalg.solve(L, (X - mu).T)
    return float(-0.5 * (Z**2).sum() - n * np.log(np.diag(L)).sum() - 0.5 * n * d * np.log(2 * np.pi))


# ---------------------------------------------------------------------------
# Part 3: t-SNE
# ---------------------------------------------------------------------------


def conditional_p(D2_row: np.ndarray, perplexity: float, tol: float = 1e-5, max_iter: int = 100):
    """For one point, with squared distances to the other points D2_row, find beta = 1/(2 sigma^2) by
    bisection so that p_j proportional to exp(-beta D2_j) has entropy log(perplexity) (in nats).
    Returns (p, beta)."""
    target = np.log(perplexity)
    lo, hi, beta = 0.0, np.inf, 1.0
    for _ in range(max_iter):
        logits = -beta * (D2_row - D2_row.min())
        p = np.exp(logits)
        p /= p.sum()
        H = -np.sum(p * np.log(np.maximum(p, 1e-300)))
        if abs(H - target) < tol:
            break
        if H > target:  # too flat: increase beta
            lo = beta
            beta = beta * 2 if hi == np.inf else (beta + hi) / 2
        else:
            hi = beta
            beta = (beta + lo) / 2
    return p, beta


def joint_p(X: np.ndarray, perplexity: float) -> np.ndarray:
    """Symmetrized t-SNE affinities P = (P_cond + P_cond^T) / (2n), zero diagonal."""
    n = len(X)
    D2 = sq_dists(X, X)
    P = np.zeros((n, n))
    for i in range(n):
        idx = np.r_[0:i, i + 1:n]
        P[i, idx], _ = conditional_p(D2[i, idx], perplexity)
    return (P + P.T) / (2 * n)


def tsne_grad(P: np.ndarray, Y: np.ndarray):
    """KL(P || Q) for Student-t affinities Q in the embedding, and its gradient
    4 sum_j (p_ij - q_ij) (y_i - y_j) / (1 + |y_i - y_j|^2)."""
    num = 1.0 / (1.0 + sq_dists(Y, Y))
    np.fill_diagonal(num, 0.0)
    Q = num / num.sum()
    PQ = (P - Q) * num
    grad = 4 * (np.diag(PQ.sum(1)) - PQ) @ Y
    mask = P > 0
    kl = float(np.sum(P[mask] * np.log(P[mask] / np.maximum(Q[mask], 1e-300))))
    return kl, grad


def tsne(X: np.ndarray, rng: np.random.Generator, perplexity: float = 30.0, n_iter: int = 750, lr: float = 200.0,
         exaggeration: float = 12.0, exaggeration_iters: int = 100):
    """Exact t-SNE: Y starts at 1e-4 * standard normal; gradient descent with momentum 0.5 for the first
    exaggeration_iters steps (with P multiplied by exaggeration) and 0.8 afterwards. Returns (Y, final KL)."""
    P = joint_p(X, perplexity)
    Y = 1e-4 * rng.standard_normal((len(X), 2))
    V = np.zeros_like(Y)
    kl = 0.0
    for t in range(n_iter):
        early = t < exaggeration_iters
        kl, g = tsne_grad(P * exaggeration if early else P, Y)
        V = (0.5 if early else 0.8) * V - lr * g
        Y = Y + V
    kl, _ = tsne_grad(P, Y)
    return Y, kl


def knn_preservation(X: np.ndarray, Y: np.ndarray, k: int = 10) -> float:
    """Average fraction of each point's k nearest neighbors in X that are also among its k nearest in Y."""
    def knn(Z):
        D = sq_dists(Z, Z)
        np.fill_diagonal(D, np.inf)
        return np.argsort(D, axis=1)[:, :k]
    a, b = knn(X), knn(Y)
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(X))]))


# ---------------------------------------------------------------------------
# Part 4: density estimation and anomaly detection
# ---------------------------------------------------------------------------


def kde_logpdf(X_train: np.ndarray, X_eval: np.ndarray, h: float) -> np.ndarray:
    """Gaussian kernel density estimate with bandwidth h, log density at each evaluation point."""
    n, d = X_train.shape
    D2 = sq_dists(X_eval, X_train)
    return logsumexp(-D2 / (2 * h * h), axis=1) - np.log(n) - 0.5 * d * np.log(2 * np.pi * h * h)


def kde_loo_loglik(X: np.ndarray, h: float) -> float:
    """Leave-one-out log-likelihood: sum_i log of the KDE built from the other n - 1 points at x_i."""
    n, d = X.shape
    D2 = sq_dists(X, X)
    np.fill_diagonal(D2, np.inf)
    lp = logsumexp(-D2 / (2 * h * h), axis=1) - np.log(n - 1) - 0.5 * d * np.log(2 * np.pi * h * h)
    return float(lp.sum())


def silverman_bandwidth(X: np.ndarray) -> float:
    """Silverman's rule of thumb (n (d + 2) / 4)^(-1/(d + 4)) times the average per-feature std."""
    n, d = X.shape
    return float((n * (d + 2) / 4) ** (-1 / (d + 4)) * X.std(0, ddof=1).mean())


def mahalanobis_scores(X_train: np.ndarray, X_eval: np.ndarray) -> np.ndarray:
    """Squared Mahalanobis distance of each evaluation point from the training mean and covariance."""
    mu = X_train.mean(0)
    S = np.cov(X_train.T)
    D = X_eval - mu
    return np.einsum("ij,jk,ik->i", D, np.linalg.inv(S), D)
