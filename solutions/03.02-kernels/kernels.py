"""Reference solution for lab 03.02."""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Data (given)
# ---------------------------------------------------------------------------


def make_moons(n: int, noise: float, rng: np.random.Generator):
    """Two interleaving half circles; labels in {-1, +1}. (Given.)"""
    t = rng.uniform(0, np.pi, n)
    y = np.where(rng.random(n) < 0.5, 1, -1)
    X = np.where(y[:, None] == 1, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return X + noise * rng.standard_normal((n, 2)), y


def make_blobs(n: int, sep: float, rng: np.random.Generator):
    """Two Gaussian clouds at (+-sep/2, 0); labels in {-1, +1}. (Given.)"""
    y = np.where(rng.random(n) < 0.5, 1, -1)
    return rng.standard_normal((n, 2)) + np.c_[y * sep / 2, np.zeros(n)], y


# ---------------------------------------------------------------------------
# Part 1: kernels
# ---------------------------------------------------------------------------


def sq_dists(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Matrix of squared Euclidean distances, clipped at 0."""
    d = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.maximum(d, 0.0)


def linear_kernel(A, B):
    return A @ B.T


def poly_kernel(A, B, degree: int = 2, c: float = 1.0):
    return (A @ B.T + c) ** degree


def rbf_kernel(A, B, gamma: float):
    return np.exp(-gamma * sq_dists(A, B))


def poly2_features(X: np.ndarray) -> np.ndarray:
    """Explicit feature map phi with phi(x).phi(z) = (x.z + 1)^2."""
    n, d = X.shape
    cols = [np.ones(n)]
    cols += [np.sqrt(2) * X[:, i] for i in range(d)]
    cols += [X[:, i] ** 2 for i in range(d)]
    cols += [np.sqrt(2) * X[:, i] * X[:, j] for i in range(d) for j in range(i + 1, d)]
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# Part 2: support vector machines
# ---------------------------------------------------------------------------


def svm_smo(K: np.ndarray, y: np.ndarray, C: float, tol: float = 1e-3, max_iter: int = 100000):
    """Solve the soft-margin SVM dual by SMO with maximal-violating-pair selection.
    Returns (alpha, b, iterations)."""
    n = len(y)
    y = y.astype(float)
    alpha = np.zeros(n)
    G = -np.ones(n)  # gradient of (1/2) a^T Q a - 1^T a, Q = yy^T * K
    it = 0
    for it in range(1, max_iter + 1):
        score = -y * G
        up = ((y > 0) & (alpha < C)) | ((y < 0) & (alpha > 0))
        low = ((y < 0) & (alpha < C)) | ((y > 0) & (alpha > 0))
        i = np.flatnonzero(up)[np.argmax(score[up])]
        j = np.flatnonzero(low)[np.argmin(score[low])]
        gap = score[i] - score[j]
        if gap < tol:
            break
        a = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        t = gap / a
        t = min(t, C - alpha[i] if y[i] > 0 else alpha[i])
        t = min(t, alpha[j] if y[j] > 0 else C - alpha[j])
        alpha[i] += y[i] * t
        alpha[j] -= y[j] * t
        G += t * y * (K[:, i] - K[:, j])
    score = -y * G
    free = (alpha > 1e-8) & (alpha < C - 1e-8)
    if free.any():
        b = float(score[free].mean())
    else:
        up = ((y > 0) & (alpha < C)) | ((y < 0) & (alpha > 0))
        low = ((y < 0) & (alpha < C)) | ((y > 0) & (alpha > 0))
        b = float((score[up].max() + score[low].min()) / 2)
    return alpha, b, it


def svm_decision(alpha, b, y, K_test_train):
    """f(x) = sum_i alpha_i y_i k(x, x_i) + b for each test row."""
    return K_test_train @ (alpha * y) + b


def svm_dual_objective(alpha, y, K) -> float:
    """sum(alpha) - (1/2) sum_ij alpha_i alpha_j y_i y_j K_ij (to be maximized)."""
    v = alpha * y
    return float(alpha.sum() - 0.5 * v @ K @ v)


def svm_primal_objective(w, b, X, y, C) -> float:
    """(1/2)||w||^2 + C sum_i max(0, 1 - y_i (w.x_i + b))."""
    return float(0.5 * w @ w + C * np.maximum(0, 1 - y * (X @ w + b)).sum())


def pegasos(X, y, lam: float, epochs: int, rng: np.random.Generator):
    """Stochastic subgradient descent on (lam/2)||w||^2 + mean hinge loss (no bias), step 1/(lam t)."""
    n, d = X.shape
    w = np.zeros(d)
    t = 0
    for _ in range(epochs):
        for i in rng.permutation(n):
            t += 1
            eta = 1.0 / (lam * t)
            if y[i] * (X[i] @ w) < 1:
                w = (1 - eta * lam) * w + eta * y[i] * X[i]
            else:
                w = (1 - eta * lam) * w
    return w


# ---------------------------------------------------------------------------
# Part 3: kernel ridge regression and random features
# ---------------------------------------------------------------------------


def kernel_ridge_fit(K: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Dual coefficients alpha = (K + lam I)^-1 y."""
    return np.linalg.solve(K + lam * np.eye(len(y)), y)


def kernel_ridge_predict(alpha: np.ndarray, K_test_train: np.ndarray) -> np.ndarray:
    return K_test_train @ alpha


def random_fourier_features(X: np.ndarray, gamma: float, D: int, rng: np.random.Generator):
    """Features z(x) of dimension D with z(x).z(x') ~ exp(-gamma ||x - x'||^2). Returns (Z, (W, b)) so
    the same map can be applied to other points with rff_transform."""
    d = X.shape[1]
    W = rng.standard_normal((d, D)) * np.sqrt(2 * gamma)
    b = rng.uniform(0, 2 * np.pi, D)
    return rff_transform(X, (W, b)), (W, b)


def rff_transform(X, params):
    W, b = params
    return np.sqrt(2.0 / W.shape[1]) * np.cos(X @ W + b)
