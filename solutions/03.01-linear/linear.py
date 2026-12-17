"""Reference solution for lab 03.01."""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: least squares
# ---------------------------------------------------------------------------


def vandermonde(x: np.ndarray, degree: int) -> np.ndarray:
    """Columns 1, x, x^2, ..., x^degree. (Given.)"""
    return np.vander(x, degree + 1, increasing=True)


def lstsq_normal(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.solve(X.T @ X, X.T @ y)


def lstsq_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Q, R = np.linalg.qr(X)
    return np.linalg.solve(R, Q.T @ y)  # R is triangular; solve is fine at this size


def hat_diagonal(X: np.ndarray) -> np.ndarray:
    """Leverages h_ii, the diagonal of X (X^T X)^-1 X^T, computed stably from a thin QR."""
    Q, _ = np.linalg.qr(X)
    return np.sum(Q**2, axis=1)


def loo_residuals(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leave-one-out residuals y_i - yhat_{-i}(x_i), without refitting: e_i / (1 - h_ii)."""
    w = lstsq_qr(X, y)
    return (y - X @ w) / (1 - hat_diagonal(X))


# ---------------------------------------------------------------------------
# Part 2: ridge and lasso
# ---------------------------------------------------------------------------


def ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """argmin ||y - Xw||^2 + lam ||w||^2, via the SVD."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return Vt.T @ ((s / (s**2 + lam)) * (U.T @ y))


def ridge_df(X: np.ndarray, lam: float) -> float:
    """Effective degrees of freedom: trace of the ridge hat matrix, sum s^2 / (s^2 + lam)."""
    s = np.linalg.svd(X, compute_uv=False)
    return float(np.sum(s**2 / (s**2 + lam)))


def soft_threshold(z, t):
    return np.sign(z) * np.maximum(np.abs(z) - t, 0.0)


def lasso_cd(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 500, tol: float = 1e-10, w0=None) -> np.ndarray:
    """argmin (1/2)||y - Xw||^2 + lam ||w||_1 by cyclic coordinate descent."""
    n, d = X.shape
    w = np.zeros(d) if w0 is None else w0.copy()
    col_sq = np.sum(X**2, axis=0)
    r = y - X @ w
    for _ in range(iters):
        max_change = 0.0
        for j in range(d):
            if col_sq[j] == 0:
                continue
            old = w[j]
            rho = X[:, j] @ r + col_sq[j] * old
            w[j] = soft_threshold(rho, lam) / col_sq[j]
            if w[j] != old:
                r -= X[:, j] * (w[j] - old)
                max_change = max(max_change, abs(w[j] - old))
        if max_change < tol:
            break
    return w


def lasso_lambda_max(X: np.ndarray, y: np.ndarray) -> float:
    """The smallest lam for which the lasso solution is all zeros."""
    return float(np.max(np.abs(X.T @ y)))


# ---------------------------------------------------------------------------
# Part 3: logistic and softmax regression
# ---------------------------------------------------------------------------


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # stable for any z (given)


def logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.0) -> float:
    """Mean binary cross-entropy for labels y in {0, 1}, plus (lam/2)||w||^2, computed stably."""
    z = X @ w
    return float(np.mean(np.logaddexp(0, z) - y * z) + 0.5 * lam * w @ w)


def logistic_grad(w, X, y, lam=0.0):
    return X.T @ (sigmoid(X @ w) - y) / len(y) + lam * w


def logistic_newton(X, y, lam=0.0, iters=50, tol=1e-10):
    """Newton's method (IRLS). Returns (w, list of losses, one per iterate including the start)."""
    n, d = X.shape
    w = np.zeros(d)
    losses = [logistic_loss(w, X, y, lam)]
    for _ in range(iters):
        p = sigmoid(X @ w)
        g = logistic_grad(w, X, y, lam)
        Hs = (X * (p * (1 - p))[:, None]).T @ X / n + lam * np.eye(d)
        w = w - np.linalg.solve(Hs, g)
        losses.append(logistic_loss(w, X, y, lam))
        if np.linalg.norm(g) < tol:
            break
    return w, losses


def logistic_gd(X, y, lr, iters, lam=0.0):
    """Plain gradient descent from zero. Returns (w, list of losses, one per iterate including the start)."""
    w = np.zeros(X.shape[1])
    losses = [logistic_loss(w, X, y, lam)]
    for _ in range(iters):
        w = w - lr * logistic_grad(w, X, y, lam)
        losses.append(logistic_loss(w, X, y, lam))
    return w, losses


def log_softmax(Z: np.ndarray) -> np.ndarray:
    m = Z.max(axis=1, keepdims=True)
    return Z - m - np.log(np.exp(Z - m).sum(axis=1, keepdims=True))


def softmax_loss_grad(W: np.ndarray, X: np.ndarray, y: np.ndarray):
    """Mean cross-entropy of softmax regression with weights W (d, K) and integer labels y; returns
    (loss, gradient with respect to W)."""
    n = len(y)
    L = log_softmax(X @ W)
    loss = -L[np.arange(n), y].mean()
    P = np.exp(L)
    P[np.arange(n), y] -= 1
    return float(loss), X.T @ P / n


# ---------------------------------------------------------------------------
# Part 4: generalized linear models
# ---------------------------------------------------------------------------


def poisson_irls(X, y, iters=50, tol=1e-10):
    """Poisson regression with the log link (mean exp(Xw)) by IRLS. Returns (w, iterations used)."""
    w = np.zeros(X.shape[1])
    for it in range(1, iters + 1):
        eta = X @ w
        mu = np.exp(eta)
        z = eta + (y - mu) / mu  # working response
        Wt = mu  # working weights: 1 / (g'(mu)^2 Var(y)) = mu for the canonical log link
        w_new = np.linalg.solve((X * Wt[:, None]).T @ X, (X * Wt[:, None]).T @ z)
        if np.max(np.abs(w_new - w)) < tol:
            return w_new, it
        w = w_new
    return w, iters
