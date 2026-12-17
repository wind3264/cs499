"""Lab 03.01: linear models and generalized linear models.

Part 1: least squares - normal equations versus QR, leverage, and leave-one-out residuals without refitting.
Part 2: ridge regression through the SVD, effective degrees of freedom, and the lasso by coordinate descent.
Part 3: logistic regression by gradient descent and by Newton's method, separable data, and softmax
        regression with a numerically stable cross-entropy.
Part 4: Poisson regression, a generalized linear model, by iteratively reweighted least squares.

X is an (n, d) design matrix (include a column of ones yourself if you want an intercept); y has length n.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/03.01-linear
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: least squares
# ---------------------------------------------------------------------------


def vandermonde(x: np.ndarray, degree: int) -> np.ndarray:
    """Columns 1, x, x^2, ..., x^degree. (Given.)"""
    return np.vander(x, degree + 1, increasing=True)


def lstsq_normal(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares by solving the normal equations X^T X w = X^T y."""
    raise NotImplementedError  # TODO


def lstsq_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Least squares through a thin QR factorization X = QR: solve R w = Q^T y."""
    raise NotImplementedError  # TODO


def hat_diagonal(X: np.ndarray) -> np.ndarray:
    """The leverages h_ii (the diagonal of the hat matrix X (X^T X)^-1 X^T). Compute them from a thin QR:
    h_ii is the squared norm of row i of Q.
    """
    raise NotImplementedError  # TODO


def loo_residuals(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Leave-one-out residuals y_i - (prediction for x_i from the fit without point i), computed from one fit:
    e_i / (1 - h_ii), where e is the ordinary residual.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: ridge and lasso
# ---------------------------------------------------------------------------


def ridge(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """argmin ||y - Xw||^2 + lam ||w||^2, computed from the thin SVD X = U diag(s) V^T as
    V diag(s / (s^2 + lam)) U^T y.
    """
    raise NotImplementedError  # TODO


def ridge_df(X: np.ndarray, lam: float) -> float:
    """Effective degrees of freedom of ridge: the trace of its hat matrix, sum over singular values of
    s^2 / (s^2 + lam).
    """
    raise NotImplementedError  # TODO


def soft_threshold(z, t):
    """sign(z) * max(|z| - t, 0), elementwise."""
    raise NotImplementedError  # TODO


def lasso_cd(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 500, tol: float = 1e-10, w0=None) -> np.ndarray:
    """argmin (1/2)||y - Xw||^2 + lam ||w||_1 by cyclic coordinate descent from w0 (default zeros). Keep the
    residual r = y - Xw up to date. For each j: rho = X_j . r + ||X_j||^2 w_j, then
    w_j = soft_threshold(rho, lam) / ||X_j||^2 (skip all-zero columns). Stop after `iters` sweeps or when
    no coordinate changed by more than tol in a sweep.
    """
    raise NotImplementedError  # TODO


def lasso_lambda_max(X: np.ndarray, y: np.ndarray) -> float:
    """The smallest lam for which the lasso solution is exactly zero: max_j |X_j . y|."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: logistic and softmax regression
# ---------------------------------------------------------------------------


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))  # stable for any z (given)


def logistic_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.0) -> float:
    """Mean binary cross-entropy for labels y in {0, 1} with logits z = Xw, plus (lam/2)||w||^2. Use
    log(1 + e^z) - y z with np.logaddexp so that large |z| neither overflows nor loses precision.
    """
    raise NotImplementedError  # TODO


def logistic_grad(w, X, y, lam=0.0):
    """Gradient of logistic_loss: X^T (sigmoid(Xw) - y) / n + lam w."""
    raise NotImplementedError  # TODO


def logistic_newton(X, y, lam=0.0, iters=50, tol=1e-10):
    """Newton's method from w = 0. Each step solves H dw = g with H = X^T diag(p(1-p)) X / n + lam I and
    sets w -= dw. Record the loss of every iterate, the start included; stop after `iters` steps or once
    the gradient norm (before the step) is below tol. Returns (w, losses).
    """
    raise NotImplementedError  # TODO


def logistic_gd(X, y, lr, iters, lam=0.0):
    """Gradient descent with a fixed learning rate from w = 0 for exactly `iters` steps. Returns (w, losses),
    with the loss of every iterate, the start included.
    """
    raise NotImplementedError  # TODO


def log_softmax(Z: np.ndarray) -> np.ndarray:
    """Row-wise log-softmax, stable for huge logits: subtract each row's max before exponentiating."""
    raise NotImplementedError  # TODO


def softmax_loss_grad(W: np.ndarray, X: np.ndarray, y: np.ndarray):
    """Softmax regression with weights W (d, K) and integer labels y. Returns (mean cross-entropy, gradient
    with respect to W). The gradient is X^T (P - Y) / n, where P holds the predicted probabilities and Y
    the one-hot labels.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: generalized linear models
# ---------------------------------------------------------------------------


def poisson_irls(X, y, iters=50, tol=1e-10):
    """Poisson regression with mean exp(Xw), by iteratively reweighted least squares from w = 0. Each step:
    eta = Xw, mu = exp(eta), working response z = eta + (y - mu) / mu, weights mu; solve the weighted least
    squares problem (X^T M X) w = X^T M z with M = diag(mu). Stop when no coefficient changes by more than
    tol. Returns (w, number of iterations).
    """
    raise NotImplementedError  # TODO

