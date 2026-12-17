"""Lab 03.02: kernel methods and support vector machines.

Part 1: kernels - squared distances, the linear, polynomial, and RBF kernels, and an explicit feature map
        for the degree-2 polynomial kernel.
Part 2: support vector machines - the soft-margin dual solved by SMO, the primal and dual objectives,
        and the Pegasos stochastic subgradient method for the primal.
Part 3: kernel ridge regression (the representer theorem in action) and random Fourier features.

Labels for classification are in {-1, +1}. Kernel matrices are dense numpy arrays.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/03.02-kernels
"""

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
    """Matrix of squared Euclidean distances between the rows of A and the rows of B, computed as
    ||a||^2 + ||b||^2 - 2 a.b with matrix products, and clipped at 0 (rounding can make it slightly negative).
    """
    raise NotImplementedError  # TODO


def linear_kernel(A, B):
    """k(a, b) = a.b for all pairs of rows."""
    raise NotImplementedError  # TODO


def poly_kernel(A, B, degree: int = 2, c: float = 1.0):
    """k(a, b) = (a.b + c)^degree for all pairs of rows."""
    raise NotImplementedError  # TODO


def rbf_kernel(A, B, gamma: float):
    """k(a, b) = exp(-gamma ||a - b||^2) for all pairs of rows."""
    raise NotImplementedError  # TODO


def poly2_features(X: np.ndarray) -> np.ndarray:
    """An explicit feature map phi with phi(x).phi(z) = (x.z + 1)^2. Columns, in order: 1; sqrt(2) x_i for each
    i; x_i^2 for each i; sqrt(2) x_i x_j for each pair i < j.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: support vector machines
# ---------------------------------------------------------------------------


def svm_smo(K: np.ndarray, y: np.ndarray, C: float, tol: float = 1e-3, max_iter: int = 100000):
    """Solve the soft-margin SVM dual: minimize (1/2) a^T Q a - sum(a) with Q_ij = y_i y_j K_ij, subject to
    0 <= a_i <= C and sum_i y_i a_i = 0. Use SMO with maximal-violating-pair selection:
      keep the gradient G = Q a - 1 (initially a = 0, G = -1) and the scores s = -y * G;
      I_up = {y = +1 and a < C} or {y = -1 and a > 0};  I_low = {y = -1 and a < C} or {y = +1 and a > 0};
      i = argmax of s over I_up, j = argmin of s over I_low; stop when s_i - s_j < tol;
      move a_i += y_i t and a_j -= y_j t with t = (s_i - s_j) / max(K_ii + K_jj - 2 K_ij, 1e-12), clipped so
      both stay in [0, C]; then update G += t * y * (K[:, i] - K[:, j]).
    The bias b is the mean of s over free points (1e-8 < a < C - 1e-8), or, if there are none, the midpoint
    of max s over I_up and min s over I_low. Returns (alpha, b, number of iterations).
    """
    raise NotImplementedError  # TODO


def svm_decision(alpha, b, y, K_test_train):
    """f(x) = sum_i alpha_i y_i k(x, x_i) + b for each row of K_test_train."""
    raise NotImplementedError  # TODO


def svm_dual_objective(alpha, y, K) -> float:
    """sum(alpha) - (1/2) sum_ij alpha_i alpha_j y_i y_j K_ij."""
    raise NotImplementedError  # TODO


def svm_primal_objective(w, b, X, y, C) -> float:
    """(1/2)||w||^2 + C sum_i max(0, 1 - y_i (w.x_i + b))."""
    raise NotImplementedError  # TODO


def pegasos(X, y, lam: float, epochs: int, rng: np.random.Generator):
    """Pegasos (Shalev-Shwartz et al.): stochastic subgradient descent on
    (lam/2)||w||^2 + mean hinge loss, with no bias term, from w = 0. In each epoch visit the points in the
    order rng.permutation(n); at step t (counting from 1 across epochs) use eta = 1/(lam t), and set
    w = (1 - eta lam) w + eta y_i x_i if y_i w.x_i < 1, otherwise w = (1 - eta lam) w.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: kernel ridge regression and random features
# ---------------------------------------------------------------------------


def kernel_ridge_fit(K: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    """Dual coefficients of kernel ridge regression: alpha = (K + lam I)^-1 y."""
    raise NotImplementedError  # TODO


def kernel_ridge_predict(alpha: np.ndarray, K_test_train: np.ndarray) -> np.ndarray:
    """Predictions K_test_train @ alpha."""
    raise NotImplementedError  # TODO


def random_fourier_features(X: np.ndarray, gamma: float, D: int, rng: np.random.Generator):
    """Random Fourier features for the RBF kernel exp(-gamma ||x - x'||^2) (Rahimi and Recht): draw
    W = rng.standard_normal((d, D)) * sqrt(2 gamma), then b = rng.uniform(0, 2 pi, D), in that order, and
    return (rff_transform(X, (W, b)), (W, b)).
    """
    raise NotImplementedError  # TODO


def rff_transform(X, params):
    """z(x) = sqrt(2 / D) cos(x W + b), row by row."""
    raise NotImplementedError  # TODO

