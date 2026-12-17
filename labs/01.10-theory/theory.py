"""Lab 01.10: learning theory.

Part 1: generalization bounds - the finite-class bound against simulation, Rademacher complexity of a
        linear class, and shattering by halfplanes (VC dimension).
Part 2: double descent - random-features regression across the interpolation threshold.
Part 3: implicit bias - gradient descent finds the minimum-norm solution of least squares and the
        maximum-margin direction of separable logistic regression.
Part 4: the neural tangent kernel - measure how much a network's kernel moves during training as the
        width grows.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.10-theory
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from scipy.optimize import linprog, minimize

# ---------------------------------------------------------------------------
# Part 1: generalization bounds and capacity
# ---------------------------------------------------------------------------


def finite_class_bound(n: int, num_hypotheses: int, delta: float) -> float:
    """Hoeffding plus a union bound over a finite class: with probability at least 1 - delta, every
    hypothesis has |true risk - empirical risk| <= sqrt((log(num_hypotheses) + log(2 / delta)) / (2n)).
    Return that bound.
    """
    raise NotImplementedError  # TODO


def threshold_erm(x: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> int:
    """Empirical risk minimization over threshold classifiers h_t(x) = 1[x >= t]: return the index of the
    threshold with the fewest training errors on (x, y) (the first one if tied). Vectorize over thresholds.
    """
    raise NotImplementedError  # TODO


def threshold_true_risk(t: float, noise: float, t_star: float = 0.3) -> float:
    """Risk of 1[x >= t] when x ~ U[0, 1], y = 1[x >= t_star] flipped with probability `noise`. (Given.)"""
    return noise + (1 - 2 * noise) * abs(t - t_star)


def erm_generalization_gaps(n: int, num_thresholds: int, noise: float, trials: int, rng: np.random.Generator) -> np.ndarray:
    """Run `trials` experiments. In each, draw n points x ~ U[0, 1] (rng.random(n)), set y = 1[x >= 0.3]
    and flip each label with probability `noise` (rng.random(n) < noise), pick the ERM among
    np.linspace(0, 1, num_thresholds), and record true risk minus empirical risk of the chosen threshold
    (use threshold_true_risk). Return the array of gaps.
    """
    raise NotImplementedError  # TODO


def rademacher_linear(X: np.ndarray, B: float, n_draws: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate of the empirical Rademacher complexity of {x -> w . x : ||w|| <= B} on the rows
    of X: E_sigma sup_w (1/n) sum_i sigma_i w . x_i. The sup has a closed form (Cauchy-Schwarz):
    (B / n) ||sum_i sigma_i x_i||. Average it over n_draws random sign vectors (rng.choice([-1.0, 1.0], ...)).
    """
    raise NotImplementedError  # TODO


def rademacher_linear_bound(X: np.ndarray, B: float) -> float:
    """The upper bound B * sqrt(sum_i ||x_i||^2) / n, from Jensen's inequality."""
    raise NotImplementedError  # TODO


def linearly_separable(X: np.ndarray, y: np.ndarray) -> bool:
    """Whether some (w, b) has y_i (w . x_i + b) > 0 for all i, with labels y in {0, 1} mapped to -1/+1.
    Solve the feasibility linear program y_i (w . x_i + b) >= 1 with scipy.optimize.linprog (zero
    objective, free variables, method='highs'); it is feasible exactly when res.status == 0.
    """
    raise NotImplementedError  # TODO


def shattered_by_halfspaces(X: np.ndarray) -> bool:
    """Whether every one of the 2^n labelings of the rows of X is linearly separable."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: double descent
# ---------------------------------------------------------------------------


def make_regression(n_train: int, n_test: int, d: int = 20, noise: float = 0.1, seed: int = 0):
    """y = a nonlinear function of x plus noise. (Given.)"""
    r = np.random.default_rng(seed)
    beta = r.normal(size=d) / math.sqrt(d)
    X = r.normal(size=(n_train + n_test, d))
    y = np.tanh(2 * X @ beta) + noise * r.normal(size=n_train + n_test)
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def relu_features(X: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Random ReLU features: max(X W, 0) / sqrt(number of features)."""
    raise NotImplementedError  # TODO


def min_norm_regression(Phi: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    """Least squares weights for features Phi. With ridge == 0, the minimum-norm solution pinv(Phi) @ y
    (which interpolates when there are more features than examples). With ridge > 0, the ridge solution,
    computed in the n x n dual form Phi^T (Phi Phi^T + ridge I)^(-1) y.
    """
    raise NotImplementedError  # TODO


def random_features_test_error(n_features: int, ridge: float = 0.0, n_train: int = 200, seed: int = 0) -> float:
    """Test mean squared error of random-features regression. Get data from
    make_regression(n_train, 2000, seed=seed); draw W with shape (d, n_features) from
    np.random.default_rng(seed + 1).normal(...) / sqrt(d); fit min_norm_regression on the training
    features (with the given ridge) and evaluate on the test features.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: implicit bias of gradient descent
# ---------------------------------------------------------------------------


def gd_least_squares(X: np.ndarray, y: np.ndarray, lr: float, steps: int) -> np.ndarray:
    """Gradient descent on (1 / 2n) ||X w - y||^2 from w = 0. Return the final w."""
    raise NotImplementedError  # TODO


def gd_logistic(X: np.ndarray, s: np.ndarray, lr: float, record: list[int]) -> list[np.ndarray]:
    """Gradient descent from w = 0 on the logistic loss (1/n) sum_i log(1 + exp(-s_i w . x_i)), labels
    s in {-1, +1}, with a fixed learning rate. Return copies of w after each step count in `record`
    (in increasing order). Compute sigmoid(-m) stably, for example as (1 - tanh(m / 2)) / 2.
    """
    raise NotImplementedError  # TODO


def max_margin_direction(X: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Unit vector of the hard-margin SVM through the origin: minimize ||w||^2 subject to s_i w . x_i >= 1.
    Use scipy.optimize.minimize with method='SLSQP', inequality constraints with their Jacobian, and a
    feasible-ish start such as 10 * lstsq(X, s). Return w / ||w||.
    """
    raise NotImplementedError  # TODO


def normalized_margin(w: np.ndarray, X: np.ndarray, s: np.ndarray) -> float:
    """min_i s_i w . x_i / ||w||."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: the neural tangent kernel
# ---------------------------------------------------------------------------


def init_two_layer(width: int, d: int = 2, seed: int = 0) -> list[torch.Tensor]:
    """[W (width x d), a (width,)], standard normal, for f(x) = a . tanh(W x) / sqrt(width). (Given.)"""
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(width, d, generator=g, dtype=torch.float64), torch.randn(width, generator=g, dtype=torch.float64)]


def two_layer(params: list[torch.Tensor], X: torch.Tensor) -> torch.Tensor:
    """The network in NTK parameterization. (Given.)"""
    W, a = params
    return torch.tanh(X @ W.T) @ a / math.sqrt(len(a))


def empirical_ntk(params: list[torch.Tensor], X: torch.Tensor) -> torch.Tensor:
    """The empirical neural tangent kernel K = J J^T on the rows of X, where row i of J is the gradient of
    two_layer(params, x_i) with respect to all parameters, flattened and concatenated.
    """
    raise NotImplementedError  # TODO


def ntk_movement(width: int, steps: int = 500, lr: float = 0.5, seed: int = 0) -> tuple[float, float, float]:
    """Train two_layer of the given width (init_two_layer(width, seed=seed)) by full-batch gradient descent
    on (1/2) mean squared error, for `steps` steps with learning rate lr, on the data
        X = torch.randn(20, 2, generator=torch.Generator().manual_seed(100), dtype=torch.float64)
        y = sin(3 x_1) cos(2 x_2).
    Return (||K_end - K_0||_F / ||K_0||_F, ||W_end - W_0||_F / ||W_0||_F, final loss).
    """
    raise NotImplementedError  # TODO

