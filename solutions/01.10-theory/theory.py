"""Reference solution for lab 01.10."""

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
    return math.sqrt((math.log(num_hypotheses) + math.log(2 / delta)) / (2 * n))


def threshold_erm(x: np.ndarray, y: np.ndarray, thresholds: np.ndarray) -> int:
    preds = x[None, :] >= thresholds[:, None]
    errors = (preds != y[None, :].astype(bool)).mean(axis=1)
    return int(np.argmin(errors))


def threshold_true_risk(t: float, noise: float, t_star: float = 0.3) -> float:
    """Risk of 1[x >= t] when x ~ U[0, 1], y = 1[x >= t_star] flipped with probability `noise`. (Given.)"""
    return noise + (1 - 2 * noise) * abs(t - t_star)


def erm_generalization_gaps(n: int, num_thresholds: int, noise: float, trials: int, rng: np.random.Generator) -> np.ndarray:
    thresholds = np.linspace(0, 1, num_thresholds)
    gaps = np.empty(trials)
    for k in range(trials):
        x = rng.random(n)
        y = (x >= 0.3) ^ (rng.random(n) < noise)
        i = threshold_erm(x, y, thresholds)
        emp = np.mean((x >= thresholds[i]) != y)
        gaps[k] = threshold_true_risk(thresholds[i], noise) - emp
    return gaps


def rademacher_linear(X: np.ndarray, B: float, n_draws: int, rng: np.random.Generator) -> float:
    n = len(X)
    sigma = rng.choice([-1.0, 1.0], size=(n_draws, n))
    return float(B / n * np.linalg.norm(sigma @ X, axis=1).mean())


def rademacher_linear_bound(X: np.ndarray, B: float) -> float:
    return float(B * math.sqrt(np.sum(X**2)) / len(X))


def linearly_separable(X: np.ndarray, y: np.ndarray) -> bool:
    n, d = X.shape
    s = np.where(y > 0, 1.0, -1.0)
    # Variables (w, b); constraints -s_i (w . x_i + b) <= -1.
    A = -s[:, None] * np.hstack([X, np.ones((n, 1))])
    res = linprog(np.zeros(d + 1), A_ub=A, b_ub=-np.ones(n), bounds=[(None, None)] * (d + 1), method="highs")
    return res.status == 0


def shattered_by_halfspaces(X: np.ndarray) -> bool:
    return all(linearly_separable(X, np.array(lab)) for lab in itertools.product([0, 1], repeat=len(X)))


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
    return np.maximum(X @ W, 0) / math.sqrt(W.shape[1])


def min_norm_regression(Phi: np.ndarray, y: np.ndarray, ridge: float = 0.0) -> np.ndarray:
    if ridge == 0:
        return np.linalg.pinv(Phi) @ y
    n = len(y)
    return Phi.T @ np.linalg.solve(Phi @ Phi.T + ridge * np.eye(n), y)


def random_features_test_error(n_features: int, ridge: float = 0.0, n_train: int = 200, seed: int = 0) -> float:
    Xtr, ytr, Xte, yte = make_regression(n_train, 2000, seed=seed)
    W = np.random.default_rng(seed + 1).normal(size=(Xtr.shape[1], n_features)) / math.sqrt(Xtr.shape[1])
    w = min_norm_regression(relu_features(Xtr, W), ytr, ridge)
    return float(np.mean((relu_features(Xte, W) @ w - yte) ** 2))


# ---------------------------------------------------------------------------
# Part 3: implicit bias of gradient descent
# ---------------------------------------------------------------------------


def gd_least_squares(X: np.ndarray, y: np.ndarray, lr: float, steps: int) -> np.ndarray:
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        w -= lr * X.T @ (X @ w - y) / len(y)
    return w


def gd_logistic(X: np.ndarray, s: np.ndarray, lr: float, record: list[int]) -> list[np.ndarray]:
    w = np.zeros(X.shape[1])
    out = []
    Z = s[:, None] * X
    for t in range(1, max(record) + 1):
        m = Z @ w
        w += lr * Z.T @ (0.5 * (1 - np.tanh(m / 2))) / len(s)  # sigmoid(-m) = (1 - tanh(m / 2)) / 2
        if t in record:
            out.append(w.copy())
    return out


def max_margin_direction(X: np.ndarray, s: np.ndarray) -> np.ndarray:
    d = X.shape[1]
    cons = {"type": "ineq", "fun": lambda w: s * (X @ w) - 1, "jac": lambda w: s[:, None] * X}
    w0 = np.linalg.lstsq(X, s, rcond=None)[0] * 10
    res = minimize(lambda w: w @ w, w0, jac=lambda w: 2 * w, constraints=[cons], method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    return res.x / np.linalg.norm(res.x)


def normalized_margin(w: np.ndarray, X: np.ndarray, s: np.ndarray) -> float:
    return float(np.min(s * (X @ w)) / np.linalg.norm(w))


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
    params = [p.detach().requires_grad_() for p in params]
    rows = []
    for i in range(len(X)):
        grads = torch.autograd.grad(two_layer(params, X[i : i + 1]).sum(), params)
        rows.append(torch.cat([g.reshape(-1) for g in grads]))
    J = torch.stack(rows)
    return J @ J.T


def ntk_movement(width: int, steps: int = 500, lr: float = 0.5, seed: int = 0) -> tuple[float, float, float]:
    g = torch.Generator().manual_seed(100)
    X = torch.randn(20, 2, generator=g, dtype=torch.float64)
    y = torch.sin(3 * X[:, 0]) * torch.cos(2 * X[:, 1])
    params = init_two_layer(width, seed=seed)
    K0 = empirical_ntk(params, X)
    W0 = params[0].clone()
    for _ in range(steps):
        params = [p.detach().requires_grad_() for p in params]
        loss = 0.5 * ((two_layer(params, X) - y) ** 2).mean()
        grads = torch.autograd.grad(loss, params)
        params = [p - lr * gr for p, gr in zip(params, grads)]
    K1 = empirical_ntk(params, X)
    final = float(0.5 * ((two_layer(params, X).detach() - y) ** 2).mean())
    rel_k = float(torch.linalg.norm(K1 - K0) / torch.linalg.norm(K0))
    rel_w = float(torch.linalg.norm(params[0].detach() - W0) / torch.linalg.norm(W0))
    return rel_k, rel_w, final
