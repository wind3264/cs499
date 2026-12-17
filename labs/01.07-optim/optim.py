"""Lab 01.07: optimization I.

Part 1: gradient descent on convex problems, and the constants that govern its rate.
Part 2: SGD - minibatch gradient noise, the noise floor of a constant step size, and learning-rate schedules.
Part 3: constraints - Euclidean projections, projected gradient descent, and checking KKT conditions.
Part 4: the edge of stability - track the sharpness (top Hessian eigenvalue) of a network during
        full-batch gradient descent, and watch it settle at 2 / learning rate.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.07-optim
"""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: gradient descent on convex problems
# ---------------------------------------------------------------------------


def gradient_descent(grad, x0: np.ndarray, lr: float, steps: int) -> np.ndarray:
    """Run x <- x - lr * grad(x) for `steps` steps. Return all iterates, shape (steps + 1, dim),
    including x0.
    """
    raise NotImplementedError  # TODO


def smoothness_and_strong_convexity(H: np.ndarray) -> tuple[float, float]:
    """For a quadratic with Hessian H (symmetric PSD), return (L, mu): its largest eigenvalue and its
    smallest eigenvalue clipped at 0.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: stochastic gradient descent and schedules
# ---------------------------------------------------------------------------


def minibatch_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Gradient of the least-squares loss (1 / 2b) ||X_b w - y_b||^2 on the rows `idx` (b = len(idx))."""
    raise NotImplementedError  # TODO


def minibatch_grad_variance(X, y, w, batch: int, trials: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate of E||g_B - g||^2: the squared distance between a minibatch gradient (batch
    size `batch`, rows drawn without replacement with rng.choice) and the full-batch gradient, averaged
    over `trials` draws.
    """
    raise NotImplementedError  # TODO


def sgd_least_squares(X, y, lr_fn, steps: int, batch: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """SGD on (1/2) mean (Xw - y)^2 from w = 0, with step size lr_fn(t) at step t and minibatches of size
    `batch` drawn without replacement. Return (w, losses), where losses[t] is the full-data loss after
    step t.
    """
    raise NotImplementedError  # TODO


def lr_schedule(step: int, total: int, peak: float, warmup: int, kind: str = "cosine", decay_frac: float = 0.2) -> float:
    """Learning rate at `step` of `total`.

    Linear warmup from peak / warmup to peak over the first `warmup` steps (step 0 gives peak / warmup),
    then by `kind`: 'constant'; 'cosine' (from peak to 0 over the remaining steps); 'linear' (to 0);
    or 'wsd' (warmup-stable-decay: hold peak, then decay linearly to 0 over the last decay_frac * total
    steps). Raise ValueError for an unknown kind.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: constraints
# ---------------------------------------------------------------------------


def project_simplex(v: np.ndarray) -> np.ndarray:
    """Euclidean projection of v onto the probability simplex {x >= 0, sum x = 1}.

    The answer is max(v - theta, 0) for the threshold theta that makes it sum to 1. Find theta by
    sorting v in decreasing order (Duchi et al. 2008); O(n log n), no loops over candidate thetas
    in Python beyond what NumPy does.
    """
    raise NotImplementedError  # TODO


def project_l2_ball(v: np.ndarray, radius: float) -> np.ndarray:
    """Euclidean projection of v onto the ball of the given radius."""
    raise NotImplementedError  # TODO


def projected_gradient_descent(grad, project, x0: np.ndarray, lr: float, steps: int) -> np.ndarray:
    """x <- project(x - lr * grad(x)), starting from project(x0). Return the final x."""
    raise NotImplementedError  # TODO


def simplex_kkt_residual(Q: np.ndarray, c: np.ndarray, x: np.ndarray, tol: float = 1e-8) -> float:
    """How far x is from satisfying the KKT conditions of min (1/2) x^T Q x + c^T x over the simplex.

    With g = Qx + c and the support S = {i : x_i > tol}, the conditions are: g_i = -lambda on S (for one
    lambda), g_i >= -lambda off S, and x on the simplex. Estimate lambda as -mean(g[S]); return the largest
    violation among: max |g_i + lambda| on S, max(-(g_i + lambda), 0) off S, and primal infeasibility
    (|sum x - 1| plus the most negative entry).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: the edge of stability
# ---------------------------------------------------------------------------


def make_regression(n: int = 256, seed: int = 0):
    """A small nonlinear regression problem. (Given.)"""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, 4, generator=g, dtype=torch.float64)
    y = torch.sin(X @ torch.randn(4, 1, generator=g, dtype=torch.float64)) + 0.1 * torch.randn(n, 1, generator=g, dtype=torch.float64)
    return X, y


def init_mlp(seed: int = 1) -> list[torch.Tensor]:
    """A 4 -> 64 -> 64 -> 1 tanh MLP. (Given.)"""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    return [r(4, 64) / 2, torch.zeros(64, dtype=torch.float64), r(64, 64) / 8, torch.zeros(64, dtype=torch.float64), r(64, 1) / 8, torch.zeros(1, dtype=torch.float64)]


def mlp_loss(params: list[torch.Tensor], X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Mean squared error of the tanh MLP. (Given.)"""
    W1, b1, W2, b2, W3, b3 = params
    h = torch.tanh(X @ W1 + b1)
    h = torch.tanh(h @ W2 + b2)
    return ((h @ W3 + b3 - y) ** 2).mean()


def sharpness(loss_fn, params: list[torch.Tensor], iters: int = 20, seed: int = 0) -> float:
    """Largest eigenvalue of the Hessian of loss_fn at params, by power iteration with Hessian-vector
    products (lesson 01.02): compute the gradient with create_graph=True, then repeatedly apply
    torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True). Start from a random vector
    (torch.Generator().manual_seed(seed)), normalize each iteration, and return the Rayleigh quotient v . Hv.
    """
    raise NotImplementedError  # TODO


def train_and_track(lr: float, steps: int, every: int) -> list[tuple[int, float, float]]:
    """Full-batch gradient descent on mlp_loss for make_regression() from init_mlp(), with the given
    learning rate. Every `every` steps (including step 0 and the last), record (step, loss, sharpness)
    before taking that step. Return the list of records.
    """
    raise NotImplementedError  # TODO

