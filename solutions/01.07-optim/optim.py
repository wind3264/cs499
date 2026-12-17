"""Reference solution for lab 01.07."""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: gradient descent on convex problems
# ---------------------------------------------------------------------------


def gradient_descent(grad, x0: np.ndarray, lr: float, steps: int) -> np.ndarray:
    xs = [np.array(x0, dtype=float)]
    for _ in range(steps):
        xs.append(xs[-1] - lr * grad(xs[-1]))
    return np.array(xs)


def smoothness_and_strong_convexity(H: np.ndarray) -> tuple[float, float]:
    ev = np.linalg.eigvalsh(H)
    return float(ev[-1]), float(max(ev[0], 0.0))


# ---------------------------------------------------------------------------
# Part 2: stochastic gradient descent and schedules
# ---------------------------------------------------------------------------


def minibatch_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, idx: np.ndarray) -> np.ndarray:
    Xb = X[idx]
    return Xb.T @ (Xb @ w - y[idx]) / len(idx)


def minibatch_grad_variance(X, y, w, batch: int, trials: int, rng: np.random.Generator) -> float:
    full = X.T @ (X @ w - y) / len(y)
    sq = [np.sum((minibatch_grad(X, y, w, rng.choice(len(y), batch, replace=False)) - full) ** 2) for _ in range(trials)]
    return float(np.mean(sq))


def sgd_least_squares(X, y, lr_fn, steps: int, batch: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    w = np.zeros(X.shape[1])
    losses = np.empty(steps)
    for t in range(steps):
        idx = rng.choice(len(y), batch, replace=False)
        w = w - lr_fn(t) * minibatch_grad(X, y, w, idx)
        losses[t] = 0.5 * np.mean((X @ w - y) ** 2)
    return w, losses


def lr_schedule(step: int, total: int, peak: float, warmup: int, kind: str = "cosine", decay_frac: float = 0.2) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    if kind == "constant":
        return peak
    progress = (step - warmup) / max(1, total - warmup)
    if kind == "cosine":
        return peak * 0.5 * (1 + math.cos(math.pi * progress))
    if kind == "linear":
        return peak * (1 - progress)
    if kind == "wsd":
        decay_start = total - int(decay_frac * total)
        if step < decay_start:
            return peak
        return peak * (total - step) / (total - decay_start)
    raise ValueError(kind)


# ---------------------------------------------------------------------------
# Part 3: constraints
# ---------------------------------------------------------------------------


def project_simplex(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    css = np.cumsum(u) - 1
    k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u - css / k > 0)[0][-1]
    theta = css[rho] / (rho + 1)
    return np.maximum(v - theta, 0)


def project_l2_ball(v: np.ndarray, radius: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n <= radius else v * (radius / n)


def projected_gradient_descent(grad, project, x0: np.ndarray, lr: float, steps: int) -> np.ndarray:
    x = project(np.array(x0, dtype=float))
    for _ in range(steps):
        x = project(x - lr * grad(x))
    return x


def simplex_kkt_residual(Q: np.ndarray, c: np.ndarray, x: np.ndarray, tol: float = 1e-8) -> float:
    g = Q @ x + c
    support = x > tol
    lam = -np.mean(g[support])
    stationarity = np.max(np.abs(g[support] + lam))
    dual_feas = np.max(np.maximum(-(g[~support] + lam), 0), initial=0.0)
    primal = abs(x.sum() - 1) + np.max(np.maximum(-x, 0))
    return float(max(stationarity, dual_feas, primal))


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
    params = [p.detach().requires_grad_() for p in params]
    grads = torch.autograd.grad(loss_fn(params), params, create_graph=True)
    g = torch.Generator().manual_seed(seed)
    v = [torch.randn(p.shape, generator=g, dtype=p.dtype) for p in params]
    lam = 0.0
    for _ in range(iters):
        norm = math.sqrt(sum(float((u * u).sum()) for u in v))
        v = [u / norm for u in v]
        Hv = torch.autograd.grad(grads, params, grad_outputs=v, retain_graph=True)
        lam = sum(float((a * b).sum()) for a, b in zip(v, Hv))
        v = [h.detach() for h in Hv]
    return lam


def train_and_track(lr: float, steps: int, every: int) -> list[tuple[int, float, float]]:
    X, y = make_regression()
    params = init_mlp()
    loss_fn = lambda ps: mlp_loss(ps, X, y)  # noqa: E731
    log = []
    for step in range(steps + 1):
        params = [p.detach().requires_grad_() for p in params]
        loss = loss_fn(params)
        grads = torch.autograd.grad(loss, params)
        if step % every == 0:
            log.append((step, float(loss.detach()), sharpness(loss_fn, params)))
        params = [p - lr * g for p, g in zip(params, grads)]
    return log
