"""Reference solution for lab 01.08."""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: momentum
# ---------------------------------------------------------------------------


def heavy_ball(grad, x0: np.ndarray, lr: float, beta: float, steps: int) -> np.ndarray:
    xs = [np.array(x0, dtype=float)]
    prev = xs[0]
    for _ in range(steps):
        x = xs[-1]
        xs.append(x - lr * grad(x) + beta * (x - prev))
        prev = x
    return np.array(xs)


def nesterov(grad, x0: np.ndarray, lr: float, beta: float, steps: int) -> np.ndarray:
    xs = [np.array(x0, dtype=float)]
    prev = xs[0]
    for _ in range(steps):
        x = xs[-1]
        y = x + beta * (x - prev)
        xs.append(y - lr * grad(y))
        prev = x
    return np.array(xs)


def optimal_heavy_ball_params(L: float, mu: float) -> tuple[float, float]:
    lr = 4 / (math.sqrt(L) + math.sqrt(mu)) ** 2
    beta = ((math.sqrt(L) - math.sqrt(mu)) / (math.sqrt(L) + math.sqrt(mu))) ** 2
    return lr, beta


class SGDMomentum:
    """SGD with heavy-ball momentum, in PyTorch's form: buf <- beta * buf + g; p <- p - lr * buf. (Given.)"""

    def __init__(self, params, lr=0.1, beta=0.9):
        self.params, self.lr, self.beta = list(params), lr, beta
        self.buf = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, grads) -> None:
        for p, g, buf in zip(self.params, grads, self.buf):
            buf.mul_(self.beta).add_(g)
            p.sub_(self.lr * buf)


# ---------------------------------------------------------------------------
# Part 2: Adam and AdamW
# ---------------------------------------------------------------------------


class AdamW:
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, decoupled=True):
        self.params = list(params)
        self.lr, (self.b1, self.b2), self.eps = lr, betas, eps
        self.wd, self.decoupled = weight_decay, decoupled
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.t = 0

    @torch.no_grad()
    def step(self, grads) -> None:
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            if self.decoupled:
                p.mul_(1 - self.lr * self.wd)
            else:
                g = g + self.wd * p
            m.mul_(self.b1).add_(g, alpha=1 - self.b1)
            v.mul_(self.b2).addcmul_(g, g, value=1 - self.b2)
            m_hat = m / (1 - self.b1**self.t)
            v_hat = v / (1 - self.b2**self.t)
            p.sub_(self.lr * m_hat / (v_hat.sqrt() + self.eps))


# ---------------------------------------------------------------------------
# Part 3: orthogonalized updates
# ---------------------------------------------------------------------------

MUON_COEFFS = (3.4445, -4.7750, 2.0315)


def polar_factor(G: torch.Tensor) -> torch.Tensor:
    U, _, Vh = torch.linalg.svd(G, full_matrices=False)
    return U @ Vh


def newton_schulz(G: torch.Tensor, steps: int = 5, coeffs=MUON_COEFFS) -> torch.Tensor:
    a, b, c = coeffs
    X = G.T if G.shape[0] > G.shape[1] else G
    X = X / (X.norm() + 1e-12)
    for _ in range(steps):
        A = X @ X.T
        X = a * X + (b * A + c * A @ A) @ X
    return X.T if G.shape[0] > G.shape[1] else X


def shampoo_direction(G: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    def inv_root(M):
        w, Q = torch.linalg.eigh(M)
        return Q @ torch.diag((w.clamp(min=0) + eps) ** -0.25) @ Q.T

    return inv_root(G @ G.T) @ G @ inv_root(G.T @ G)


class Muon:
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, ns_steps=5):
        self.params = list(params)
        self.lr, self.momentum, self.wd, self.ns_steps = lr, momentum, weight_decay, ns_steps
        self.buf = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, grads) -> None:
        for p, g, buf in zip(self.params, grads, self.buf):
            buf.lerp_(g, 1 - self.momentum)
            update = newton_schulz(g.lerp(buf, self.momentum), self.ns_steps)
            p.mul_(1 - self.lr * self.wd)
            p.sub_(self.lr * math.sqrt(max(1.0, p.shape[0] / p.shape[1])) * update)


def make_teacher_data(n: int = 8192, d: int = 32, seed: int = 0):
    """Train and validation splits of data from a random two-layer tanh 'teacher' network. (Given.)"""
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(n, d, generator=g, dtype=torch.float64)
    W1 = torch.randn(d, 64, generator=g, dtype=torch.float64) / math.sqrt(d)
    W2 = torch.randn(64, 1, generator=g, dtype=torch.float64) / 8
    y = torch.tanh(2 * X @ W1) @ W2
    split = 3 * n // 4
    return (X[:split], y[:split]), (X[split:], y[split:])


def init_student(d: int = 32, width: int = 128, seed: int = 1) -> list[torch.Tensor]:
    """[W1, W2, W3] for x -> tanh(x W1) -> tanh(. W2) -> . W3, without biases. (Given.)"""
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)  # noqa: E731
    return [r(d, width) / math.sqrt(d), r(width, width) / math.sqrt(width), r(width, 1) / math.sqrt(width)]


def student_loss(params, X, y) -> torch.Tensor:
    """Mean squared error of the student network. (Given.)"""
    W1, W2, W3 = params
    return ((torch.tanh(torch.tanh(X @ W1) @ W2) @ W3 - y) ** 2).mean()


def train_student(make_optimizers, steps: int = 1500, batch: int = 64, seed: int = 5) -> list[float]:
    """Minibatch training with a linearly decaying learning rate. (Given.)

    make_optimizers(params) returns a list of optimizers, each owning some of the parameters (its
    .params) and exposing .lr and .step(grads). Returns the validation loss after every 100 steps.
    """
    (X, y), (Xv, yv) = make_teacher_data()
    params = init_student()
    opts = make_optimizers(params)
    base = [opt.lr for opt in opts]
    g = torch.Generator().manual_seed(seed)
    val = []
    for t in range(steps):
        idx = torch.randint(0, len(X), (batch,), generator=g)
        for p in params:
            p.requires_grad_(True)
        loss = student_loss(params, X[idx], y[idx])
        grads = dict(zip(map(id, params), torch.autograd.grad(loss, params)))
        for p in params:
            p.requires_grad_(False)
        for opt, lr in zip(opts, base):
            opt.lr = lr * (1 - t / steps)
            opt.step([grads[id(p)] for p in opt.params])
        if (t + 1) % 100 == 0:
            val.append(float(student_loss(params, Xv, yv)))
    return val


# ---------------------------------------------------------------------------
# Part 4: evolution strategies
# ---------------------------------------------------------------------------


def es_gradient(f, x: np.ndarray, sigma: float, n_pairs: int, rng: np.random.Generator) -> np.ndarray:
    eps = rng.standard_normal((n_pairs, x.size))
    diffs = np.array([f(x + sigma * e) - f(x - sigma * e) for e in eps])
    return (diffs[:, None] * eps).sum(0) / (2 * sigma * n_pairs)


def es_minimize(f, x0: np.ndarray, lr: float, sigma: float, n_pairs: int, steps: int, rng: np.random.Generator):
    x = np.array(x0, dtype=float)
    values = []
    for _ in range(steps):
        x = x - lr * es_gradient(f, x, sigma, n_pairs, rng)
        values.append(f(x))
    return x, np.array(values)
