"""Lab 01.08: optimization II.

Part 1: momentum - heavy ball and Nesterov on ill-conditioned quadratics, with the sqrt(kappa) speedup.
Part 2: Adam and AdamW from scratch, checked against PyTorch to machine precision.
Part 3: orthogonalized updates - the polar factor, Newton-Schulz iteration, one-step Shampoo, and Muon,
        then a small training race between SGD with momentum, AdamW, and Muon.
Part 4: evolution strategies - gradient estimates from function values only.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.08-optim2
"""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: momentum
# ---------------------------------------------------------------------------


def heavy_ball(grad, x0: np.ndarray, lr: float, beta: float, steps: int) -> np.ndarray:
    """Polyak's heavy ball: x_{t+1} = x_t - lr * grad(x_t) + beta * (x_t - x_{t-1}), with x_{-1} = x_0.
    Return all iterates, shape (steps + 1, dim).
    """
    raise NotImplementedError  # TODO


def nesterov(grad, x0: np.ndarray, lr: float, beta: float, steps: int) -> np.ndarray:
    """Nesterov's method: y_t = x_t + beta * (x_t - x_{t-1}), x_{t+1} = y_t - lr * grad(y_t), with x_{-1} = x_0.
    Return all iterates, shape (steps + 1, dim).
    """
    raise NotImplementedError  # TODO


def optimal_heavy_ball_params(L: float, mu: float) -> tuple[float, float]:
    """The (lr, beta) that give heavy ball the fastest rate on a quadratic with Hessian eigenvalues in
    [mu, L]: lr = 4 / (sqrt(L) + sqrt(mu))^2, beta = ((sqrt(L) - sqrt(mu)) / (sqrt(L) + sqrt(mu)))^2.
    """
    raise NotImplementedError  # TODO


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
        """One Adam step on self.params (in place), given their gradients.

        If self.decoupled, first shrink each parameter by the factor (1 - lr * wd) (AdamW). Otherwise add
        wd * p to the gradient (Adam with L2 regularization). Then update the moment estimates m and v,
        bias-correct them with the step count t (starting at 1), and step by lr * m_hat / (sqrt(v_hat) + eps).
        The result must match torch.optim.AdamW (or torch.optim.Adam with weight_decay) exactly.
        """
        raise NotImplementedError  # TODO

# ---------------------------------------------------------------------------
# Part 3: orthogonalized updates
# ---------------------------------------------------------------------------

MUON_COEFFS = (3.4445, -4.7750, 2.0315)


def polar_factor(G: torch.Tensor) -> torch.Tensor:
    """The orthogonal polar factor U V^T of G, from its reduced SVD G = U S V^T."""
    raise NotImplementedError  # TODO


def newton_schulz(G: torch.Tensor, steps: int = 5, coeffs=MUON_COEFFS) -> torch.Tensor:
    """Approximate the polar factor of G with `steps` matrix iterations and no SVD.

    Work with the wide orientation (transpose G if it has more rows than columns, and transpose back at the
    end). Divide by the Frobenius norm so that every singular value is at most 1, then repeat
        A = X X^T;  X <- a X + (b A + c A A) X
    with (a, b, c) = coeffs. Each step applies the odd polynomial a s + b s^3 + c s^5 to every singular
    value s and leaves the singular vectors alone.
    """
    raise NotImplementedError  # TODO


def shampoo_direction(G: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """One-step Shampoo: (G G^T)^(-1/4) G (G^T G)^(-1/4), with each inverse fourth root computed from an
    eigendecomposition (torch.linalg.eigh), clamping eigenvalues at 0 and adding eps before the power.
    """
    raise NotImplementedError  # TODO


class Muon:
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0, ns_steps=5):
        self.params = list(params)
        self.lr, self.momentum, self.wd, self.ns_steps = lr, momentum, weight_decay, ns_steps
        self.buf = [torch.zeros_like(p) for p in self.params]

    @torch.no_grad()
    def step(self, grads) -> None:
        """One Muon step on the 2-D tensors self.params (in place).

        For each parameter: update the momentum buffer with buf.lerp_(g, 1 - momentum); form the Nesterov
        direction g.lerp(buf, momentum); orthogonalize it with newton_schulz(..., self.ns_steps); apply decoupled
        weight decay p *= (1 - lr * wd); and subtract lr * sqrt(max(1, rows / cols)) times the orthogonalized
        direction. This matches torch.optim.Muon (which runs Newton-Schulz in bfloat16).
        """
        raise NotImplementedError  # TODO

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
    """Antithetic evolution-strategies estimate of the gradient of the Gaussian-smoothed f at x:
        (1 / (2 sigma n)) * sum_i (f(x + sigma e_i) - f(x - sigma e_i)) e_i,
    with n = n_pairs independent standard normal vectors e_i drawn as one rng.standard_normal((n_pairs, x.size)).
    """
    raise NotImplementedError  # TODO


def es_minimize(f, x0: np.ndarray, lr: float, sigma: float, n_pairs: int, steps: int, rng: np.random.Generator):
    """Gradient descent with es_gradient: x <- x - lr * es_gradient(f, x, ...) for `steps` steps.
    Return (x, values) where values[t] = f(x) after step t.
    """
    raise NotImplementedError  # TODO

