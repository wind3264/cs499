"""Reference solution for lab 04.02."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Part 1: activation functions
# ---------------------------------------------------------------------------


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU: x * Phi(x), with Phi the standard normal CDF (use torch.erf)."""
    return x * 0.5 * (1 + torch.erf(x / math.sqrt(2)))


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """The tanh approximation 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))."""
    return 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU (Swish with beta = 1): x * sigmoid(x)."""
    return x * torch.sigmoid(x)


class SwiGLU(nn.Module):
    """The gated feed-forward block of Llama-style transformers: W2 (silu(x W1) * (x W3)), no biases."""

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_hidden, bias=False)
        self.w3 = nn.Linear(d_model, d_hidden, bias=False)
        self.w2 = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x):
        return self.w2(silu(self.w1(x)) * self.w3(x))


# ---------------------------------------------------------------------------
# Part 2: initializers
# ---------------------------------------------------------------------------


def lecun_normal_(w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """In place: N(0, 1 / fan_in) for a weight of shape (fan_out, fan_in), as nn.Linear stores it."""
    with torch.no_grad():
        return w.copy_(torch.randn(w.shape, generator=gen) / math.sqrt(w.shape[1]))


def he_normal_(w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """In place: N(0, 2 / fan_in)."""
    with torch.no_grad():
        return w.copy_(torch.randn(w.shape, generator=gen) * math.sqrt(2 / w.shape[1]))


def xavier_uniform_(w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """In place: U(-a, a) with a = sqrt(6 / (fan_in + fan_out)), so the variance is 2 / (fan_in + fan_out)."""
    a = math.sqrt(6 / (w.shape[0] + w.shape[1]))
    with torch.no_grad():
        return w.copy_((torch.rand(w.shape, generator=gen) * 2 - 1) * a)


def orthogonal_(w: torch.Tensor, gen: torch.Generator, gain: float = 1.0) -> torch.Tensor:
    """In place: gain times a random matrix with orthonormal rows or columns (whichever are fewer),
    uniformly distributed (Haar): QR of a Gaussian matrix, with the signs of R's diagonal folded into Q."""
    rows, cols = w.shape
    A = torch.randn(max(rows, cols), min(rows, cols), generator=gen, dtype=torch.float64)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diagonal(R))
    if rows < cols:
        Q = Q.T
    with torch.no_grad():
        return w.copy_(gain * Q.to(w.dtype))


# ---------------------------------------------------------------------------
# Part 3: measuring signal propagation
# ---------------------------------------------------------------------------


def make_mlp(depth: int, width: int, act: nn.Module, init, gen: torch.Generator, d_in: int = None,
             d_out: int = 1, scale: float = 1.0) -> nn.Sequential:
    """depth hidden layers of the given width (Linear, act), then a Linear output layer. Every Linear weight
    is initialized with init(w, gen) and then multiplied by scale; every bias is zero."""
    d_in = d_in or width
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), act]
        d = width
    layers.append(nn.Linear(d, d_out))
    with torch.no_grad():
        for m in layers:
            if isinstance(m, nn.Linear):
                init(m.weight, gen)
                m.weight.mul_(scale)
                m.bias.zero_()
    return nn.Sequential(*layers)


def activation_stds(model: nn.Sequential, x: torch.Tensor) -> list[float]:
    """Run model(x) and return the standard deviation of the output of every Linear layer, in order,
    recorded with forward hooks (removed afterwards)."""
    stds = []
    hooks = [m.register_forward_hook(lambda mod, inp, out: stds.append(out.std().item()))
             for m in model if isinstance(m, nn.Linear)]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return stds


def weight_grad_norms(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """Frobenius norm of the gradient of the mean squared error with respect to each Linear weight, in order."""
    model.zero_grad()
    ((model(x) - y) ** 2).mean().backward()
    return [m.weight.grad.norm().item() for m in model if isinstance(m, nn.Linear)]


def dead_fraction(model: nn.Sequential, x: torch.Tensor) -> float:
    """Fraction of ReLU units (over all ReLU layers) whose output is zero for every row of x."""
    dead, total = 0, 0
    h = x
    with torch.no_grad():
        for m in model:
            h = m(h)
            if isinstance(m, nn.ReLU):
                dead += (h.amax(0) <= 0).sum().item()
                total += h.shape[1]
    return dead / total


# ---------------------------------------------------------------------------
# Part 4: mean-field theory of signal propagation
# ---------------------------------------------------------------------------


def gauss_expect(f, var: float, n: int = 101) -> float:
    """E[f(z)] for z ~ N(0, var), by Gauss-Hermite quadrature (numpy.polynomial.hermite_e.hermegauss)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return float(np.sum(w * f(np.sqrt(var) * x)) / np.sqrt(2 * np.pi))


def variance_map(phi, sigma_w2: float, sigma_b2: float, q: float) -> float:
    """One layer of the infinite-width variance recursion q' = sigma_w2 E[phi(z)^2] + sigma_b2, z ~ N(0, q)."""
    return sigma_w2 * gauss_expect(lambda z: phi(z) ** 2, q) + sigma_b2


def fixed_point(phi, sigma_w2: float, sigma_b2: float, q0: float = 1.0, iters: int = 1000) -> float:
    """Iterate variance_map from q0 until it settles (or iters times); return the result."""
    q = q0
    for _ in range(iters):
        q_new = variance_map(phi, sigma_w2, sigma_b2, q)
        if abs(q_new - q) < 1e-12 * max(1.0, q):
            return q_new
        q = q_new
    return q


def chi(dphi, sigma_w2: float, q: float) -> float:
    """sigma_w2 E[phi'(z)^2], z ~ N(0, q): the factor by which a layer multiplies squared gradient norms
    (and small input perturbations) at the variance q."""
    return sigma_w2 * gauss_expect(lambda z: dphi(z) ** 2, q)
