"""Lab 04.02: activations and initialization.

Part 1: GELU (exact and tanh-approximated), SiLU, and the SwiGLU block of Llama-style transformers.
Part 2: the standard initializers - LeCun, He, Xavier/Glorot, and orthogonal - written from scratch.
Part 3: measuring signal propagation in deep networks with forward hooks: activation scales, gradient
        norms, and dead ReLU units.
Part 4: the infinite-width (mean-field) theory of signal propagation: the variance map, its fixed point,
        and the gradient growth factor chi, checked against real networks.

nn.Linear stores its weight with shape (fan_out, fan_in). Every random draw uses the torch.Generator passed in.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/04.02-init
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

# ---------------------------------------------------------------------------
# Part 1: activation functions
# ---------------------------------------------------------------------------


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU: x * Phi(x), where Phi(x) = (1 + erf(x / sqrt(2))) / 2."""
    raise NotImplementedError  # TODO


def gelu_tanh(x: torch.Tensor) -> torch.Tensor:
    """The tanh approximation 0.5 x (1 + tanh(sqrt(2 / pi) (x + 0.044715 x^3)))."""
    raise NotImplementedError  # TODO


def silu(x: torch.Tensor) -> torch.Tensor:
    """SiLU, also called Swish: x * sigmoid(x)."""
    raise NotImplementedError  # TODO


class SwiGLU(nn.Module):
    """The gated feed-forward block of Llama-style transformers: W2 (silu(x W1) * (x W3)), no biases."""

    def __init__(self, d_model: int, d_hidden: int):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_hidden, bias=False)
        self.w3 = nn.Linear(d_model, d_hidden, bias=False)
        self.w2 = nn.Linear(d_hidden, d_model, bias=False)

    def forward(self, x):
        """w2(silu(w1(x)) * w3(x))."""
        raise NotImplementedError  # TODO

# ---------------------------------------------------------------------------
# Part 2: initializers
# ---------------------------------------------------------------------------


def lecun_normal_(w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """In place, under torch.no_grad(): fill w with torch.randn(w.shape, generator=gen) / sqrt(fan_in).
    Return w.
    """
    raise NotImplementedError  # TODO


def he_normal_(w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """In place: torch.randn(w.shape, generator=gen) * sqrt(2 / fan_in). Return w."""
    raise NotImplementedError  # TODO


def xavier_uniform_(w: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """In place: uniform on [-a, a] with a = sqrt(6 / (fan_in + fan_out)), drawn as
    (torch.rand(w.shape, generator=gen) * 2 - 1) * a. Return w.
    """
    raise NotImplementedError  # TODO


def orthogonal_(w: torch.Tensor, gen: torch.Generator, gain: float = 1.0) -> torch.Tensor:
    """In place: gain times a Haar-random matrix with orthonormal rows (if w is wide) or columns (if tall).
    Draw A = torch.randn(max(rows, cols), min(rows, cols), generator=gen, dtype=torch.float64), take
    Q, R = torch.linalg.qr(A), multiply Q's columns by the signs of R's diagonal (this makes Q uniformly
    distributed), transpose if w is wide, and copy gain * Q into w. Return w.
    """
    raise NotImplementedError  # TODO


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
    """Register a forward hook on every nn.Linear in model that records out.std().item(); run model(x) under
    torch.no_grad(); remove the hooks; return the recorded values in layer order.
    """
    raise NotImplementedError  # TODO


def weight_grad_norms(model: nn.Sequential, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """Zero the gradients, backpropagate the mean squared error between model(x) and y, and return the
    Frobenius norm of each nn.Linear weight's gradient, in layer order.
    """
    raise NotImplementedError  # TODO


def dead_fraction(model: nn.Sequential, x: torch.Tensor) -> float:
    """Run x through the layers one at a time without gradients. For every nn.ReLU layer, count the units
    (columns) whose output is zero for every row. Return dead units / total ReLU units.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: mean-field theory of signal propagation
# ---------------------------------------------------------------------------


def gauss_expect(f, var: float, n: int = 101) -> float:
    """E[f(z)] for z ~ N(0, var) by Gauss-Hermite quadrature: with x, w = hermegauss(n), the answer is
    sum(w * f(sqrt(var) * x)) / sqrt(2 pi).
    """
    raise NotImplementedError  # TODO


def variance_map(phi, sigma_w2: float, sigma_b2: float, q: float) -> float:
    """q' = sigma_w2 * E[phi(z)^2] + sigma_b2 with z ~ N(0, q)."""
    raise NotImplementedError  # TODO


def fixed_point(phi, sigma_w2: float, sigma_b2: float, q0: float = 1.0, iters: int = 1000) -> float:
    """Iterate q = variance_map(phi, sigma_w2, sigma_b2, q) from q0 until |q_new - q| < 1e-12 * max(1, q),
    or iters times. Return the last value.
    """
    raise NotImplementedError  # TODO


def chi(dphi, sigma_w2: float, q: float) -> float:
    """sigma_w2 * E[dphi(z)^2] with z ~ N(0, q)."""
    raise NotImplementedError  # TODO

