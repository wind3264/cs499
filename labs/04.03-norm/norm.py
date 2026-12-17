"""Lab 04.03: normalization and residual connections.

Part 1: batch normalization by hand - the forward pass, the closed-form backward pass, and a module with
        running statistics - plus layer normalization and RMSNorm.
Part 2: residual blocks in three arrangements (no residual, pre-norm, post-norm), and tools that measure the
        scale of the residual stream and the gradient reaching each block.
Part 3 (in the tests): which deep networks train at all.

Inputs have shape (batch, features).

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/04.03-norm
"""

from __future__ import annotations

import math

import torch
from torch import nn

# ---------------------------------------------------------------------------
# Data (given)
# ---------------------------------------------------------------------------


def teacher_data(n: int, d: int, gen: torch.Generator):
    """Inputs N(0, I_d) and standardized targets from a fixed random two-layer tanh network. (Given.)"""
    W1 = torch.randn(d, 64, generator=gen) / math.sqrt(d)
    w2 = torch.randn(64, 1, generator=gen) / 8
    X = torch.randn(n, d, generator=gen)
    y = torch.tanh(X @ W1) @ w2
    return X, (y - y.mean()) / y.std()


# ---------------------------------------------------------------------------
# Part 1: normalization layers by hand
# ---------------------------------------------------------------------------


def batchnorm_forward(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-5):
    """Training-mode batch normalization over the batch dimension (dimension 0), using the biased variance:
    xhat = (x - mean) / sqrt(var + eps), out = gamma * xhat + beta. Return (out, cache), where cache holds
    what batchnorm_backward needs (for example xhat, 1 / sqrt(var + eps), and gamma).
    """
    raise NotImplementedError  # TODO


def batchnorm_backward(dout: torch.Tensor, cache):
    """Return (dx, dgamma, dbeta) in closed form, without autograd. With dxhat = dout * gamma and
    inv = 1 / sqrt(var + eps): dx = inv / n * (n * dxhat - dxhat.sum(0) - xhat * (dxhat * xhat).sum(0)).
    """
    raise NotImplementedError  # TODO


class BatchNorm(nn.Module):
    """Batch normalization for (n, d) inputs with running statistics. In training mode it normalizes with the
    batch statistics and updates running_mean and running_var (the unbiased batch variance) as
    running = (1 - momentum) * running + momentum * batch. In eval mode it uses the running statistics."""

    def __init__(self, d: int, momentum: float = 0.1, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_var", torch.ones(d))
        self.momentum, self.eps = momentum, eps

    def forward(self, x):
        """Training mode (self.training): normalize with the batch mean and biased batch variance, and update
        running_mean and running_var in place, without gradients, as running = (1 - momentum) * running
        + momentum * batch statistic, using the unbiased batch variance for running_var. Eval mode: normalize
        with the running statistics. Then scale by gamma and shift by beta.
        """
        raise NotImplementedError  # TODO

class LayerNorm(nn.Module):
    """Normalize each row over its last dimension (biased variance), then scale by gamma and shift by beta."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        """Normalize each row over the last dimension (mean and biased variance), then gamma * xhat + beta."""
        raise NotImplementedError  # TODO

class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2 over the last dimension) + eps), scaled by gamma; no centering and no shift."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        """gamma * x / sqrt(mean of x^2 over the last dimension + eps)."""
        raise NotImplementedError  # TODO

# ---------------------------------------------------------------------------
# Part 2: residual networks
# ---------------------------------------------------------------------------


def make_norm(kind: str | None, d: int) -> nn.Module:
    """The normalization layer named by kind (None, "bn", "ln", or "rms") for width d. (Given.)"""
    return {None: nn.Identity, "bn": BatchNorm, "ln": LayerNorm, "rms": RMSNorm}[kind](d) if kind else nn.Identity()


class Block(nn.Module):
    """A two-layer MLP branch F(x) = fc2(relu(fc1(x))) of width d, arranged as
    out = norm(F(x)) if not residual, out = x + F(norm(x)) if pre-norm, and out = norm(x + F(x)) if post-norm
    (the original transformer's arrangement). If zero_init, fc2's weight and bias start at zero."""

    def __init__(self, d: int, norm: str | None, residual: bool, prenorm: bool, zero_init: bool = False):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, d), nn.Linear(d, d)
        self.norm = make_norm(norm, d)
        self.residual, self.prenorm = residual, prenorm
        if zero_init:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def branch(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

    def forward(self, x):
        """residual False: norm(branch(x)); pre-norm: x + branch(norm(x)); post-norm: norm(x + branch(x))."""
        raise NotImplementedError  # TODO

def make_net(depth: int, d_in: int, width: int, norm: str | None, residual: bool, prenorm: bool = True,
             zero_init: bool = False, final_norm: bool = False, seed: int = 0) -> nn.Sequential:
    """Linear(d_in, width), then depth Blocks, then (optionally) a final norm, then Linear(width, 1).
    Parameters are created after torch.manual_seed(seed), with PyTorch's default initialization. (Given.)"""
    torch.manual_seed(seed)
    layers = [nn.Linear(d_in, width)]
    layers += [Block(width, norm, residual, prenorm, zero_init) for _ in range(depth)]
    if final_norm:
        layers.append(make_norm(norm, width))
    layers.append(nn.Linear(width, 1))
    return nn.Sequential(*layers)


def block_grad_norms(net: nn.Sequential, x: torch.Tensor, y: torch.Tensor) -> list[float]:
    """Zero the gradients, backpropagate the mean squared error between net(x) and y, and return the norm of
    each Block's fc1.weight gradient, in order.
    """
    raise NotImplementedError  # TODO


def stream_stds(net: nn.Sequential, x: torch.Tensor) -> list[float]:
    """Run x through the layers of net one at a time without gradients and return the standard deviation of
    every Block's output, in order.
    """
    raise NotImplementedError  # TODO


def train(net: nn.Module, X, y, steps: int, lr: float, batch: int = 128, seed: int = 0) -> float:
    """Adam on the mean squared error, minibatches drawn with torch.randint from a generator seeded with seed.
    Returns the final full-data training loss in eval mode (NaN if training diverged). (Given.)"""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    net.train()
    for _ in range(steps):
        idx = torch.randint(0, len(X), (batch,), generator=gen)
        loss = ((net(X[idx]) - y[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if not torch.isfinite(loss):
            return float("nan")
    net.eval()
    with torch.no_grad():
        return ((net(X) - y) ** 2).mean().item()
