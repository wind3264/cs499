"""Reference solution for lab 04.03."""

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
    """Training-mode batch normalization of x (n, d) over the batch dimension, with the biased variance.
    Returns (out, cache) where cache holds what batchnorm_backward needs."""
    mu = x.mean(0)
    var = x.var(0, unbiased=False)
    inv = 1 / torch.sqrt(var + eps)
    xhat = (x - mu) * inv
    return gamma * xhat + beta, (xhat, inv, gamma)


def batchnorm_backward(dout: torch.Tensor, cache):
    """Gradients (dx, dgamma, dbeta) of batch normalization, in closed form (no autograd):
    dx = inv / n * (n dxhat - sum(dxhat) - xhat * sum(dxhat * xhat)), with dxhat = dout * gamma."""
    xhat, inv, gamma = cache
    n = dout.shape[0]
    dgamma = (dout * xhat).sum(0)
    dbeta = dout.sum(0)
    dxhat = dout * gamma
    dx = inv / n * (n * dxhat - dxhat.sum(0) - xhat * (dxhat * xhat).sum(0))
    return dx, dgamma, dbeta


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
        if self.training:
            mu, var = x.mean(0), x.var(0, unbiased=False)
            with torch.no_grad():
                self.running_mean.lerp_(mu, self.momentum)
                self.running_var.lerp_(x.var(0, unbiased=True), self.momentum)
        else:
            mu, var = self.running_mean, self.running_var
        return self.gamma * (x - mu) / torch.sqrt(var + self.eps) + self.beta


class LayerNorm(nn.Module):
    """Normalize each row over its last dimension (biased variance), then scale by gamma and shift by beta."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.beta = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        return self.gamma * (x - mu) / torch.sqrt(var + self.eps) + self.beta


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2 over the last dimension) + eps), scaled by gamma; no centering and no shift."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.gamma * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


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
        if not self.residual:
            return self.norm(self.branch(x))
        if self.prenorm:
            return x + self.branch(self.norm(x))
        return self.norm(x + self.branch(x))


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
    """Norm of the gradient of the mean squared error with respect to each Block's fc1.weight, in order."""
    net.zero_grad()
    ((net(x) - y) ** 2).mean().backward()
    return [m.fc1.weight.grad.norm().item() for m in net if isinstance(m, Block)]


def stream_stds(net: nn.Sequential, x: torch.Tensor) -> list[float]:
    """Standard deviation of the output of every Block, in order (no gradients)."""
    out = []
    h = x
    with torch.no_grad():
        for m in net:
            h = m(h)
            if isinstance(m, Block):
                out.append(h.std().item())
    return out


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
