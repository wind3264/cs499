"""Reference solution for lab 04.04."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# Data and model (given)
# ---------------------------------------------------------------------------

LENGTH, N_CLASSES = 64, 8


def _templates(gen: torch.Generator) -> torch.Tensor:
    """N_CLASSES random smooth bumps of width 9, one per class."""
    t = torch.linspace(-1, 1, 9)
    shapes = []
    for _ in range(N_CLASSES):
        c = torch.randn(4, generator=gen)
        shapes.append(c[0] * torch.cos(math.pi * t) + c[1] * torch.sin(math.pi * t) + c[2] * t + c[3] * (t**2 - 0.5))
    return torch.stack(shapes)


def make_signals(n: int, gen: torch.Generator, noise: float = 0.2, template_seed: int = 123):
    """1-D signals of length 64: a class template placed at a random position (wrapping around) plus Gaussian
    noise. The class does not depend on the position. Returns (X of shape (n, 64), labels). (Given.)"""
    T = _templates(torch.Generator().manual_seed(template_seed))
    y = torch.randint(0, N_CLASSES, (n,), generator=gen)
    X = noise * torch.randn(n, LENGTH, generator=gen)
    pos = torch.randint(0, LENGTH, (n,), generator=gen)
    idx = (pos[:, None] + torch.arange(9)) % LENGTH
    X.scatter_add_(1, idx, T[y])
    return X, y


def make_mlp(p_drop: float = 0.0, width: int = 256, seed: int = 0) -> nn.Sequential:
    """A two-hidden-layer MLP for the signals, with this lab's Dropout after each hidden layer. (Given.)"""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(LENGTH, width), nn.ReLU(), Dropout(p_drop),
                         nn.Linear(width, width), nn.ReLU(), Dropout(p_drop), nn.Linear(width, N_CLASSES))


# ---------------------------------------------------------------------------
# Part 1: regularizers as functions and modules
# ---------------------------------------------------------------------------


def dropout(x: torch.Tensor, p: float, training: bool, gen: torch.Generator | None = None) -> torch.Tensor:
    """Inverted dropout: in training, zero each entry independently with probability p and divide the
    survivors by 1 - p, so the expectation is unchanged; at evaluation (or p == 0) return x unchanged."""
    if not training or p == 0:
        return x
    keep = torch.rand(x.shape, generator=gen) >= p
    return x * keep / (1 - p)


class Dropout(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        return dropout(x, self.p, self.training)


def drop_path(x: torch.Tensor, p: float, training: bool, gen: torch.Generator | None = None) -> torch.Tensor:
    """Stochastic depth for a residual branch output x of shape (batch, ...): in training, zero the whole
    branch for each example independently with probability p and scale the kept ones by 1 / (1 - p)."""
    if not training or p == 0:
        return x
    keep = (torch.rand((x.shape[0],) + (1,) * (x.dim() - 1), generator=gen) >= p).to(x.dtype)
    return x * keep / (1 - p)


def smoothed_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, eps: float) -> torch.Tensor:
    """Mean cross-entropy against the smoothed target (1 - eps) one_hot + eps / K."""
    logp = F.log_softmax(logits, dim=-1)
    K = logits.shape[-1]
    target = torch.full_like(logp, eps / K)
    target.scatter_(1, labels[:, None], 1 - eps + eps / K)
    return -(target * logp).sum(-1).mean()


def random_shift(X: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Circularly shift each row of X by its own random amount in [0, length), drawn with torch.randint."""
    n, L = X.shape
    s = torch.randint(0, L, (n,), generator=gen)
    idx = (torch.arange(L)[None, :] - s[:, None]) % L
    return X.gather(1, idx)


def mixup(X: torch.Tensor, Y: torch.Tensor, alpha: float, gen: torch.Generator):
    """Mixup with one lambda ~ Beta(alpha, alpha) per batch: mix every example (and its one-hot or soft
    target Y) with a randomly permuted partner. Draw lambda with torch.distributions.Beta(alpha, alpha).sample()
    (which uses PyTorch's global generator) and the partner order with torch.randperm(n, generator=gen).
    Returns (X_mixed, Y_mixed, lam) with lam a float."""
    lam = float(torch.distributions.Beta(alpha, alpha).sample())
    perm = torch.randperm(len(X), generator=gen)
    return lam * X + (1 - lam) * X[perm], lam * Y + (1 - lam) * Y[perm], lam


# ---------------------------------------------------------------------------
# Part 2: training with regularization
# ---------------------------------------------------------------------------


def soft_cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def train(model: nn.Module, X, y, Xval, yval, epochs: int, lr: float = 1e-3, weight_decay: float = 0.0,
          label_smoothing: float = 0.0, shift_aug: bool = False, mixup_alpha: float = 0.0, batch: int = 64,
          seed: int = 0):
    """AdamW (with the given decoupled weight decay) on minibatches of a fresh permutation each epoch.
    Per batch, optionally apply random_shift, then build soft targets (one-hot smoothed by label_smoothing),
    optionally apply mixup to inputs and targets, and minimize soft_cross_entropy. After each epoch record, in
    eval mode, (training accuracy, validation accuracy, validation loss). Returns the list of records."""
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history = []
    for _ in range(epochs):
        model.train()
        order = torch.randperm(len(X), generator=gen)
        for start in range(0, len(X), batch):
            idx = order[start:start + batch]
            xb, yb = X[idx], y[idx]
            if shift_aug:
                xb = random_shift(xb, gen)
            target = F.one_hot(yb, N_CLASSES).float() * (1 - label_smoothing) + label_smoothing / N_CLASSES
            if mixup_alpha > 0:
                xb, target, _ = mixup(xb, target, mixup_alpha, gen)
            loss = soft_cross_entropy(model(xb), target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            train_acc = (model(X).argmax(1) == y).float().mean().item()
            val_logits = model(Xval)
            history.append((train_acc, (val_logits.argmax(1) == yval).float().mean().item(),
                            F.cross_entropy(val_logits, yval).item()))
    return history


def confidence_and_accuracy(model: nn.Module, X, y):
    """In eval mode: (mean of the largest softmax probability, accuracy)."""
    model.eval()
    with torch.no_grad():
        p = F.softmax(model(X), dim=-1)
    return p.max(1).values.mean().item(), (p.argmax(1) == y).float().mean().item()
