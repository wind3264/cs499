"""Lab 04.04: regularization.

Part 1: regularizers as code - inverted dropout, stochastic depth (drop path), label smoothing, random
        circular shifts as data augmentation, and mixup.
Part 2: a training loop that combines them, used to compare regularizers on a small dataset, to watch a
        network memorize random labels, and to see what label smoothing does to confidence.

The data are 1-D signals of length 64: a class-specific bump at a random position, plus noise.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/04.04-regularization
"""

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
    """Inverted dropout. In training (and p > 0): keep each entry independently when
    torch.rand(x.shape, generator=gen) >= p, zero the rest, and divide the kept entries by 1 - p, so the
    expectation is unchanged. Otherwise return x unchanged.
    """
    raise NotImplementedError  # TODO


class Dropout(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        return dropout(x, self.p, self.training)


def drop_path(x: torch.Tensor, p: float, training: bool, gen: torch.Generator | None = None) -> torch.Tensor:
    """Stochastic depth for a residual branch's output x of shape (batch, ...). In training (and p > 0): for each
    example, keep the whole branch when torch.rand(batch, generator=gen) >= p (reshape to broadcast), zero it
    otherwise, and scale kept examples by 1 / (1 - p). Otherwise return x unchanged.
    """
    raise NotImplementedError  # TODO


def smoothed_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, eps: float) -> torch.Tensor:
    """Mean cross-entropy of log_softmax(logits) against the smoothed target: probability 1 - eps + eps / K on
    the true class and eps / K on every other class.
    """
    raise NotImplementedError  # TODO


def random_shift(X: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Circularly shift each row of X (n, L) by its own amount s in [0, L), with
    s = torch.randint(0, L, (n,), generator=gen), so that out[i, j] = X[i, (j - s_i) mod L].
    """
    raise NotImplementedError  # TODO


def mixup(X: torch.Tensor, Y: torch.Tensor, alpha: float, gen: torch.Generator):
    """Mixup with one lambda ~ Beta(alpha, alpha) per batch. Draw lam with
    float(torch.distributions.Beta(alpha, alpha).sample()) (it uses PyTorch's global generator) and a partner
    order perm = torch.randperm(n, generator=gen). Return (lam X + (1 - lam) X[perm], the same mix of Y, lam).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: training with regularization
# ---------------------------------------------------------------------------


def soft_cross_entropy(logits, target):
    return -(target * F.log_softmax(logits, dim=-1)).sum(-1).mean()


def train(model: nn.Module, X, y, Xval, yval, epochs: int, lr: float = 1e-3, weight_decay: float = 0.0,
          label_smoothing: float = 0.0, shift_aug: bool = False, mixup_alpha: float = 0.0, batch: int = 64,
          seed: int = 0):
    """Train with AdamW(lr, weight_decay). Seed: gen = torch.Generator().manual_seed(seed) and
    torch.manual_seed(seed). Each epoch: model.train(); for each batch of order = torch.randperm(n, generator=gen):
    if shift_aug, xb = random_shift(xb, gen); target = one_hot * (1 - label_smoothing) + label_smoothing / K;
    if mixup_alpha > 0, mix inputs and targets; minimize soft_cross_entropy. After each epoch, in eval mode and
    without gradients, append (training accuracy, validation accuracy, validation cross-entropy).
    Return the list.
    """
    raise NotImplementedError  # TODO


def confidence_and_accuracy(model: nn.Module, X, y):
    """In eval mode without gradients: (mean over rows of the largest softmax probability, accuracy)."""
    raise NotImplementedError  # TODO

