"""Lab 00.04: PyTorch fundamentals.

Part 1: autograd - a finite-difference gradient checker and two custom autograd Functions.
Part 2: modules - your own Linear layer and an MLP built from it.
Part 3: data and the training loop - loaders, one training epoch, evaluation, and a full fit.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/00.04-pytorch
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---------------------------------------------------------------------------
# Part 1: autograd
# ---------------------------------------------------------------------------


def numerical_grad(f, x: torch.Tensor, h: float = 1e-6) -> torch.Tensor:
    """Estimate the gradient of the scalar function f at x by central differences.

    For each entry x_i: (f(x + h e_i) - f(x - h e_i)) / (2h), where e_i is the i-th
    unit vector. Work in float64 (convert a detached copy of x), do not track
    gradients, and return a float64 tensor with x's shape. Loops are fine here.
    """
    raise NotImplementedError  # TODO


class LogSumExp(torch.autograd.Function):
    """log(sum(exp(x))) over the last axis, with a hand-written backward.

    forward: compute it stably (subtract the max; handle a row that is all -inf,
    whose answer is -inf, as in lab 00.02).
    setup_context: save whatever backward needs with ctx.save_for_backward.
    backward: return the gradient with respect to x. Derive it on paper first:
    what is d/dx_i of log(sum_j exp(x_j))?
    Do not call torch.logsumexp or torch.softmax anywhere in this class.
    """

    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # TODO

    @staticmethod
    def setup_context(ctx, inputs, output):
        raise NotImplementedError  # TODO

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # TODO


def logsumexp(x: torch.Tensor) -> torch.Tensor:
    return LogSumExp.apply(x)


class RoundSTE(torch.autograd.Function):
    """Round to the nearest integer, with a "straight-through" gradient.

    The true derivative of rounding is 0 almost everywhere, which would stop all
    learning. The straight-through estimator pretends the forward pass was the
    identity function during the backward pass. (Quantization-aware training in
    Unit 10 relies on this trick.)
    """

    @staticmethod
    def forward(x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # TODO

    @staticmethod
    def setup_context(ctx, inputs, output):
        raise NotImplementedError  # TODO

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # TODO


def round_ste(x: torch.Tensor) -> torch.Tensor:
    return RoundSTE.apply(x)


# ---------------------------------------------------------------------------
# Part 2: modules
# ---------------------------------------------------------------------------


class Linear(nn.Module):
    """y = x W^T + b, like nn.Linear, but written by you (do not use nn.Linear).

    weight has shape (out_features, in_features) and bias has shape (out_features,).
    Initialize both uniformly in [-1/sqrt(in_features), 1/sqrt(in_features)],
    which is what nn.Linear does by default.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        raise NotImplementedError  # TODO

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # TODO


class MLP(nn.Module):
    """A multilayer perceptron built from your Linear.

    sizes = [d_in, h1, ..., d_out] gives len(sizes) - 1 Linear layers. Apply ReLU and then
    dropout with probability `dropout` after every layer except the last.
    The last layer's output (the logits) is returned as is.
    Every parameter must be registered, so that model.parameters() and state_dict() see it.
    """

    def __init__(self, sizes: list[int], dropout: float = 0.0):
        super().__init__()
        raise NotImplementedError  # TODO

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError  # TODO


def count_parameters(model: nn.Module) -> int:
    """Total number of trainable scalars in the model."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: data and the training loop
# ---------------------------------------------------------------------------


def make_spirals(n_per_class: int, n_classes: int = 3, noise: float = 0.2, seed: int = 0):
    """A toy 2-D classification problem: interleaved spiral arms, one per class. (Given.)"""
    g = torch.Generator().manual_seed(seed)
    r = torch.linspace(0.0, 1.0, n_per_class).repeat(n_classes)
    labels = torch.arange(n_classes).repeat_interleave(n_per_class)
    theta = labels * (2 * math.pi / n_classes) + r * 4 * math.pi + noise * torch.randn(r.shape, generator=g)
    X = torch.stack([r * torch.cos(theta), r * torch.sin(theta)], dim=1)
    return X.float(), labels


def make_loader(X: torch.Tensor, y: torch.Tensor, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    """A DataLoader over the pairs (X[i], y[i]).

    When shuffle is True, the order must be reproducible: two loaders made with the
    same seed produce the same sequence of batches, epoch after epoch, while different
    epochs of one loader use different orders. (Look at DataLoader's `generator` argument.)
    """
    raise NotImplementedError  # TODO


def train_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer) -> float:
    """Run one pass over the loader, taking one optimizer step per batch.

    Use F.cross_entropy on the model's logits. Put the model in training mode first.
    Return the average loss per EXAMPLE over the epoch as a Python float (the last
    batch may be smaller than the others, so weight each batch by its size).
    """
    raise NotImplementedError  # TODO


def evaluate(model: nn.Module, loader: DataLoader) -> tuple[float, float]:
    """Return (average loss per example, accuracy) over the loader, as Python floats.

    Run the model in eval mode and without recording gradients, and afterwards
    put the model back in whatever mode (train or eval) it was in before.
    """
    raise NotImplementedError  # TODO


def fit(seed: int = 0):
    """Train an MLP on spirals and return (model, history).

    Use make_spirals(1000, seed=seed) for training and make_spirals(300, seed=seed + 1)
    for validation. history is a list with one dict per epoch, containing the keys
    "train_loss", "val_loss", and "val_acc". Choose the architecture, optimizer,
    learning rate, batch size, and number of epochs yourself: the tests require at
    least 95% validation accuracy in under 2 minutes on a laptop CPU.
    Seed everything so that two calls with the same seed give identical histories.
    """
    raise NotImplementedError  # TODO
