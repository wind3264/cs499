"""Lab 01.02: automatic differentiation from scratch.

Part 1: forward mode with dual numbers (JVPs).
Part 2: reverse mode on NumPy arrays - a small autograd engine with broadcasting.
Part 3: hand-derived backward passes for softmax cross-entropy and layer norm, then
        training a real network on the spirals with nothing but your engine.
Part 4: Hessian-vector products and Hutchinson's trace estimator, using PyTorch.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.02-autodiff
"""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: forward mode with dual numbers
# ---------------------------------------------------------------------------


class Dual:
    """A number val + dot * eps with eps^2 = 0. `dot` carries the directional derivative."""

    def __init__(self, val: float, dot: float = 0.0):
        self.val = float(val)
        self.dot = float(dot)

    @staticmethod
    def lift(x) -> Dual:
        return x if isinstance(x, Dual) else Dual(x, 0.0)

    def __add__(self, other):
        """self + other. The tangent of a sum is the sum of the tangents."""
        raise NotImplementedError  # TODO

    def __mul__(self, other):
        """self * other, by the product rule."""
        raise NotImplementedError  # TODO

    def __truediv__(self, other):
        """self / other, by the quotient rule."""
        raise NotImplementedError  # TODO

    def __rtruediv__(self, other):
        return Dual.lift(other) / self

    def __neg__(self):
        return Dual(-self.val, -self.dot)

    def __sub__(self, other):
        return self + (-Dual.lift(other))

    def __rsub__(self, other):
        return Dual.lift(other) - self

    __radd__ = __add__
    __rmul__ = __mul__


def d_sin(x: Dual) -> Dual:
    """sin of a dual number."""
    raise NotImplementedError  # TODO


def d_exp(x: Dual) -> Dual:
    """exp of a dual number."""
    raise NotImplementedError  # TODO


def d_log(x: Dual) -> Dual:
    """Natural log of a dual number."""
    raise NotImplementedError  # TODO


def jvp(f, xs: list[float], vs: list[float]) -> tuple[float, float]:
    """(f(xs), directional derivative of f at xs along vs), from one forward pass with dual numbers.

    f takes a list of Duals and returns a Dual (or a plain number if it ignores its inputs).
    """
    raise NotImplementedError  # TODO


def forward_gradient(f, xs: list[float]) -> list[float]:
    """The gradient of a scalar f: R^n -> R by forward mode: one jvp per input coordinate."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: reverse mode on arrays
# ---------------------------------------------------------------------------


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """Sum `grad` down to `shape`, undoing NumPy broadcasting.

    If x of shape (3,) was broadcast against shape (4, 3), the gradient arriving for the result has
    shape (4, 3), and x's gradient is its sum over axis 0. Handle both added leading axes and axes
    of size 1 that were stretched.
    """
    raise NotImplementedError  # TODO


class Tensor:
    """A node in the computation graph: a float64 array, plus how to send gradients to its parents.

    Every operation returns a new Tensor whose `parents` are its inputs and whose `backward_fn`
    takes the gradient of the final scalar with respect to this output (same shape as `data`) and
    returns a tuple with one gradient per parent (each with that parent's shape).
    After `loss.backward()`, every tensor in the graph has its `.grad` set.
    """

    def __init__(self, data, parents: tuple[Tensor, ...] = (), backward=None):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = None
        self.parents = parents
        self.backward_fn = backward  # maps the output gradient to one gradient per parent

    @staticmethod
    def lift(x) -> Tensor:
        return x if isinstance(x, Tensor) else Tensor(x)

    @property
    def shape(self):
        return self.data.shape

    def __add__(self, other):
        """self + other, with broadcasting. Backward: pass g through, unbroadcast to each input's shape."""
        raise NotImplementedError  # TODO

    def __mul__(self, other):
        """Elementwise self * other, with broadcasting."""
        raise NotImplementedError  # TODO

    def __matmul__(self, other):
        """self @ other for 2-D arrays. Backward: dL/dA = G B^T, dL/dB = A^T G."""
        raise NotImplementedError  # TODO

    def sum(self):
        """Sum of all entries, as a 0-d Tensor."""
        raise NotImplementedError  # TODO

    def relu(self):
        """Elementwise max(x, 0). Use derivative 0 at x = 0."""
        raise NotImplementedError  # TODO

    def exp(self):
        """Elementwise exp."""
        raise NotImplementedError  # TODO

    def log(self):
        """Elementwise natural log."""
        raise NotImplementedError  # TODO

    def backward(self):
        """Reverse-mode sweep from this (scalar) tensor.

        Order the graph topologically (every tensor after its parents), reset every .grad in the graph
        to None, seed this tensor's grad with ones, then walk the order in reverse, calling each
        backward_fn and ADDING the results into the parents' .grad (a tensor used twice must get the
        sum of both contributions).
        """
        raise NotImplementedError  # TODO

    # Given conveniences built from the operations above.
    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-Tensor.lift(other))

    def __rsub__(self, other):
        return Tensor.lift(other) - self

    __radd__ = __add__
    __rmul__ = __mul__


# ---------------------------------------------------------------------------
# Part 3: hand-derived backward passes for fused operations
# ---------------------------------------------------------------------------


def softmax_cross_entropy(logits: Tensor, labels: np.ndarray) -> Tensor:
    """Mean cross-entropy of softmax(logits) against integer labels, as ONE graph node.

    logits: (N, C) Tensor. labels: (N,) int array. Compute the forward pass stably (subtract each
    row's max). The backward pass is (softmax(logits) - onehot(labels)) / N, times the incoming g.
    """
    raise NotImplementedError  # TODO


def layer_norm(x: Tensor, eps: float = 1e-5) -> Tensor:
    """Normalize each row of x to mean 0, variance 1: (x - mean) / sqrt(var + eps), as ONE node.

    No learnable scale or shift (compose those with * and + if you want them). Derive the backward
    pass yourself (section 4 of the lesson); do not build it from smaller Tensor operations.
    """
    raise NotImplementedError  # TODO


def make_spirals(n_per_class: int, n_classes: int = 3, noise: float = 0.2, seed: int = 0):
    """The spirals from lab 00.04, in NumPy: X of shape (N, 2) and integer labels. (Given.)"""
    rng = np.random.default_rng(seed)
    r = np.tile(np.linspace(0.0, 1.0, n_per_class), n_classes)
    labels = np.repeat(np.arange(n_classes), n_per_class)
    theta = labels * (2 * np.pi / n_classes) + r * 4 * np.pi + noise * rng.normal(size=r.shape)
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    return X, labels


def train_spirals(steps: int = 2000, hidden: int = 64, lr: float = 0.5, seed: int = 0):
    """Train a 2 -> hidden -> hidden -> 3 ReLU MLP on make_spirals(200, seed=seed) with only your
    Tensor engine and full-batch gradient descent (p.data -= lr * p.grad).

    Return (list of parameter Tensors, final training accuracy); it must reach at least 95%.
    Use He initialization (standard deviation sqrt(2 / fan_in)) for the hidden layers, and seed
    your initialization with np.random.default_rng(seed).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: second derivatives with PyTorch
# ---------------------------------------------------------------------------


def hvp(f, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Hessian-vector product H(x) v for a scalar function f of a 1-D tensor x, without forming H.

    Compute g = grad f(x) with create_graph=True, then differentiate g . v once more.
    Use torch.autograd.grad, not torch.autograd.functional.hessian.
    """
    raise NotImplementedError  # TODO


def hutchinson_trace(f, x: torch.Tensor, n_samples: int, seed: int = 0) -> float:
    """Estimate trace(H(x)) as the average of z^T H(x) z over n_samples random vectors z whose
    entries are independently +1 or -1 (draw them with torch.Generator().manual_seed(seed)).
    """
    raise NotImplementedError  # TODO

