"""Reference solution for lab 01.02."""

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
        o = Dual.lift(other)
        return Dual(self.val + o.val, self.dot + o.dot)

    def __mul__(self, other):
        o = Dual.lift(other)
        return Dual(self.val * o.val, self.dot * o.val + self.val * o.dot)

    def __truediv__(self, other):
        o = Dual.lift(other)
        return Dual(self.val / o.val, (self.dot * o.val - self.val * o.dot) / o.val**2)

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
    return Dual(math.sin(x.val), math.cos(x.val) * x.dot)


def d_exp(x: Dual) -> Dual:
    e = math.exp(x.val)
    return Dual(e, e * x.dot)


def d_log(x: Dual) -> Dual:
    return Dual(math.log(x.val), x.dot / x.val)


def jvp(f, xs: list[float], vs: list[float]) -> tuple[float, float]:
    out = f([Dual(x, v) for x, v in zip(xs, vs)])
    out = Dual.lift(out)
    return out.val, out.dot


def forward_gradient(f, xs: list[float]) -> list[float]:
    n = len(xs)
    return [jvp(f, xs, [1.0 if j == i else 0.0 for j in range(n)])[1] for i in range(n)]


# ---------------------------------------------------------------------------
# Part 2: reverse mode on arrays
# ---------------------------------------------------------------------------


def unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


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
        o = Tensor.lift(other)
        return Tensor(
            self.data + o.data,
            (self, o),
            lambda g: (unbroadcast(g, self.shape), unbroadcast(g, o.shape)),
        )

    def __mul__(self, other):
        o = Tensor.lift(other)
        return Tensor(
            self.data * o.data,
            (self, o),
            lambda g: (unbroadcast(g * o.data, self.shape), unbroadcast(g * self.data, o.shape)),
        )

    def __matmul__(self, other):
        o = Tensor.lift(other)
        return Tensor(self.data @ o.data, (self, o), lambda g: (g @ o.data.T, self.data.T @ g))

    def sum(self):
        return Tensor(self.data.sum(), (self,), lambda g: (np.broadcast_to(g, self.shape).copy(),))

    def relu(self):
        mask = self.data > 0
        return Tensor(self.data * mask, (self,), lambda g: (g * mask,))

    def exp(self):
        e = np.exp(self.data)
        return Tensor(e, (self,), lambda g: (g * e,))

    def log(self):
        return Tensor(np.log(self.data), (self,), lambda g: (g / self.data,))

    def backward(self):
        order, seen = [], set()

        def visit(t):
            if id(t) in seen:
                return
            seen.add(id(t))
            for p in t.parents:
                visit(p)
            order.append(t)

        visit(self)
        for t in order:
            t.grad = None
        self.grad = np.ones_like(self.data)
        for t in reversed(order):
            if t.backward_fn is None:
                continue
            for p, g in zip(t.parents, t.backward_fn(t.grad)):
                p.grad = g if p.grad is None else p.grad + g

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
    z = logits.data
    z = z - z.max(axis=1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
    n = z.shape[0]
    loss = -logp[np.arange(n), labels].mean()

    def backward(g):
        p = np.exp(logp)
        p[np.arange(n), labels] -= 1
        return (g * p / n,)

    return Tensor(loss, (logits,), backward)


def layer_norm(x: Tensor, eps: float = 1e-5) -> Tensor:
    mu = x.data.mean(axis=-1, keepdims=True)
    var = x.data.var(axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(var + eps)
    xhat = (x.data - mu) * rstd

    def backward(g):
        gm = g.mean(axis=-1, keepdims=True)
        gx = (g * xhat).mean(axis=-1, keepdims=True)
        return (rstd * (g - gm - xhat * gx),)

    return Tensor(xhat, (x,), backward)


def make_spirals(n_per_class: int, n_classes: int = 3, noise: float = 0.2, seed: int = 0):
    """The spirals from lab 00.04, in NumPy: X of shape (N, 2) and integer labels. (Given.)"""
    rng = np.random.default_rng(seed)
    r = np.tile(np.linspace(0.0, 1.0, n_per_class), n_classes)
    labels = np.repeat(np.arange(n_classes), n_per_class)
    theta = labels * (2 * np.pi / n_classes) + r * 4 * np.pi + noise * rng.normal(size=r.shape)
    X = np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1)
    return X, labels


def train_spirals(steps: int = 2000, hidden: int = 64, lr: float = 0.5, seed: int = 0):
    X, y = make_spirals(200, seed=seed)
    rng = np.random.default_rng(seed)
    W1 = Tensor(rng.normal(size=(2, hidden)) * np.sqrt(2 / 2))
    b1 = Tensor(np.zeros(hidden))
    W2 = Tensor(rng.normal(size=(hidden, hidden)) * np.sqrt(2 / hidden))
    b2 = Tensor(np.zeros(hidden))
    W3 = Tensor(rng.normal(size=(hidden, 3)) * np.sqrt(1 / hidden))
    b3 = Tensor(np.zeros(3))
    params = [W1, b1, W2, b2, W3, b3]

    def forward(inp):
        h = (Tensor(inp) @ W1 + b1).relu()
        h = (h @ W2 + b2).relu()
        return h @ W3 + b3

    for _ in range(steps):
        loss = softmax_cross_entropy(forward(X), y)
        loss.backward()
        for p in params:
            p.data -= lr * p.grad
    acc = float((forward(X).data.argmax(axis=1) == y).mean())
    return params, acc


# ---------------------------------------------------------------------------
# Part 4: second derivatives with PyTorch
# ---------------------------------------------------------------------------


def hvp(f, x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    x = x.detach().requires_grad_(True)
    (g,) = torch.autograd.grad(f(x), x, create_graph=True)
    (hv,) = torch.autograd.grad(g, x, grad_outputs=v)
    return hv.detach()


def hutchinson_trace(f, x: torch.Tensor, n_samples: int, seed: int = 0) -> float:
    gen = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(n_samples):
        z = torch.randint(0, 2, x.shape, generator=gen, dtype=x.dtype) * 2 - 1
        total += float(z @ hvp(f, x, z))
    return total / n_samples
