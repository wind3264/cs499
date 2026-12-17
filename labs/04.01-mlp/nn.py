"""Lab 04.01: neural networks from scratch.

Part 1: the perceptron, its mistake bound, and its failure on XOR.
Part 2: a small layer library with hand-written backward passes (Linear, ReLU, Tanh, Sequential), losses,
        SGD with momentum, a gradient checker, and a training loop.
Part 3: universal approximation made concrete - a one-hidden-layer ReLU network that interpolates any
        set of points.
Part 4: what depth buys - a deep, narrow network with exponentially many linear pieces, and a tool that
        counts the pieces of any one-dimensional network.

Everything is NumPy. Arrays of examples have one row per example.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/04.01-mlp
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Data (given)
# ---------------------------------------------------------------------------


def separable_data(n: int, d: int, margin: float, rng: np.random.Generator):
    """Points in the unit ball of R^d labeled +-1 by a random unit vector w_star through the origin, keeping
    only points at distance >= margin from the separating hyperplane. Returns (X, y, w_star). (Given.)"""
    w = rng.standard_normal(d)
    w /= np.linalg.norm(w)
    X = []
    while len(X) < n:
        x = rng.uniform(-1, 1, d)
        if np.linalg.norm(x) <= 1 and abs(x @ w) >= margin:
            X.append(x)
    X = np.array(X)
    return X, np.sign(X @ w).astype(int), w


def make_spirals(n_per_class: int, n_classes: int = 3, noise: float = 0.2, seed: int = 0):
    """The spirals from labs 00.04 and 01.02: X of shape (N, 2) and integer labels. (Given.)"""
    rng = np.random.default_rng(seed)
    r = np.tile(np.linspace(0.0, 1.0, n_per_class), n_classes)
    labels = np.repeat(np.arange(n_classes), n_per_class)
    theta = labels * (2 * np.pi / n_classes) + r * 4 * np.pi + noise * rng.normal(size=r.shape)
    return np.stack([r * np.cos(theta), r * np.sin(theta)], axis=1), labels


# ---------------------------------------------------------------------------
# Part 1: the perceptron
# ---------------------------------------------------------------------------


def perceptron(X: np.ndarray, y: np.ndarray, max_epochs: int = 1000):
    """Rosenblatt's perceptron with a bias, starting from w = 0, b = 0 and cycling through the rows in order.
    On a mistake, y_i (w . x_i + b) <= 0, update w += y_i x_i and b += y_i. Stop after the first epoch with
    no mistakes, or after max_epochs. Returns (w, b, total number of mistakes, epochs run).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: layers with hand-written backward passes
# ---------------------------------------------------------------------------


class Linear:
    """y = x W + b, with W of shape (d_in, d_out) drawn from N(0, scale^2 / d_in) and b = 0."""

    def __init__(self, d_in: int, d_out: int, rng: np.random.Generator, scale: float = np.sqrt(2.0)):
        self.W = rng.standard_normal((d_in, d_out)) * scale / np.sqrt(d_in)
        self.b = np.zeros(d_out)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def forward(self, x):
        """Save x for the backward pass and return x @ W + b."""
        raise NotImplementedError  # TODO

    def backward(self, g):
        """Given g = dL/d(output), store dW and db (summed over the batch) and return dL/dx."""
        raise NotImplementedError  # TODO

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]


class ReLU:
    def forward(self, x):
        """max(x, 0); save what the backward pass needs."""
        raise NotImplementedError  # TODO

    def backward(self, g):
        """dL/dx from dL/d(output)."""
        raise NotImplementedError  # TODO

    def params(self):
        return []

    def grads(self):
        return []


class Tanh:
    def forward(self, x):
        """tanh(x); save what the backward pass needs."""
        raise NotImplementedError  # TODO

    def backward(self, g):
        """dL/dx from dL/d(output), using the saved output."""
        raise NotImplementedError  # TODO

    def params(self):
        return []

    def grads(self):
        return []


class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        """Apply the layers in order."""
        raise NotImplementedError  # TODO

    def backward(self, g):
        """Send the gradient through the layers in reverse order; return dL/d(input)."""
        raise NotImplementedError  # TODO

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def grads(self):
        return [g for layer in self.layers for g in layer.grads()]


def softmax_cross_entropy(logits: np.ndarray, labels: np.ndarray):
    """Mean cross-entropy of the integer labels under softmax(logits), computed stably, and the gradient
    with respect to the logits: (softmax - one_hot) / n. Returns (loss as a float, gradient).
    """
    raise NotImplementedError  # TODO


def mse_loss(pred: np.ndarray, target: np.ndarray):
    """Mean over all entries of (pred - target)^2, and its gradient with respect to pred."""
    raise NotImplementedError  # TODO


class SGD:
    """SGD with heavy-ball momentum: v = momentum * v + grad; p -= lr * v (in place)."""

    def __init__(self, model, lr: float, momentum: float = 0.0):
        self.model, self.lr, self.momentum = model, lr, momentum
        self.v = [np.zeros_like(p) for p in model.params()]

    def step(self):
        """For each parameter p with gradient g and velocity v: v = momentum * v + g, then p -= lr * v.
        Update the arrays in place (the model holds references to them).
        """
        raise NotImplementedError  # TODO

def gradcheck(model, loss_fn, x, y, eps: float = 1e-6) -> float:
    """Run forward, loss, and backward once to get the analytic gradients (copy them). Then, for every entry of
    every parameter, compute the central difference (L(p + eps) - L(p - eps)) / (2 eps), restoring the entry
    afterwards. Return the largest |analytic - numeric| / max(1e-8, |analytic| + |numeric|).
    """
    raise NotImplementedError  # TODO


def train(model, loss_fn, X, y, opt, epochs: int, batch_size: int, rng: np.random.Generator):
    """Minibatch training. Each epoch: order = rng.permutation(len(X)); for each consecutive batch of
    batch_size indices, forward, loss, backward, opt.step(). Return a list with each epoch's mean training
    loss (weight each batch's loss by its size).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: universal approximation, constructively
# ---------------------------------------------------------------------------


def relu_interpolant(knots: np.ndarray, values: np.ndarray) -> Sequential:
    """A Sequential(Linear(1, m), ReLU(), Linear(m, 1)) with m = len(knots) - 1 hidden units whose output is the
    piecewise-linear interpolant of (knots, values): equal to values[0] left of knots[0], linear between
    consecutive knots, and continuing the last slope right of knots[-1]. Hidden unit i computes
    relu(x - knots[i]); choose the output weights from the slopes. Set the weights directly.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: depth
# ---------------------------------------------------------------------------


def sawtooth_net(k: int) -> Sequential:
    """A width-2 ReLU network computing the k-fold composition of the tent map t(x) = 2x on [0, 1/2] and
    2 - 2x on [1/2, 1], for x in [0, 1]. Use t(x) = 2 relu(x) - 4 relu(x - 1/2). Layers: Linear(1, 2), ReLU,
    then k - 1 times Linear(2, 2), ReLU, then Linear(2, 1); set every weight and bias directly.
    """
    raise NotImplementedError  # TODO


def count_pieces(f, a: float, b: float, n_grid: int = 100_001, tol: float = 1e-6) -> int:
    """Number of linear pieces of a continuous piecewise-linear function f (vectorized over a 1-D array) on
    [a, b]. On a uniform grid of n_grid points, compute the slope of each grid interval; mark positions where
    consecutive slopes differ by more than tol * max(1, largest |slope|); merge runs of adjacent marks into one
    kink (a kink strictly inside an interval changes the slope twice); return number of kinks + 1.
    """
    raise NotImplementedError  # TODO

