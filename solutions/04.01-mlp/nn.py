"""Reference solution for lab 04.01."""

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
    """Rosenblatt's perceptron with a bias, cycling through the data in order. On a mistake
    (y_i (w.x_i + b) <= 0) update w += y_i x_i and b += y_i. Stops after the first epoch without mistakes.
    Returns (w, b, total mistakes, epochs run)."""
    w = np.zeros(X.shape[1])
    b = 0.0
    mistakes = 0
    for epoch in range(1, max_epochs + 1):
        clean = True
        for xi, yi in zip(X, y):
            if yi * (xi @ w + b) <= 0:
                w += yi * xi
                b += yi
                mistakes += 1
                clean = False
        if clean:
            return w, b, mistakes, epoch
    return w, b, mistakes, max_epochs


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
        self.x = x
        return x @ self.W + self.b

    def backward(self, g):
        self.dW = self.x.T @ g
        self.db = g.sum(0)
        return g @ self.W.T

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, g):
        return g * self.mask

    def params(self):
        return []

    def grads(self):
        return []


class Tanh:
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, g):
        return g * (1 - self.out**2)

    def params(self):
        return []

    def grads(self):
        return []


class Sequential:
    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, g):
        for layer in reversed(self.layers):
            g = layer.backward(g)
        return g

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def grads(self):
        return [g for layer in self.layers for g in layer.grads()]


def softmax_cross_entropy(logits: np.ndarray, labels: np.ndarray):
    """Mean cross-entropy of integer labels under softmax(logits), and its gradient with respect to logits."""
    z = logits - logits.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    n = len(labels)
    loss = -logp[np.arange(n), labels].mean()
    g = np.exp(logp)
    g[np.arange(n), labels] -= 1
    return float(loss), g / n


def mse_loss(pred: np.ndarray, target: np.ndarray):
    """Mean over all entries of (pred - target)^2, and its gradient with respect to pred."""
    diff = pred - target
    return float(np.mean(diff**2)), 2 * diff / diff.size


class SGD:
    """SGD with heavy-ball momentum: v = momentum * v + grad; p -= lr * v (in place)."""

    def __init__(self, model, lr: float, momentum: float = 0.0):
        self.model, self.lr, self.momentum = model, lr, momentum
        self.v = [np.zeros_like(p) for p in model.params()]

    def step(self):
        for p, g, v in zip(self.model.params(), self.model.grads(), self.v):
            v *= self.momentum
            v += g
            p -= self.lr * v


def gradcheck(model, loss_fn, x, y, eps: float = 1e-6) -> float:
    """Largest relative error |analytic - numeric| / max(1e-8, |analytic| + |numeric|) over every parameter
    entry, with numeric gradients by central differences."""
    loss, g = loss_fn(model.forward(x), y)
    model.backward(g)
    analytic = [gr.copy() for gr in model.grads()]
    worst = 0.0
    for p, a in zip(model.params(), analytic):
        for idx in np.ndindex(*p.shape):
            old = p[idx]
            p[idx] = old + eps
            lp = loss_fn(model.forward(x), y)[0]
            p[idx] = old - eps
            lm = loss_fn(model.forward(x), y)[0]
            p[idx] = old
            num = (lp - lm) / (2 * eps)
            worst = max(worst, abs(a[idx] - num) / max(1e-8, abs(a[idx]) + abs(num)))
    return worst


def train(model, loss_fn, X, y, opt, epochs: int, batch_size: int, rng: np.random.Generator):
    """Minibatch training: each epoch visits the data in the order rng.permutation(len(X)), in batches.
    Returns the mean training loss of each epoch."""
    history = []
    for _ in range(epochs):
        order = rng.permutation(len(X))
        total = 0.0
        for start in range(0, len(X), batch_size):
            idx = order[start:start + batch_size]
            loss, g = loss_fn(model.forward(X[idx]), y[idx])
            model.backward(g)
            opt.step()
            total += loss * len(idx)
        history.append(total / len(X))
    return history


# ---------------------------------------------------------------------------
# Part 3: universal approximation, constructively
# ---------------------------------------------------------------------------


def relu_interpolant(knots: np.ndarray, values: np.ndarray) -> Sequential:
    """A one-hidden-layer ReLU network (Linear(1, m), ReLU, Linear(m, 1)) with m = len(knots) - 1 hidden
    units that equals the piecewise-linear interpolant of (knots, values) on [knots[0], knots[-1]],
    is constant at values[0] to the left, and continues the last slope to the right. Knots are increasing."""
    slopes = np.diff(values) / np.diff(knots)
    m = len(knots) - 1
    hidden = Linear(1, m, np.random.default_rng(0))
    hidden.W = np.ones((1, m))
    hidden.b = -knots[:-1].astype(float)
    out = Linear(m, 1, np.random.default_rng(0))
    out.W = np.diff(np.r_[0.0, slopes])[:, None]
    out.b = np.array([float(values[0])])
    return Sequential(hidden, ReLU(), out)


# ---------------------------------------------------------------------------
# Part 4: depth
# ---------------------------------------------------------------------------


def sawtooth_net(k: int) -> Sequential:
    """A width-2 ReLU network computing the k-fold composition of the tent map t(x) = 2x on [0, 1/2],
    2 - 2x on [1/2, 1], for x in [0, 1]. Use t(x) = 2 relu(x) - 4 relu(x - 1/2). The network is
    Linear(1, 2), ReLU, then (k - 1) times Linear(2, 2), ReLU, and finally Linear(2, 1)."""
    rng = np.random.default_rng(0)
    first = Linear(1, 2, rng)
    first.W, first.b = np.array([[1.0, 1.0]]), np.array([0.0, -0.5])
    layers = [first, ReLU()]
    combine = np.array([2.0, -4.0])  # t = 2 h1 - 4 h2
    for _ in range(k - 1):
        mid = Linear(2, 2, rng)
        mid.W = np.outer(combine, [1.0, 1.0])  # feed t into both units of the next layer
        mid.b = np.array([0.0, -0.5])
        layers += [mid, ReLU()]
    last = Linear(2, 1, rng)
    last.W, last.b = combine[:, None], np.zeros(1)
    return Sequential(*layers, last)


def count_pieces(f, a: float, b: float, n_grid: int = 100_001, tol: float = 1e-6) -> int:
    """Number of linear pieces of a continuous piecewise-linear f on [a, b], estimated on a uniform grid:
    find the grid intervals where the slope changes by more than tol (relative to the largest slope), merge
    adjacent changes (a kink inside an interval changes the slope twice), and return kinks + 1."""
    x = np.linspace(a, b, n_grid)
    s = np.diff(f(x)) / np.diff(x)
    change = np.abs(np.diff(s)) > tol * max(1.0, np.abs(s).max())
    idx = np.flatnonzero(change)
    if len(idx) == 0:
        return 1
    kinks = 1 + int(np.sum(np.diff(idx) > 1))
    return kinks + 1
