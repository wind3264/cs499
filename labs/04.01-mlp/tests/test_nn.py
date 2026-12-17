import numpy as np
import pytest

import nn as M


def piecewise(net):
    return lambda x: net.forward(x[:, None]).ravel()


# --- Part 1 --------------------------------------------------------------------


def test_perceptron_mistake_bound():
    for margin in (0.3, 0.1, 0.03):
        X, y, w_star = M.separable_data(300, 5, margin, np.random.default_rng(0))
        w, b, mistakes, epochs = M.perceptron(X, y, 10_000)
        assert np.all(y * (X @ w + b) > 0)
        R2 = (np.linalg.norm(X, axis=1) ** 2 + 1).max()  # inputs augmented with a constant 1 for the bias
        gamma = np.min(y * (X @ w_star))  # margin of the unit vector (w_star, 0)
        assert 0 < mistakes <= R2 / gamma**2


def test_perceptron_cannot_learn_xor():
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1.0]])
    y = np.array([-1, 1, 1, -1])
    w, b, mistakes, epochs = M.perceptron(X, y, 200)
    assert epochs == 200 and mistakes >= 200
    w, b, mistakes, epochs = M.perceptron(X, np.array([-1, 1, 1, 1]), 200)  # OR is separable
    assert epochs < 200


# --- Part 2 --------------------------------------------------------------------


def test_layers_and_losses():
    rng = np.random.default_rng(1)
    lin = M.Linear(3, 2, rng)
    x = rng.standard_normal((4, 3))
    assert np.allclose(lin.forward(x), x @ lin.W + lin.b)
    g = rng.standard_normal((4, 2))
    assert np.allclose(lin.backward(g), g @ lin.W.T)
    assert np.allclose(lin.dW, x.T @ g) and np.allclose(lin.db, g.sum(0))
    r = M.ReLU()
    assert np.allclose(r.forward(np.array([-1.0, 2.0])), [0, 2]) and np.allclose(r.backward(np.array([5.0, 5.0])), [0, 5])
    loss, dl = M.softmax_cross_entropy(np.array([[1000.0, 0.0], [0.0, 0.0]]), np.array([0, 1]))
    assert np.isclose(loss, np.log(2) / 2) and np.allclose(dl, [[0, 0], [0.25, -0.25]])
    loss, dp = M.mse_loss(np.array([[1.0], [3.0]]), np.array([[0.0], [0.0]]))
    assert np.isclose(loss, 5.0) and np.allclose(dp, [[1.0], [3.0]])


def test_gradcheck():
    rng = np.random.default_rng(2)
    net = M.Sequential(M.Linear(3, 5, rng), M.Tanh(), M.Linear(5, 4, rng), M.ReLU(), M.Linear(4, 3, rng))
    x, y = rng.standard_normal((6, 3)), rng.integers(0, 3, 6)
    assert M.gradcheck(net, M.softmax_cross_entropy, x, y) < 1e-5
    assert M.gradcheck(net, lambda p, t: M.mse_loss(p, t), x, rng.standard_normal((6, 3))) < 1e-5
    net.layers[0].backward = lambda g: g @ net.layers[0].W.T  # a backward pass that forgets dW
    assert M.gradcheck(net, M.softmax_cross_entropy, x, y) > 0.1


def test_sgd_momentum():
    rng = np.random.default_rng(3)
    net = M.Sequential(M.Linear(2, 1, rng))
    W0 = net.layers[0].W.copy()
    opt = M.SGD(net, lr=0.1, momentum=0.9)
    for _ in range(2):
        net.forward(np.ones((1, 2)))
        net.backward(np.ones((1, 1)))  # dW = 1 every step
        opt.step()
    assert np.allclose(net.layers[0].W, W0 - 0.1 * (1 + 1.9))


def test_train_spirals():
    X, y = M.make_spirals(200)
    Xt, yt = M.make_spirals(200, seed=1)
    rng = np.random.default_rng(0)
    net = M.Sequential(M.Linear(2, 16, rng), M.ReLU(), M.Linear(16, 16, rng), M.ReLU(), M.Linear(16, 3, rng))
    hist = M.train(net, M.softmax_cross_entropy, X, y, M.SGD(net, 0.05, 0.9), 300, 32, np.random.default_rng(0))
    assert len(hist) == 300 and hist[-1] < 0.3 * hist[0]
    assert np.mean(net.forward(Xt).argmax(1) == yt) > 0.95


# --- Part 3 --------------------------------------------------------------------


def test_relu_interpolant():
    knots = np.array([-1.0, 0.0, 0.5, 2.0])
    values = np.array([1.0, -1.0, 3.0, 0.0])
    net = M.relu_interpolant(knots, values)
    assert net.layers[0].W.shape == (1, 3)
    xs = np.linspace(-1, 2, 301)
    assert np.allclose(piecewise(net)(xs), np.interp(xs, knots, values))
    assert np.isclose(piecewise(net)(np.array([-5.0]))[0], 1.0)
    assert np.isclose(piecewise(net)(np.array([3.0]))[0], -2.0)  # last slope continues
    errs = []
    for m in (8, 16, 32):
        k = np.linspace(0, 2 * np.pi, m + 1)
        xs = np.linspace(0, 2 * np.pi, 5001)
        errs.append(np.abs(piecewise(M.relu_interpolant(k, np.sin(k)))(xs) - np.sin(xs)).max())
    assert errs[0] / errs[1] > 3.5 and errs[1] / errs[2] > 3.5  # error falls like 1/m^2


# --- Part 4 --------------------------------------------------------------------


def test_count_pieces():
    assert M.count_pieces(lambda x: 3 * x + 1, -1, 1) == 1
    assert M.count_pieces(np.abs, -1, 1, n_grid=1000) == 2  # kink exactly between grid points
    assert M.count_pieces(lambda x: np.abs(x - 0.3) + np.maximum(x - 0.7, 0), -1, 1) == 3
    rng = np.random.default_rng(4)
    for width in (3, 10):
        net = M.Sequential(M.Linear(1, width, rng), M.ReLU(), M.Linear(width, 1, rng))
        net.layers[0].b = rng.uniform(-1, 1, width)
        assert M.count_pieces(piecewise(net), -5, 5) <= width + 1  # one hidden layer: at most width + 1 pieces


def test_sawtooth():
    for k in (1, 3, 6):
        net = M.sawtooth_net(k)
        assert sum(p.size for p in net.params()) == 6 * k + 1
        xs = np.linspace(0, 1, 2**k + 1)
        assert np.allclose(piecewise(net)(xs), np.arange(2**k + 1) % 2)  # alternates 0, 1, 0, ...
        assert M.count_pieces(piecewise(net), 0, 1, n_grid=2**14 + 1) == 2**k
