import math

import numpy as np
import pytest
import torch

import theory as T

# --- Part 1 --------------------------------------------------------------------


def test_finite_class_bound():
    assert T.finite_class_bound(200, 101, 0.05) == pytest.approx(math.sqrt((math.log(101) + math.log(40)) / 400))
    assert T.finite_class_bound(800, 101, 0.05) == pytest.approx(T.finite_class_bound(200, 101, 0.05) / 2)


def test_threshold_erm():
    x = np.array([0.1, 0.2, 0.35, 0.6, 0.9])
    y = np.array([0, 0, 1, 1, 1])
    th = np.linspace(0, 1, 11)
    assert th[T.threshold_erm(x, y, th)] == pytest.approx(0.3)


def test_bound_holds_in_simulation():
    gaps = T.erm_generalization_gaps(200, 101, 0.1, 1000, np.random.default_rng(0))
    assert gaps.shape == (1000,)
    bound = T.finite_class_bound(200, 101, 0.05)
    assert np.mean(gaps > bound) <= 0.05  # the guarantee
    assert np.quantile(gaps, 0.95) < bound / 2  # and it is loose
    assert gaps.mean() > 0  # ERM's empirical risk is optimistic on average


def test_rademacher_linear():
    X = np.random.default_rng(1).normal(size=(100, 10))
    est = T.rademacher_linear(X, 2.0, 4000, np.random.default_rng(2))
    bound = T.rademacher_linear_bound(X, 2.0)
    assert bound == pytest.approx(2.0 * math.sqrt(np.sum(X**2)) / 100)
    assert 0.9 * bound < est <= bound * 1.01


def test_shattering():
    three = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert T.shattered_by_halfspaces(three)
    assert not T.shattered_by_halfspaces(np.vstack([three, [[1.0, 1.0]]]))  # XOR labeling fails
    assert not T.shattered_by_halfspaces(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]]))  # collinear
    assert T.linearly_separable(np.array([[0.0], [1.0]]), np.array([1, 0]))


# --- Part 2 --------------------------------------------------------------------


def test_min_norm_regression():
    r = np.random.default_rng(3)
    Phi, y = r.normal(size=(10, 30)), r.normal(size=10)
    w = T.min_norm_regression(Phi, y)
    np.testing.assert_allclose(Phi @ w, y, atol=1e-10)  # interpolates
    w2 = w + (np.eye(30) - np.linalg.pinv(Phi) @ Phi) @ r.normal(size=30)
    assert np.linalg.norm(w) < np.linalg.norm(w2)  # every other interpolator is longer
    wr = T.min_norm_regression(Phi, y, ridge=0.5)
    np.testing.assert_allclose(wr, np.linalg.solve(Phi.T @ Phi + 0.5 * np.eye(30), Phi.T @ y), atol=1e-10)


def test_double_descent():
    err = {p: np.mean([T.random_features_test_error(p, seed=s) for s in range(3)]) for p in (50, 100, 200, 400, 4000)}
    assert err[200] > 10 * err[50]  # the peak at the interpolation threshold, p = n = 200
    assert err[100] < err[200] and err[400] < err[200]
    assert err[4000] < err[50]  # the second descent ends below the best underparameterized model
    ridge = np.mean([T.random_features_test_error(200, ridge=0.1, seed=s) for s in range(3)])
    assert ridge < 1.0  # regularization removes the peak


# --- Part 3 --------------------------------------------------------------------


def test_gd_finds_min_norm_solution():
    r = np.random.default_rng(4)
    X, y = r.normal(size=(20, 50)), r.normal(size=20)
    w = T.gd_least_squares(X, y, 0.1, 5000)
    np.testing.assert_allclose(w, np.linalg.pinv(X) @ y, atol=1e-8)


def separable_data():
    r = np.random.default_rng(1)
    pos = r.normal(size=(30, 2)) * 0.7 + np.array([1.5, 4.0])
    neg = r.normal(size=(30, 2)) * 0.7 + np.array([-1.5, -4.0])
    X = np.vstack([pos, neg, [[0.8, -0.5]], [[-0.8, 0.5]]])
    return X, np.r_[np.ones(30), -np.ones(30), 1.0, -1.0]


def test_max_margin_direction():
    X, s = separable_data()
    w = T.max_margin_direction(X, s)
    assert np.linalg.norm(w) == pytest.approx(1.0)
    m = T.normalized_margin(w, X, s)
    r = np.random.default_rng(5)
    for _ in range(200):  # no other direction has a larger margin
        v = w + 0.05 * r.normal(size=2)
        assert T.normalized_margin(v, X, s) <= m + 1e-9


def test_gd_converges_to_max_margin_direction():
    X, s = separable_data()
    w_star = T.max_margin_direction(X, s)
    ws = T.gd_logistic(X, s, 1.0, [10, 100, 1000, 100_000])
    cos = [w @ w_star / np.linalg.norm(w) for w in ws]
    margins = [T.normalized_margin(w, X, s) for w in ws]
    norms = [np.linalg.norm(w) for w in ws]
    assert cos[0] < 0.8 and cos[-1] > 0.9998
    assert margins == sorted(margins)
    assert margins[-1] > 0.97 * T.normalized_margin(w_star, X, s)
    assert norms == sorted(norms) and norms[-1] > 10  # the norm grows without bound (like log t)


# --- Part 4 --------------------------------------------------------------------


def test_empirical_ntk():
    params = T.init_two_layer(8, seed=1)
    X = torch.randn(5, 2, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    K = T.empirical_ntk(params, X)
    J = torch.autograd.functional.jacobian(lambda W, a: T.two_layer([W, a], X), tuple(params))
    J = torch.cat([j.reshape(5, -1) for j in J], dim=1)
    torch.testing.assert_close(K, J @ J.T)
    assert torch.linalg.eigvalsh(K).min() > -1e-10


def test_kernel_freezes_as_width_grows():
    small = T.ntk_movement(16)
    big = T.ntk_movement(1024)
    assert small[2] < 0.1 and big[2] < 0.1  # both fit the data
    assert small[0] > 10 * big[0]  # the kernel barely moves in the wide network
    assert small[1] > 4 * big[1]  # and neither do the first-layer weights
