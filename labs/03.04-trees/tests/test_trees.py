import numpy as np
import pytest

import trees as T


def data(n=600, seed=0):
    return T.friedman1(n, np.random.default_rng(seed))


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


# --- Part 1 --------------------------------------------------------------------


def test_impurity():
    assert np.isclose(T.gini(np.array([0.5, 0.5])), 0.5) and T.gini(np.array([1.0, 0.0])) == 0.0
    assert np.isclose(T.entropy(np.array([0.5, 0.5])), 1.0) and T.entropy(np.array([1.0, 0.0])) == 0.0
    assert np.isclose(T.entropy(np.full(8, 1 / 8)), 3.0)


def test_best_split_exact():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, (40, 3))
    y = np.where(X[:, 1] > 0.6, 5.0, 0.0) + 0.1 * rng.standard_normal(40)
    j, thr, gain = T.best_split_exact(X, y, range(3), 1)
    assert j == 1 and 0.5 < thr < 0.7
    # Brute force over every midpoint of every feature.
    sse = lambda v: ((v - v.mean()) ** 2).sum() if len(v) else 0.0
    best = 0.0
    for f in range(3):
        xs = np.unique(X[:, f])
        for t in (xs[1:] + xs[:-1]) / 2:
            m = X[:, f] <= t
            best = max(best, sse(y) - sse(y[m]) - sse(y[~m]))
    assert np.isclose(gain, best)
    assert T.best_split_exact(X[:3], y[:3], range(3), 2)[0] == -1  # min_leaf makes every split invalid


def test_build_and_predict():
    X, y = data(200)
    stump = T.build_tree(X, y, 0)
    assert stump.n_leaves == 1 and np.allclose(T.predict_tree(stump, X), y.mean())
    full = T.build_tree(X, y, 50)
    assert np.allclose(T.predict_tree(full, X), y)  # distinct inputs: a deep tree memorizes
    d3 = T.build_tree(X, y, 3)
    assert d3.n_leaves <= 8


def test_depth_tradeoff():
    X, y = data(600)
    Xt, yt = data(3000, 1)
    err = {d: rmse(T.predict_tree(T.build_tree(X, y, d), Xt), yt) for d in (1, 6, 50)}
    assert err[6] < err[1] and err[6] < err[50]


# --- Part 2 --------------------------------------------------------------------


def test_random_forest():
    X, y = data(400)
    Xt, yt = data(3000, 1)
    trees, oob = T.random_forest(X, y, 25, None, np.random.default_rng(2))
    forest = rmse(T.predict_forest(trees, Xt), yt)
    single = np.mean([rmse(T.predict_tree(t, Xt), yt) for t in trees])
    assert forest < 0.75 * single  # averaging cancels much of the variance
    oob_err = np.sqrt(np.nanmean((oob - y) ** 2))
    assert np.isnan(oob).mean() < 0.01 and abs(oob_err - forest) < 0.15 * forest  # OOB estimates test error
    trees3, _ = T.random_forest(X, y, 5, 3, np.random.default_rng(3))
    used = {int(f) for t in trees3 for f in t.feature if f >= 0}
    assert len(used) >= 5


# --- Part 3 --------------------------------------------------------------------


def test_bins():
    X, _ = data(1000)
    edges = T.make_bins(X, 16)
    Xb = T.apply_bins(X, edges)
    assert Xb.min() >= 0 and Xb.max() <= 15
    counts = np.bincount(Xb[:, 0], minlength=16)
    assert counts.min() > 40 and counts.max() < 90  # quantile bins are roughly equally full
    assert T.apply_bins(np.array([[-5.0] * 10, [5.0] * 10]), edges)[1, 0] == len(edges[0])


def test_hist_gain_matches_exact():
    X, y = data(60)
    edges = T.make_bins(X, 1000)  # more bins than points: every value gets its own bin
    Xb = T.apply_bins(X, edges)
    j, t, gain = T.best_split_hist(Xb, -y, np.ones_like(y), 1000, 0.0, 0.0, 1.0)
    je, thr, gain_e = T.best_split_exact(X, y, range(10), 1)
    assert j == je and np.isclose(gain, gain_e / 2)  # squared loss, lam = 0: half the SSE reduction
    assert np.isclose(T.leaf_weight(-6.0, 3.0, 1.0), 1.5)


def test_leafwise_vs_depthwise():
    X, y = data(500)
    Xb = T.apply_bins(X, T.make_bins(X, 32))
    g, h = -(y - y.mean()), np.ones_like(y)
    loss = {}
    for pol in ("depthwise", "leafwise"):
        tree = T.grow_tree_hist(Xb, g, h, 32, 3, 10, lam=0.0, policy=pol)
        assert tree.n_leaves == 3
        loss[pol] = np.sum((y - y.mean() - T.predict_tree(tree, Xb)) ** 2)
    assert loss["leafwise"] <= loss["depthwise"] + 1e-9


def test_gbm_regression():
    X, y = data(1000)
    Xt, yt = data(3000, 1)
    m = T.gbm_fit(X, y, "squared", 300, 0.1, max_leaves=8, max_depth=3)
    errs = np.sqrt(np.mean((T.gbm_staged_predict(m, Xt) - yt) ** 2, axis=1))
    assert errs.shape == (300,) and errs[-1] < 1.6 and errs[0] > 4.0
    fast = T.gbm_fit(X, y, "squared", 60, 1.0, max_leaves=8, max_depth=3)
    errs_fast = np.sqrt(np.mean((T.gbm_staged_predict(fast, Xt) - yt) ** 2, axis=1))
    assert errs_fast.min() > errs.min() + 0.3  # shrinkage matters


def test_gbm_logistic():
    rng = np.random.default_rng(4)
    F = rng.standard_normal(5)
    y = np.array([0.0, 1.0, 1.0, 0.0, 1.0])
    g, h = T.loss_grad_hess("logistic", y, F)
    loss = lambda F: np.logaddexp(0, F) - y * F
    assert np.allclose(g, (loss(F + 1e-6) - loss(F - 1e-6)) / 2e-6, atol=1e-6)
    assert np.allclose(h, (loss(F + 1e-4) - 2 * loss(F) + loss(F - 1e-4)) / 1e-8, atol=1e-4)
    X, yr = data(1000)
    Xt, yrt = data(3000, 1)
    yb, ybt = (yr > np.median(yr)).astype(float), (yrt > np.median(yr)).astype(float)
    m = T.gbm_fit(X, yb, "logistic", 200, 0.1, max_leaves=8, max_depth=3)
    assert np.isclose(m["F0"], np.log(yb.mean() / (1 - yb.mean())))
    S = T.gbm_staged_predict(m, Xt)
    assert np.mean((S[-1] > 0) == ybt) > 0.85
