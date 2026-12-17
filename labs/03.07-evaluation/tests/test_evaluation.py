import numpy as np

import evaluation as M


def mann_whitney(y, s):
    pos, neg = s[y == 1], s[y == 0]
    return ((pos[:, None] > neg[None, :]).mean() + 0.5 * (pos[:, None] == neg[None, :]).mean())


# --- Part 1 --------------------------------------------------------------------


def test_splits():
    rng = np.random.default_rng(0)
    for tr, te in (s := M.kfold_indices(23, 5, rng)):
        assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 23
    assert sorted(np.concatenate([te for _, te in s]).tolist()) == list(range(23))
    assert {len(te) for _, te in s} <= {4, 5}
    y = np.r_[np.zeros(90), np.ones(10)].astype(int)
    for tr, te in M.stratified_kfold(y, 5, rng):
        assert y[te].sum() == 2 and len(te) == 20
    ts = M.time_series_splits(100, 4)
    assert len(ts) == 4
    for tr, te in ts:
        assert tr.max() < te.min() and tr.min() == 0
    assert ts[-1][1][-1] == 99


def test_leakage():
    leaky, honest = [], []
    for s in range(6):
        rng = np.random.default_rng(s)
        X = rng.standard_normal((50, 3000))
        y = rng.permutation(np.r_[np.zeros(25), np.ones(25)]).astype(int)  # labels are pure noise
        splits = M.kfold_indices(50, 5, rng)
        leaky.append(M.cv_accuracy(X, y, splits, 20, select_inside=False))
        honest.append(M.cv_accuracy(X, y, splits, 20, select_inside=True))
    assert np.mean(leaky) > 0.85 and np.mean(honest) < 0.6
    assert list(M.top_features(np.column_stack([np.zeros(4) + [0, 1, 0, 1], [1.0, 0, 0, 0], [0, 3.0, 0, 3]]), np.array([0, 1, 0, 1]), 2)) in ([0, 2], [2, 0])


# --- Part 2 --------------------------------------------------------------------


def test_threshold_metrics():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 1])
    yhat = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    assert M.confusion(y, yhat) == (2, 1, 2, 3)
    p, r, f = M.precision_recall_f1(y, yhat)
    assert np.isclose(p, 2 / 3) and np.isclose(r, 0.5) and np.isclose(f, 4 / 7)
    assert M.precision_recall_f1(y, np.zeros(8, dtype=int)) == (0.0, 0.0, 0.0)


def test_roc_and_ap():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=400) < 0.3).astype(int)
    s = np.round(rng.standard_normal(400) + y, 1)  # rounding creates ties
    fpr, tpr = M.roc_curve(y, s)
    assert fpr[0] == tpr[0] == 0 and fpr[-1] == tpr[-1] == 1 and np.all(np.diff(fpr) >= 0)
    assert np.isclose(M.roc_auc(y, s), mann_whitney(y, s))
    assert np.isclose(M.roc_auc(y, -s), 1 - M.roc_auc(y, s))
    assert np.isclose(M.average_precision(y, y + 0.0), 1.0)
    assert np.isclose(M.average_precision(np.array([1, 0, 1, 0]), np.array([4.0, 3, 2, 1])), (1 + 2 / 3) / 2)
    # the same score distributions at lower prevalence: AUC stays, average precision collapses
    rng = np.random.default_rng(2)
    res = {}
    for prev in (0.5, 0.01):
        y = (rng.uniform(size=50000) < prev).astype(int)
        s = rng.standard_normal(50000) + 1.5 * y
        res[prev] = (M.roc_auc(y, s), M.average_precision(y, s))
    assert abs(res[0.5][0] - res[0.01][0]) < 0.02 and res[0.01][1] < 0.3 * res[0.5][1]


# --- Part 3 --------------------------------------------------------------------


def calibration_data():
    rng = np.random.default_rng(2)
    X, y, w = M.logistic_data(3500, 100, 10, rng, scale=0.5)
    tr, va, te = np.arange(500), np.arange(500, 1500), np.arange(1500, 3500)
    wh, b = M.fit_logistic(X[tr], y[tr])
    return X @ wh + b, y, va, te


def test_scores_and_reliability():
    y = np.array([0, 1, 1, 0])
    p = np.array([0.1, 0.8, 1.0, 0.35])
    assert np.isclose(M.brier(y, p), (0.01 + 0.04 + 0 + 0.1225) / 4)
    assert np.isclose(M.log_loss(y, p), -np.mean(np.log([0.9, 0.8, 1 - 1e-15, 0.65])))
    conf, frac, count, ece = M.reliability(y, p, n_bins=4)
    assert count.tolist() == [1, 1, 0, 2] and np.isnan(conf[2])
    assert np.isclose(ece, 0.25 * 0.1 + 0.25 * 0.35 + 0.5 * abs(1 - 0.9))


def test_recalibration():
    z, y, va, te = calibration_data()
    raw = M.sigmoid(z[te])
    T = M.fit_temperature(z[va], y[va])
    assert 1.8 < T < 2.8  # the overfit model is overconfident
    cal = M.sigmoid(z[te] / T)
    assert M.reliability(y[te], cal)[3] < 0.5 * M.reliability(y[te], raw)[3]
    assert M.log_loss(y[te], cal) < M.log_loss(y[te], raw) - 0.05
    assert np.isclose(M.roc_auc(y[te], cal), M.roc_auc(y[te], raw))  # a monotone map keeps the ranking
    a, b = M.fit_platt(z[va], y[va])
    assert abs(a - 1 / T) < 0.05 and abs(b) < 0.1


def test_isotonic():
    xs, fit = M.isotonic_fit(np.array([0.1, 0.2, 0.3, 0.4]), np.array([1, 0, 0, 1]))
    assert np.allclose(fit, [1 / 3, 1 / 3, 1 / 3, 1])
    assert np.allclose(M.isotonic_predict((xs, fit), np.array([0.0, 0.25, 0.4, 9.0])), [1 / 3, 1 / 3, 1, 1])
    z, y, va, te = calibration_data()
    model = M.isotonic_fit(z[va], y[va])
    assert np.all(np.diff(model[1]) >= 0) and np.isclose(model[1].mean(), y[va].mean())
    assert M.reliability(y[te], M.isotonic_predict(model, z[te]))[3] < 0.06


def test_prior_shift():
    rng = np.random.default_rng(3)
    X, _, w = M.logistic_data(100000, 5, 5, rng)
    y = (rng.uniform(size=len(X)) < M.sigmoid(X @ w - 4)).astype(int)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    train = np.r_[pos[:1500], neg[:1500]]  # a balanced training set
    test = np.r_[pos[1500:], neg[1500:]]
    wb, bb = M.fit_logistic(X[train], y[train])
    p = M.sigmoid(X[test] @ wb + bb)
    q = M.prior_shift(p, 0.5, y[test].mean())
    assert abs(q.mean() - y[test].mean()) < 0.01 < abs(p.mean() - y[test].mean())
    assert M.log_loss(y[test], q) < 0.6 * M.log_loss(y[test], p)


# --- Part 4 --------------------------------------------------------------------


def test_permutation_importance():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((1000, 3))
    y = (rng.uniform(size=1000) < M.sigmoid(2 * X[:, 0] + X[:, 1])).astype(int)
    w, b = M.fit_logistic(X, y)
    score = lambda A, yy: -M.log_loss(yy, M.sigmoid(A @ w + b))
    X0 = X.copy()
    imp = M.permutation_importance(score, X, y, np.random.default_rng(5))
    assert np.array_equal(X, X0)
    assert imp[0] > imp[1] > 0.02 and abs(imp[2]) < 0.01


def test_shapley():
    rng = np.random.default_rng(6)
    bg = rng.standard_normal((50, 4))
    x = rng.standard_normal(4)
    w = np.array([1.0, -2.0, 0.5, 0.0])
    phi = M.shapley_values(lambda A: A @ w + 3, x, bg)
    assert np.allclose(phi, w * (x - bg.mean(0)))  # linear model: weight times deviation from the mean
    f = lambda A: A[:, 0] * A[:, 1] + np.sin(A[:, 2])
    phi = M.shapley_values(f, x, bg)
    assert np.isclose(phi.sum(), f(x[None])[0] - f(bg).mean())  # efficiency
    assert np.isclose(phi[3], 0)  # a feature f ignores gets nothing
    sym = M.shapley_values(lambda A: A[:, 0] * A[:, 1], np.array([2.0, 2.0]), np.zeros((1, 2)))
    assert np.allclose(sym, [2.0, 2.0])  # symmetric features split the credit
