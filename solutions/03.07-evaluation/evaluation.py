"""Reference solution for lab 03.07."""

from __future__ import annotations

from itertools import product
from math import factorial

import numpy as np
from scipy.optimize import minimize_scalar

# ---------------------------------------------------------------------------
# Data and models (given)
# ---------------------------------------------------------------------------


def sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def logistic_data(n: int, d: int, n_informative: int, rng: np.random.Generator, scale: float = 1.0):
    """Gaussian features; labels from a logistic model on the first n_informative features. (Given.)"""
    X = rng.standard_normal((n, d))
    w = np.zeros(d)
    w[:n_informative] = scale * rng.choice([-1.0, 1.0], n_informative)
    y = (rng.uniform(size=n) < sigmoid(X @ w)).astype(int)
    return X, y, w


def fit_logistic(X: np.ndarray, y: np.ndarray, lam: float = 1e-6, iters: int = 50):
    """L2-regularized logistic regression with an unpenalized intercept, by Newton's method. Returns (w, b). (Given.)"""
    n, d = X.shape
    A = np.column_stack([X, np.ones(n)])
    theta = np.zeros(d + 1)
    reg = lam * np.r_[np.ones(d), 0.0]
    for _ in range(iters):
        p = sigmoid(A @ theta)
        g = A.T @ (p - y) / n + reg * theta
        H = (A * (p * (1 - p))[:, None]).T @ A / n + np.diag(reg) + 1e-10 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        theta -= step
        if np.abs(step).max() < 1e-10:
            break
    return theta[:d], theta[d]


def nearest_centroid_fit_predict(Xtr, ytr, Xte):
    """Predict the class whose training mean is nearest. (Given.)"""
    c0, c1 = Xtr[ytr == 0].mean(0), Xtr[ytr == 1].mean(0)
    return (((Xte - c1) ** 2).sum(1) < ((Xte - c0) ** 2).sum(1)).astype(int)


# ---------------------------------------------------------------------------
# Part 1: validation splits and leakage
# ---------------------------------------------------------------------------


def kfold_indices(n: int, k: int, rng: np.random.Generator):
    """k folds of a random permutation of range(n), sizes differing by at most one. Returns [(train, test)]."""
    folds = np.array_split(rng.permutation(n), k)
    return [(np.concatenate(folds[:i] + folds[i + 1:]), folds[i]) for i in range(k)]


def stratified_kfold(y: np.ndarray, k: int, rng: np.random.Generator):
    """k folds in which every class is spread as evenly as possible: shuffle each class and deal its
    members to folds 0, 1, ..., k - 1, 0, 1, ... in turn."""
    fold_of = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        fold_of[idx] = np.arange(len(idx)) % k
    return [(np.flatnonzero(fold_of != i), np.flatnonzero(fold_of == i)) for i in range(k)]


def time_series_splits(n: int, k: int):
    """Expanding-window splits: cut range(n) into k + 1 contiguous blocks; split i trains on blocks 0..i
    and tests on block i + 1."""
    blocks = np.array_split(np.arange(n), k + 1)
    return [(np.concatenate(blocks[: i + 1]), blocks[i + 1]) for i in range(k)]


def top_features(X: np.ndarray, y: np.ndarray, m: int) -> np.ndarray:
    """Indices of the m features with the largest absolute correlation with y."""
    Xc = X - X.mean(0)
    yc = y - y.mean()
    corr = (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc**2).sum(0) * (yc**2).sum()) + 1e-300)
    return np.argsort(-np.abs(corr))[:m]


def cv_accuracy(X, y, splits, m: int, select_inside: bool) -> float:
    """Mean accuracy of nearest-centroid classification on the top-m features, over the splits.
    With select_inside, features are chosen from each training fold; otherwise once from all the data."""
    accs = []
    feats = None if select_inside else top_features(X, y, m)
    for tr, te in splits:
        f = top_features(X[tr], y[tr], m) if select_inside else feats
        accs.append(np.mean(nearest_centroid_fit_predict(X[tr][:, f], y[tr], X[te][:, f]) == y[te]))
    return float(np.mean(accs))


# ---------------------------------------------------------------------------
# Part 2: classification metrics
# ---------------------------------------------------------------------------


def confusion(y: np.ndarray, yhat: np.ndarray):
    """(tp, fp, fn, tn) for binary labels."""
    return (int(np.sum((yhat == 1) & (y == 1))), int(np.sum((yhat == 1) & (y == 0))),
            int(np.sum((yhat == 0) & (y == 1))), int(np.sum((yhat == 0) & (y == 0))))


def precision_recall_f1(y, yhat):
    """Precision, recall, and F1, each 0 when its denominator is 0."""
    tp, fp, fn, _ = confusion(y, yhat)
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def _sorted_counts(y, s):
    """Cumulative true and false positives at each distinct threshold, highest score first."""
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]  # last index of each group of tied scores
    tp = np.cumsum(y)[last]
    fp = (last + 1) - tp
    return tp, fp


def roc_curve(y: np.ndarray, s: np.ndarray):
    """(fpr, tpr) at every distinct threshold, highest first, starting from (0, 0) and ending at (1, 1)."""
    tp, fp = _sorted_counts(y, s)
    return np.r_[0.0, fp / fp[-1]], np.r_[0.0, tp / tp[-1]]


def roc_auc(y, s) -> float:
    """Area under the ROC curve by the trapezoid rule."""
    fpr, tpr = roc_curve(y, s)
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def average_precision(y, s) -> float:
    """sum_k (R_k - R_{k-1}) P_k over distinct thresholds k, highest first, with R_0 = 0."""
    tp, fp = _sorted_counts(y, s)
    precision = tp / (tp + fp)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


# ---------------------------------------------------------------------------
# Part 3: calibration
# ---------------------------------------------------------------------------


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def log_loss(y, p) -> float:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def reliability(y, p, n_bins: int = 10):
    """Equal-width bins on [0, 1] (p == 1 goes in the last bin). Returns (mean predicted probability,
    fraction of positives, count) per bin, with NaN for empty bins, and the expected calibration error
    sum_b (count_b / n) |positives_b - confidence_b|."""
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    count = np.bincount(b, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        conf = np.bincount(b, weights=p, minlength=n_bins) / count
        frac = np.bincount(b, weights=y, minlength=n_bins) / count
    m = count > 0
    ece = float(np.sum(count[m] / len(p) * np.abs(frac[m] - conf[m])))
    return conf, frac, count, ece


def fit_temperature(logits, y) -> float:
    """The T > 0 minimizing the log loss of sigmoid(logits / T), searched over log T in [-5, 5]."""
    res = minimize_scalar(lambda t: log_loss(y, sigmoid(logits / np.exp(t))), bounds=(-5, 5), method="bounded")
    return float(np.exp(res.x))


def fit_platt(logits, y):
    """Platt scaling: (a, b) of a logistic regression of y on the single feature logits."""
    w, b = fit_logistic(logits[:, None], y, lam=1e-8)
    return float(w[0]), float(b)


def isotonic_fit(s, y):
    """Isotonic regression by pool-adjacent-violators: the non-decreasing sequence closest in squared error
    to y ordered by s. Returns (sorted scores, fitted values)."""
    order = np.argsort(s, kind="stable")
    vals, wts, sizes = [], [], []
    for v in y[order].astype(float):
        vals.append(v), wts.append(1.0), sizes.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            w = wts[-2] + wts[-1]
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / w
            n = sizes[-2] + sizes[-1]
            del vals[-1], wts[-1], sizes[-1]
            vals[-1], wts[-1], sizes[-1] = v, w, n
    return s[order], np.repeat(vals, sizes)


def isotonic_predict(model, s_new):
    """Step-function prediction: the fitted value at the last sorted score <= s_new (the first if none)."""
    xs, fit = model
    return fit[np.clip(np.searchsorted(xs, s_new, side="right") - 1, 0, len(xs) - 1)]


def prior_shift(p, pi_train: float, pi_test: float):
    """Correct probabilities for a change in the positive-class rate: add log odds(pi_test) - log odds(pi_train)
    to the logit of p."""
    logit = np.log(p) - np.log1p(-p)
    shift = np.log(pi_test / (1 - pi_test)) - np.log(pi_train / (1 - pi_train))
    return sigmoid(logit + shift)


# ---------------------------------------------------------------------------
# Part 4: feature importance
# ---------------------------------------------------------------------------


def permutation_importance(score, X, y, rng: np.random.Generator, n_repeats: int = 5):
    """For each feature j: the mean over n_repeats of score(X, y) - score(X with column j permuted, y),
    using rng.permutation(len(X)) for each shuffle."""
    base = score(X, y)
    imp = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[:, j] = X[rng.permutation(len(X)), j]
            imp[j] += (base - score(Xp, y)) / n_repeats
    return imp


def shapley_values(f, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Exact interventional Shapley values of f at x. The value of a coalition S is the mean of f over the
    background rows with the features in S replaced by x's. Enumerates all 2^d coalitions."""
    d = len(x)
    masks = np.array(list(product([0, 1], repeat=d)), dtype=bool)  # coalition S as a boolean mask
    v = np.empty(len(masks))
    for m, S in enumerate(masks):
        Z = background.copy()
        Z[:, S] = x[S]
        v[m] = f(Z).mean()
    index = {tuple(S): m for m, S in enumerate(masks)}
    phi = np.zeros(d)
    for m, S in enumerate(masks):
        size = int(S.sum())
        weight = factorial(size) * factorial(d - size - 1) / factorial(d) if size < d else 0.0
        for j in np.flatnonzero(~S):
            T = S.copy()
            T[j] = True
            phi[j] += weight * (v[index[tuple(T)]] - v[m])
    return phi
