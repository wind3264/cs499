"""Lab 03.07: evaluation and practice.

Part 1: validation splits (k-fold, stratified, time series) and a leakage experiment.
Part 2: classification metrics - confusion counts, precision, recall, F1, ROC curves and AUC, and
        average precision.
Part 3: calibration - reliability bins and ECE, Brier score, temperature and Platt scaling, isotonic
        regression, and correcting for a change in class balance.
Part 4: feature importance - permutation importance and exact Shapley values.

Labels are 0/1 integer arrays; scores and probabilities are float arrays.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/03.07-evaluation
"""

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
    """Split rng.permutation(n) into k folds with np.array_split. Returns a list of (train, test) index
    arrays, the test set of split i being fold i.
    """
    raise NotImplementedError  # TODO


def stratified_kfold(y: np.ndarray, k: int, rng: np.random.Generator):
    """k folds that spread every class evenly: for each class c in np.unique(y), shuffle its indices with
    rng.permutation and deal them to folds 0, 1, ..., k - 1, 0, 1, ... in turn. Returns [(train, test)].
    """
    raise NotImplementedError  # TODO


def time_series_splits(n: int, k: int):
    """Expanding-window splits: cut range(n) into k + 1 contiguous blocks with np.array_split; split i
    trains on blocks 0..i and tests on block i + 1. Returns [(train, test)].
    """
    raise NotImplementedError  # TODO


def top_features(X: np.ndarray, y: np.ndarray, m: int) -> np.ndarray:
    """Indices of the m features (columns of X) with the largest absolute Pearson correlation with y, largest
    first.
    """
    raise NotImplementedError  # TODO


def cv_accuracy(X, y, splits, m: int, select_inside: bool) -> float:
    """Mean accuracy over the splits of nearest_centroid_fit_predict using the top-m features. If
    select_inside, choose the features from each training fold; otherwise choose them once from all of
    (X, y) before splitting, which leaks.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: classification metrics
# ---------------------------------------------------------------------------


def confusion(y: np.ndarray, yhat: np.ndarray):
    """(tp, fp, fn, tn) as ints, for 0/1 labels y and predictions yhat."""
    raise NotImplementedError  # TODO


def precision_recall_f1(y, yhat):
    """(precision, recall, F1); each is 0.0 when its denominator is 0."""
    raise NotImplementedError  # TODO


def _sorted_counts(y, s):
    """Sort by decreasing score. At each distinct score value (a group of ties counts as one threshold),
    return the cumulative counts of true positives and false positives of everything scored at least
    that high, as two arrays, highest threshold first.
    """
    raise NotImplementedError  # TODO


def roc_curve(y: np.ndarray, s: np.ndarray):
    """(fpr, tpr) at each distinct threshold from _sorted_counts, with (0, 0) prepended, so the curve ends at
    (1, 1).
    """
    raise NotImplementedError  # TODO


def roc_auc(y, s) -> float:
    """Area under roc_curve by the trapezoid rule."""
    raise NotImplementedError  # TODO


def average_precision(y, s) -> float:
    """sum over distinct thresholds k (highest first) of (R_k - R_{k-1}) * P_k, with R_0 = 0, where P_k and
    R_k are the precision and recall of predicting positive for scores at least threshold k.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: calibration
# ---------------------------------------------------------------------------


def brier(y, p) -> float:
    """Mean squared difference between the probabilities and the 0/1 labels."""
    raise NotImplementedError  # TODO


def log_loss(y, p) -> float:
    """Mean binary cross-entropy, with p clipped to [1e-15, 1 - 1e-15]."""
    raise NotImplementedError  # TODO


def reliability(y, p, n_bins: int = 10):
    """n_bins equal-width bins on [0, 1]; bin = min(int(p * n_bins), n_bins - 1). Returns (mean p per bin,
    fraction of positives per bin, count per bin, ECE), with NaN for the means of empty bins and
    ECE = sum over nonempty bins of (count / n) |fraction - mean p|.
    """
    raise NotImplementedError  # TODO


def fit_temperature(logits, y) -> float:
    """The T > 0 minimizing log_loss(y, sigmoid(logits / T)). Optimize t = log T over [-5, 5] with
    scipy.optimize.minimize_scalar(method="bounded") and return exp(t).
    """
    raise NotImplementedError  # TODO


def fit_platt(logits, y):
    """Platt scaling: fit_logistic on the single feature logits (lam=1e-8); return (a, b) as floats so that
    the calibrated probability is sigmoid(a * logit + b).
    """
    raise NotImplementedError  # TODO


def isotonic_fit(s, y):
    """Isotonic regression by pool adjacent violators. Sort by s (stable); scan y in that order, keeping a
    stack of blocks (mean, weight, size); push each value as its own block, and while the last two blocks
    are out of order, merge them into one with the weighted mean. Returns (sorted s, fitted value for
    each sorted point).
    """
    raise NotImplementedError  # TODO


def isotonic_predict(model, s_new):
    """For each new score, the fitted value at the last sorted training score <= it (the first fitted value
    if there is none): use np.searchsorted(side="right") - 1, clipped to valid indices.
    """
    raise NotImplementedError  # TODO


def prior_shift(p, pi_train: float, pi_test: float):
    """Correct probabilities trained at positive rate pi_train for deployment at rate pi_test: add
    log(pi_test / (1 - pi_test)) - log(pi_train / (1 - pi_train)) to the logit of p and apply sigmoid.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: feature importance
# ---------------------------------------------------------------------------


def permutation_importance(score, X, y, rng: np.random.Generator, n_repeats: int = 5):
    """For each column j: average over n_repeats of score(X, y) - score(X with column j replaced by
    X[rng.permutation(len(X)), j], y). Do not modify X. Returns one importance per feature.
    """
    raise NotImplementedError  # TODO


def shapley_values(f, x: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Exact interventional Shapley values. For a coalition S (a set of feature indices), v(S) is the mean of
    f over the background rows with the columns in S set to x's values. Then
    phi_j = sum over S not containing j of |S|! (d - |S| - 1)! / d! * (v(S + j) - v(S)).
    Enumerate all 2^d coalitions (itertools.product([0, 1], repeat=d) gives boolean masks).
    """
    raise NotImplementedError  # TODO

