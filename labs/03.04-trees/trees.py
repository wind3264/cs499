"""Lab 03.04: trees and ensembles.

Part 1: CART regression trees - impurity measures, exact best splits by sorting, recursive growth, and
        vectorized prediction.
Part 2: bagging and random forests, with out-of-bag error estimates.
Part 3: second-order gradient boosting in the style of XGBoost and LightGBM - quantile histograms, the
        regularized split gain and leaf weights, depth-wise and leaf-wise growth, and squared and logistic
        losses.

Trees are stored in the flat-array Tree class below. Samples with x[feature] <= threshold go left; for
histogram trees, x is the bin index and the threshold is a bin index.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/03.04-trees
"""

from __future__ import annotations

import heapq

import numpy as np

# ---------------------------------------------------------------------------
# Data (given)
# ---------------------------------------------------------------------------


def friedman1(n: int, rng: np.random.Generator, noise: float = 1.0, d: int = 10):
    """Friedman's regression benchmark: 10 uniform features, only the first five matter. (Given.)"""
    X = rng.uniform(0, 1, (n, d))
    f = 10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    return X, f + noise * rng.standard_normal(n)


# A tree is stored in flat arrays: feature[k] and threshold[k] for internal nodes (feature -1 at leaves),
# left[k] and right[k] child indices, value[k] the prediction at leaves. Samples with
# x[feature] <= threshold go left.


class Tree:
    """Flat-array binary tree. (Given.)"""

    def __init__(self):
        self.feature, self.threshold, self.left, self.right, self.value = [], [], [], [], []

    def add_node(self, value: float) -> int:
        for arr, v in ((self.feature, -1), (self.threshold, 0.0), (self.left, -1), (self.right, -1), (self.value, value)):
            arr.append(v)
        return len(self.value) - 1

    def finalize(self):
        self.feature = np.array(self.feature)
        self.threshold = np.array(self.threshold, dtype=float)
        self.left, self.right = np.array(self.left), np.array(self.right)
        self.value = np.array(self.value, dtype=float)
        return self

    @property
    def n_leaves(self) -> int:
        return int(np.sum(np.asarray(self.feature) < 0))


def predict_tree(tree: Tree, X: np.ndarray) -> np.ndarray:
    """Route all rows of X through the tree at once: keep an array of current nodes (all 0 at first); while
    some rows sit at internal nodes (feature >= 0), move those rows left if X[row, feature] <= threshold,
    right otherwise. Return the values of the leaves reached.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 1: CART regression trees
# ---------------------------------------------------------------------------


def gini(p: np.ndarray) -> float:
    """Gini impurity 1 - sum p_k^2 of a class-probability vector."""
    raise NotImplementedError  # TODO


def entropy(p: np.ndarray) -> float:
    """Entropy in bits, -sum p_k log2 p_k, ignoring zero entries."""
    raise NotImplementedError  # TODO


def best_split_exact(X: np.ndarray, y: np.ndarray, features, min_leaf: int):
    """The SSE-reducing split over the given features. For each feature, sort the samples (stable sort), use
    prefix sums to get the total SSE of every left/right partition in one pass, and consider only cut points
    between distinct consecutive values with at least min_leaf samples on each side. The threshold is the
    midpoint of the two values. Return (feature, threshold, SSE of the parent minus SSE of the children) for
    the best split, or (-1, 0.0, 0.0) if no split reduces the SSE.
    """
    raise NotImplementedError  # TODO


def build_tree(X, y, max_depth: int, min_leaf: int = 1, max_features=None, rng=None) -> Tree:
    """Grow a CART regression tree depth-first (create a node, then its left subtree, then its right). Each
    node's value is the mean of its targets. Stop at max_depth, when fewer than 2 * min_leaf samples remain,
    or when the best split's gain is at most 1e-12. If max_features is set, each node considers
    rng.choice(d, max_features, replace=False) features; otherwise all of them.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: bagging and random forests
# ---------------------------------------------------------------------------


def random_forest(X, y, n_trees: int, max_features, rng: np.random.Generator, max_depth: int = 50, min_leaf: int = 1):
    """Fit n_trees trees with build_tree, each on the bootstrap sample idx = rng.integers(0, n, n) and with
    max_features passed through. Also accumulate out-of-bag predictions: each point's OOB prediction is the
    average over the trees whose bootstrap sample did not contain it (nan if there are none).
    Returns (trees, oob_predictions).
    """
    raise NotImplementedError  # TODO


def predict_forest(trees, X):
    """Average of the trees' predictions."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: gradient boosting with histograms (XGBoost / LightGBM style)
# ---------------------------------------------------------------------------


def make_bins(X: np.ndarray, n_bins: int):
    """For each feature, bin edges at the quantiles np.linspace(0, 1, n_bins + 1)[1:-1] of that column,
    with duplicates removed (np.unique). Returns a list of arrays.
    """
    raise NotImplementedError  # TODO


def apply_bins(X: np.ndarray, edges) -> np.ndarray:
    """Bin index of every entry: np.searchsorted(edges_j, X[:, j], side='left') for each column j, as int64."""
    raise NotImplementedError  # TODO


def leaf_weight(G: float, H: float, lam: float) -> float:
    """The optimal leaf value -G / (H + lam) for a second-order Taylor model of the loss."""
    raise NotImplementedError  # TODO


def best_split_hist(Xb, g, h, n_bins: int, lam: float, gamma: float, min_child_weight: float):
    """The best split on binned data by XGBoost's gain
    (1/2) [G_L^2/(H_L + lam) + G_R^2/(H_R + lam) - G^2/(H + lam)] - gamma,
    where G, H are sums of g and h. Build per-feature histograms of g and h with np.bincount (minlength
    n_bins); a split at bin t sends bins <= t left. Disallow splits with H_L or H_R below min_child_weight.
    Return (feature, t, gain) for the largest gain if it is positive, else (-1, 0, 0.0).
    """
    raise NotImplementedError  # TODO


def grow_tree_hist(Xb, g, h, n_bins: int, max_leaves: int, max_depth: int, lam: float = 1.0, gamma: float = 0.0,
                   min_child_weight: float = 1.0, policy: str = "depthwise") -> Tree:
    """Grow a tree on binned data. Each new node gets value leaf_weight(G, H, lam) and, if its depth is below
    max_depth and best_split_hist finds a split, goes into a priority queue of open leaves: keyed by -gain
    for policy "leafwise", by depth for "depthwise", with ties broken by creation order. Repeatedly pop a leaf,
    split it (left child created before right), until the tree has max_leaves leaves or the queue is empty.
    """
    raise NotImplementedError  # TODO


def loss_grad_hess(loss: str, y: np.ndarray, F: np.ndarray):
    """Per-example gradient and Hessian with respect to the raw prediction F.
    "squared": loss (1/2)(F - y)^2, so g = F - y, h = 1.
    "logistic": loss log(1 + e^F) - y F for y in {0, 1}, so g = p - y, h = p (1 - p) with p = sigmoid(F).
    """
    raise NotImplementedError  # TODO


def gbm_fit(X, y, loss: str, n_rounds: int, lr: float, n_bins: int = 64, max_leaves: int = 31, max_depth: int = 6,
            lam: float = 1.0, gamma: float = 0.0, min_child_weight: float = 1.0, policy: str = "depthwise"):
    """Second-order gradient boosting. Bin X once (make_bins, apply_bins). Start from F0 = mean(y) for squared
    loss or the log-odds of mean(y) (clipped to [1e-6, 1 - 1e-6]) for logistic. Each round: compute g, h at
    the current F, grow a tree with grow_tree_hist (passing all the tree options), and add lr times its
    predictions on the binned training data to F. Return {"F0": F0, "lr": lr, "edges": edges, "trees": trees}.
    """
    raise NotImplementedError  # TODO


def gbm_staged_predict(model, X):
    """Raw predictions after each boosting round for new data X (bin it with the model's edges): an array of
    shape (n_rounds, len(X)).
    """
    raise NotImplementedError  # TODO

