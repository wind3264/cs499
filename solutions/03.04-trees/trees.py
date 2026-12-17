"""Reference solution for lab 03.04."""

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
    """Route every row of X to its leaf, all rows at once, and return the leaf values."""
    node = np.zeros(len(X), dtype=np.int64)
    while True:
        f = tree.feature[node]
        internal = f >= 0
        if not internal.any():
            return tree.value[node]
        idx = np.flatnonzero(internal)
        go_left = X[idx, f[idx]] <= tree.threshold[node[idx]]
        node[idx] = np.where(go_left, tree.left[node[idx]], tree.right[node[idx]])


# ---------------------------------------------------------------------------
# Part 1: CART regression trees
# ---------------------------------------------------------------------------


def gini(p: np.ndarray) -> float:
    """Gini impurity of a class-probability vector."""
    return float(1 - np.sum(p**2))


def entropy(p: np.ndarray) -> float:
    """Entropy in bits, with 0 log 0 = 0."""
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def best_split_exact(X: np.ndarray, y: np.ndarray, features, min_leaf: int):
    """The split (feature, threshold, decrease in sum of squared errors) that most reduces the SSE,
    over the given features, with at least min_leaf samples on each side. Thresholds are midpoints
    between consecutive distinct sorted values. Returns (-1, 0.0, 0.0) if no valid split exists."""
    n = len(y)
    best = (-1, 0.0, 0.0)
    total, total_sq = y.sum(), (y**2).sum()
    base = total_sq - total**2 / n
    for j in features:
        order = np.argsort(X[:, j], kind="stable")
        xs, ys = X[order, j], y[order]
        csum = np.cumsum(ys)[:-1]
        nl = np.arange(1, n)
        sse = (total_sq - csum**2 / nl - (total - csum) ** 2 / (n - nl))
        valid = (xs[1:] > xs[:-1]) & (nl >= min_leaf) & (n - nl >= min_leaf)
        if not valid.any():
            continue
        sse = np.where(valid, sse, np.inf)
        k = int(np.argmin(sse))
        gain = base - sse[k]
        if gain > best[2]:
            best = (int(j), float((xs[k] + xs[k + 1]) / 2), float(gain))
    return best


def build_tree(X, y, max_depth: int, min_leaf: int = 1, max_features=None, rng=None) -> Tree:
    """CART regression tree grown depth-first. At each node, consider max_features features drawn without
    replacement by rng (all features if None); split when the best split reduces the SSE."""
    tree = Tree()
    d = X.shape[1]

    def grow(idx, depth):
        node = tree.add_node(float(y[idx].mean()))
        if depth >= max_depth or len(idx) < 2 * min_leaf:
            return node
        feats = range(d) if max_features is None else rng.choice(d, max_features, replace=False)
        j, thr, gain = best_split_exact(X[idx], y[idx], feats, min_leaf)
        if j < 0 or gain <= 1e-12:
            return node
        mask = X[idx, j] <= thr
        tree.feature[node], tree.threshold[node] = j, thr
        tree.left[node] = grow(idx[mask], depth + 1)
        tree.right[node] = grow(idx[~mask], depth + 1)
        return node

    grow(np.arange(len(y)), 0)
    return tree.finalize()


# ---------------------------------------------------------------------------
# Part 2: bagging and random forests
# ---------------------------------------------------------------------------


def random_forest(X, y, n_trees: int, max_features, rng: np.random.Generator, max_depth: int = 50, min_leaf: int = 1):
    """Fit n_trees trees, each on a bootstrap sample (rng.integers(0, n, n)) with per-split feature
    subsampling. Returns (trees, out-of-bag predictions); a point's OOB prediction averages the trees whose
    bootstrap sample missed it (nan if every tree saw it)."""
    n = len(y)
    trees = []
    oob_sum, oob_cnt = np.zeros(n), np.zeros(n)
    for _ in range(n_trees):
        idx = rng.integers(0, n, n)
        t = build_tree(X[idx], y[idx], max_depth, min_leaf, max_features, rng)
        trees.append(t)
        out = np.ones(n, dtype=bool)
        out[idx] = False
        oob_sum[out] += predict_tree(t, X[out])
        oob_cnt[out] += 1
    with np.errstate(invalid="ignore"):
        return trees, oob_sum / oob_cnt


def predict_forest(trees, X):
    return np.mean([predict_tree(t, X) for t in trees], axis=0)


# ---------------------------------------------------------------------------
# Part 3: gradient boosting with histograms (XGBoost / LightGBM style)
# ---------------------------------------------------------------------------


def make_bins(X: np.ndarray, n_bins: int):
    """Per-feature bin edges at the interior quantiles (unique values only). Returns a list of arrays."""
    qs = np.linspace(0, 1, n_bins + 1)[1:-1]
    return [np.unique(np.quantile(X[:, j], qs)) for j in range(X.shape[1])]


def apply_bins(X: np.ndarray, edges) -> np.ndarray:
    """Bin index of every entry: the number of edges strictly below it (np.searchsorted, side='left')."""
    return np.column_stack([np.searchsorted(e, X[:, j], side="left") for j, e in enumerate(edges)]).astype(np.int64)


def leaf_weight(G: float, H: float, lam: float) -> float:
    return -G / (H + lam)


def best_split_hist(Xb, g, h, n_bins: int, lam: float, gamma: float, min_child_weight: float):
    """Best histogram split by XGBoost's gain
    (1/2)[G_L^2/(H_L+lam) + G_R^2/(H_R+lam) - G^2/(H+lam)] - gamma.
    Returns (feature, bin threshold t (left means bin <= t), gain), or (-1, 0, 0.0) if no split has
    positive gain."""
    G, H = g.sum(), h.sum()
    parent = G**2 / (H + lam)
    best = (-1, 0, 0.0)
    for j in range(Xb.shape[1]):
        Gh = np.bincount(Xb[:, j], weights=g, minlength=n_bins)
        Hh = np.bincount(Xb[:, j], weights=h, minlength=n_bins)
        GL, HL = np.cumsum(Gh)[:-1], np.cumsum(Hh)[:-1]
        GR, HR = G - GL, H - HL
        with np.errstate(divide="ignore", invalid="ignore"):  # empty sides when lam = 0; masked next
            gain = 0.5 * (GL**2 / (HL + lam) + GR**2 / (HR + lam) - parent) - gamma
        gain[(HL < min_child_weight) | (HR < min_child_weight)] = -np.inf
        k = int(np.argmax(gain))
        if gain[k] > best[2]:
            best = (j, k, float(gain[k]))
    return best


def grow_tree_hist(Xb, g, h, n_bins: int, max_leaves: int, max_depth: int, lam: float = 1.0, gamma: float = 0.0,
                   min_child_weight: float = 1.0, policy: str = "depthwise") -> Tree:
    """Grow a tree on binned features. Keep a set of open leaves with their best splits. Repeatedly split
    one open leaf whose best split has positive gain: under "leafwise" the one with the largest gain, under
    "depthwise" the shallowest (oldest first). Stop at max_leaves leaves or when no leaf can be split;
    leaves at max_depth are not split. Leaf values are leaf_weight(G, H, lam)."""
    tree = Tree()
    counter = 0
    heap = []

    def open_leaf(idx, depth):
        nonlocal counter
        node = tree.add_node(leaf_weight(g[idx].sum(), h[idx].sum(), lam))
        if depth < max_depth:
            j, t, gain = best_split_hist(Xb[idx], g[idx], h[idx], n_bins, lam, gamma, min_child_weight)
            if j >= 0:
                key = -gain if policy == "leafwise" else depth
                heapq.heappush(heap, (key, counter, node, idx, depth, j, t))
                counter += 1
        return node

    open_leaf(np.arange(len(g)), 0)
    leaves = 1
    while heap and leaves < max_leaves:
        _, _, node, idx, depth, j, t = heapq.heappop(heap)
        mask = Xb[idx, j] <= t
        tree.feature[node], tree.threshold[node] = j, float(t)
        tree.left[node] = open_leaf(idx[mask], depth + 1)
        tree.right[node] = open_leaf(idx[~mask], depth + 1)
        leaves += 1
    return tree.finalize()


def loss_grad_hess(loss: str, y: np.ndarray, F: np.ndarray):
    """Gradient and Hessian of the per-example loss with respect to the raw prediction F.
    "squared": (1/2)(F - y)^2.  "logistic": log(1 + e^F) - y F for y in {0, 1}."""
    if loss == "squared":
        return F - y, np.ones_like(F)
    p = 0.5 * (1 + np.tanh(0.5 * F))
    return p - y, p * (1 - p)


def gbm_fit(X, y, loss: str, n_rounds: int, lr: float, n_bins: int = 64, max_leaves: int = 31, max_depth: int = 6,
            lam: float = 1.0, gamma: float = 0.0, min_child_weight: float = 1.0, policy: str = "depthwise"):
    """Second-order gradient boosting. The initial raw prediction F0 is the mean of y (squared loss) or its
    log-odds (logistic). Each round computes g and h at the current F, grows a tree with grow_tree_hist,
    and adds lr times its predictions. Returns a dict with F0, lr, edges, n_bins, and trees."""
    edges = make_bins(X, n_bins)
    Xb = apply_bins(X, edges)
    if loss == "squared":
        F0 = float(y.mean())
    else:
        p = np.clip(y.mean(), 1e-6, 1 - 1e-6)
        F0 = float(np.log(p / (1 - p)))
    F = np.full(len(y), F0)
    trees = []
    for _ in range(n_rounds):
        g, h = loss_grad_hess(loss, y, F)
        t = grow_tree_hist(Xb, g, h, n_bins, max_leaves, max_depth, lam, gamma, min_child_weight, policy)
        trees.append(t)
        F += lr * predict_tree(t, Xb)
    return {"F0": F0, "lr": lr, "edges": edges, "trees": trees}


def gbm_staged_predict(model, X):
    """Raw predictions after each round: an array of shape (n_rounds, len(X))."""
    Xb = apply_bins(X, model["edges"])
    F = np.full(len(X), model["F0"])
    out = []
    for t in model["trees"]:
        F = F + model["lr"] * predict_tree(t, Xb)
        out.append(F)
    return np.array(out)
