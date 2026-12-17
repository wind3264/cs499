"""Reference solution for lab 02.06."""

from __future__ import annotations

import itertools
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: Bayesian networks
# ---------------------------------------------------------------------------


class Factor:
    """A function of discrete variables, stored as an array with one axis per variable, in the order of
    `vars`. (Given.)"""

    def __init__(self, vars, table):
        self.vars = tuple(vars)
        self.table = np.asarray(table, dtype=float)
        assert self.table.ndim == len(self.vars)

    def __repr__(self):
        return f"Factor({self.vars}, shape={self.table.shape})"


def _expand(f: Factor, all_vars) -> np.ndarray:
    """f's table transposed and reshaped to broadcast against the variables all_vars."""
    order = [f.vars.index(v) for v in all_vars if v in f.vars]
    t = np.transpose(f.table, order)
    shape = [f.table.shape[f.vars.index(v)] if v in f.vars else 1 for v in all_vars]
    return t.reshape(shape)


def multiply(f: Factor, g: Factor) -> Factor:
    all_vars = f.vars + tuple(v for v in g.vars if v not in f.vars)
    return Factor(all_vars, _expand(f, all_vars) * _expand(g, all_vars))


def sum_out(f: Factor, var) -> Factor:
    i = f.vars.index(var)
    return Factor(f.vars[:i] + f.vars[i + 1:], f.table.sum(axis=i))


def reduce(f: Factor, evidence: dict) -> Factor:
    idx = tuple(evidence[v] if v in evidence else slice(None) for v in f.vars)
    return Factor(tuple(v for v in f.vars if v not in evidence), f.table[idx])


class BayesNet:
    """nodes: dict name -> (list of parent names, CPT array of shape (*parent cardinalities, cardinality)),
    with CPT[..., x] = P(node = x | parents). Insertion order must be topological. (Given.)"""

    def __init__(self, nodes: dict):
        self.nodes = nodes
        self.card = {v: cpt.shape[-1] for v, (_, cpt) in nodes.items()}

    def factors(self):
        return [Factor(tuple(ps) + (v,), cpt) for v, (ps, cpt) in self.nodes.items()]

    def parents(self, v):
        return self.nodes[v][0]


def joint_query(net: BayesNet, query, evidence: dict) -> np.ndarray:
    """P(query | evidence) by building the full joint (exponential; for checking)."""
    f = net.factors()[0]
    for g in net.factors()[1:]:
        f = multiply(f, g)
    f = reduce(f, evidence)
    for v in f.vars:
        if v != query:
            f = sum_out(f, v)
    return f.table / f.table.sum()


def variable_elimination(net: BayesNet, query, evidence: dict, order=None, stats=None):
    """P(query | evidence). Eliminates hidden variables in `order` (default: network order).
    stats["max_factor"] records the largest intermediate factor size (number of entries)."""
    if stats is None:
        stats = {}
    stats["max_factor"] = 0
    factors = [reduce(f, evidence) for f in net.factors()]
    hidden = [v for v in (order or list(net.nodes)) if v != query and v not in evidence]
    for v in hidden:
        involved = [f for f in factors if v in f.vars]
        if not involved:
            continue
        factors = [f for f in factors if v not in f.vars]
        prod = involved[0]
        for g in involved[1:]:
            prod = multiply(prod, g)
        stats["max_factor"] = max(stats["max_factor"], prod.table.size)
        factors.append(sum_out(prod, v))
    result = factors[0]
    for g in factors[1:]:
        result = multiply(result, g)
    assert result.vars == (query,)
    return result.table / result.table.sum()


def d_separated(net: BayesNet, x, y, z) -> bool:
    """Whether x and y are d-separated given the set z (reachability / "Bayes ball")."""
    z = set(z)
    children = {v: [] for v in net.nodes}
    for v in net.nodes:
        for p in net.parents(v):
            children[p].append(v)
    # Ancestors of z (including z): a v-structure is active iff its middle node is in this set.
    anc, stack = set(), list(z)
    while stack:
        v = stack.pop()
        if v not in anc:
            anc.add(v)
            stack.extend(net.parents(v))
    # Traverse (node, direction): "up" means we arrived from a child, "down" from a parent.
    visited, q = set(), deque([(x, "up")])
    while q:
        v, d = q.popleft()
        if (v, d) in visited:
            continue
        visited.add((v, d))
        if v not in z and v == y:
            return False
        if d == "up" and v not in z:
            q.extend((p, "up") for p in net.parents(v))
            q.extend((c, "down") for c in children[v])
        elif d == "down":
            if v not in z:
                q.extend((c, "down") for c in children[v])
            if v in anc:
                q.extend((p, "up") for p in net.parents(v))
    return True


def prior_sample(net: BayesNet, rng: np.random.Generator) -> dict:
    s = {}
    for v, (ps, cpt) in net.nodes.items():
        p = cpt[tuple(s[u] for u in ps)]
        s[v] = int(rng.choice(len(p), p=p))
    return s


def rejection_sampling(net, query, evidence, n, rng):
    """Returns (estimate of P(query | evidence), number of samples kept)."""
    counts = np.zeros(net.card[query])
    for _ in range(n):
        s = prior_sample(net, rng)
        if all(s[v] == val for v, val in evidence.items()):
            counts[s[query]] += 1
    kept = int(counts.sum())
    return (counts / kept if kept else counts), kept


def likelihood_weighting(net, query, evidence, n, rng):
    """Returns (estimate of P(query | evidence), effective sample size (sum w)^2 / sum w^2)."""
    weights = np.zeros(n)
    values = np.zeros(n, dtype=np.int64)
    for i in range(n):
        s, w = {}, 1.0
        for v, (ps, cpt) in net.nodes.items():
            p = cpt[tuple(s[u] for u in ps)]
            if v in evidence:
                s[v] = evidence[v]
                w *= p[evidence[v]]
            else:
                s[v] = int(rng.choice(len(p), p=p))
        weights[i], values[i] = w, s[query]
    est = np.bincount(values, weights=weights, minlength=net.card[query])
    return est / est.sum(), weights.sum() ** 2 / (weights**2).sum()


# ---------------------------------------------------------------------------
# Part 2: hidden Markov models
# ---------------------------------------------------------------------------


def sample_hmm(pi, A, B, T: int, rng: np.random.Generator):
    """Returns (states, observations), each of length T. (Given.)"""
    states = np.empty(T, dtype=np.int64)
    obs = np.empty(T, dtype=np.int64)
    states[0] = rng.choice(len(pi), p=pi)
    for t in range(T):
        if t > 0:
            states[t] = rng.choice(A.shape[1], p=A[states[t - 1]])
        obs[t] = rng.choice(B.shape[1], p=B[states[t]])
    return states, obs


def forward(pi, A, B, obs):
    """Scaled forward algorithm. Returns (alpha, c): alpha[t] = P(X_t | o_1..o_t) (each row sums to 1)
    and c[t] = P(o_t | o_1..o_{t-1}), so log P(o_1..o_T) = sum(log c)."""
    T, K = len(obs), len(pi)
    alpha = np.empty((T, K))
    c = np.empty(T)
    a = pi * B[:, obs[0]]
    for t in range(T):
        if t > 0:
            a = (alpha[t - 1] @ A) * B[:, obs[t]]
        c[t] = a.sum()
        alpha[t] = a / c[t]
    return alpha, c


def backward(A, B, obs, c):
    """Scaled backward messages, using the forward scaling factors c."""
    T, K = len(obs), A.shape[0]
    beta = np.empty((T, K))
    beta[-1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, obs[t + 1]] * beta[t + 1]) / c[t + 1]
    return beta


def smooth(pi, A, B, obs):
    """Posterior marginals gamma[t] = P(X_t | o_1..o_T)."""
    alpha, c = forward(pi, A, B, obs)
    beta = backward(A, B, obs, c)
    g = alpha * beta
    return g / g.sum(axis=1, keepdims=True)


def viterbi(pi, A, B, obs) -> np.ndarray:
    """Most likely state sequence, computed in log space."""
    T, K = len(obs), len(pi)
    with np.errstate(divide="ignore"):
        lA, lB, lpi = np.log(A), np.log(B), np.log(pi)
    delta = lpi + lB[:, obs[0]]
    back = np.zeros((T, K), dtype=np.int64)
    for t in range(1, T):
        scores = delta[:, None] + lA
        back[t] = np.argmax(scores, axis=0)
        delta = scores[back[t], np.arange(K)] + lB[:, obs[t]]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(np.argmax(delta))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def baum_welch(obs, pi, A, B, iters: int):
    """EM for HMM parameters from one observation sequence, starting at (pi, A, B).
    Returns (pi, A, B, list of log-likelihoods before each update)."""
    pi, A, B = pi.copy(), A.copy(), B.copy()
    M = B.shape[1]
    onehot = np.eye(M)[obs]
    history = []
    for _ in range(iters):
        alpha, c = forward(pi, A, B, obs)
        beta = backward(A, B, obs, c)
        history.append(float(np.log(c).sum()))
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = alpha[:-1, :, None] * A[None] * (B[:, obs[1:]].T * beta[1:])[:, None, :] / c[1:, None, None]
        pi = gamma[0]
        A = xi.sum(axis=0) / xi.sum(axis=(0, 2))[:, None]
        B = gamma.T @ onehot / gamma.sum(axis=0)[:, None]
    return pi, A, B, history


# ---------------------------------------------------------------------------
# Part 3: Kalman and particle filters
# ---------------------------------------------------------------------------


def simulate_lgssm(F, H, Q, R, x0, T: int, rng: np.random.Generator):
    """Linear-Gaussian state-space model x_t = F x_{t-1} + w, z_t = H x_t + v. Returns (xs, zs). (Given.)"""
    xs, zs = [], []
    x = np.asarray(x0, dtype=float)
    for _ in range(T):
        x = F @ x + rng.multivariate_normal(np.zeros(len(x)), Q)
        xs.append(x)
        zs.append(H @ x + rng.multivariate_normal(np.zeros(H.shape[0]), R))
    return np.array(xs), np.array(zs)


def kalman_filter(zs, F, H, Q, R, m0, P0):
    """Returns (means, covariances) of p(x_t | z_1..z_t) for each t, starting from the prior N(m0, P0)
    on x_0 (before the first transition)."""
    m, P = np.asarray(m0, dtype=float), np.asarray(P0, dtype=float)
    means, covs = [], []
    for z in zs:
        m, P = F @ m, F @ P @ F.T + Q  # predict
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        m = m + K @ (z - H @ m)  # update
        P = (np.eye(len(m)) - K @ H) @ P
        means.append(m)
        covs.append(P)
    return np.array(means), np.array(covs)


def systematic_resample(weights, rng: np.random.Generator) -> np.ndarray:
    n = len(weights)
    positions = (rng.random() + np.arange(n)) / n
    return np.minimum(np.searchsorted(np.cumsum(weights), positions), n - 1)


def particle_filter(zs, F, H, Q, R, m0, P0, n: int, rng: np.random.Generator):
    """Bootstrap particle filter. Returns (means, effective sample sizes before resampling)."""
    parts = rng.multivariate_normal(m0, P0, size=n)
    Rinv = np.linalg.inv(R)
    means, ess = [], []
    for z in zs:
        parts = parts @ F.T + rng.multivariate_normal(np.zeros(len(m0)), Q, size=n)
        resid = z - parts @ H.T
        logw = -0.5 * np.einsum("ni,ij,nj->n", resid, Rinv, resid)
        w = np.exp(logw - logw.max())
        w /= w.sum()
        means.append(w @ parts)
        ess.append(1.0 / np.sum(w**2))
        parts = parts[systematic_resample(w, rng)]
    return np.array(means), np.array(ess)
