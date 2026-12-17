"""Lab 02.06: probabilistic reasoning.

Part 1: Bayesian networks - factor operations, exact inference by variable elimination, d-separation,
        and approximate inference by rejection sampling and likelihood weighting.
Part 2: hidden Markov models - the scaled forward and backward algorithms, smoothing, Viterbi, and
        Baum-Welch (EM) parameter learning.
Part 3: filtering in continuous state spaces - the Kalman filter and a bootstrap particle filter.

Discrete variables take values 0..k-1. An HMM has initial distribution pi (K,), transition matrix A (K, K)
with A[i, j] = P(X_t = j | X_{t-1} = i), and emission matrix B (K, M) with B[i, o] = P(o | X = i).

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/02.06-probreason
"""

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
    """Pointwise product of two factors. The result's variables are f's followed by g's variables not in f;
    use _expand to broadcast both tables to them.
    """
    raise NotImplementedError  # TODO


def sum_out(f: Factor, var) -> Factor:
    """Marginalize `var` out of f."""
    raise NotImplementedError  # TODO


def reduce(f: Factor, evidence: dict) -> Factor:
    """Condition on evidence (a dict var -> value): keep only the entries consistent with it and drop those
    variables. Variables not in f are ignored.
    """
    raise NotImplementedError  # TODO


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
    """P(query | evidence) as a normalized array. Reduce every CPT factor by the evidence; then for each
    hidden variable (not the query, not evidence) in `order` (default: network order), multiply together
    all factors that mention it, record the product's size in stats["max_factor"] (the maximum over
    steps), and replace those factors by the product with the variable summed out. Finally multiply what is
    left and normalize.
    """
    raise NotImplementedError  # TODO


def d_separated(net: BayesNet, x, y, z) -> bool:
    """Whether x and y are d-separated given the set z. Use the reachability algorithm: compute the ancestors
    of z (including z); then search over (node, direction) pairs from (x, "up"), where "up" means the trail
    arrived from a child and "down" from a parent:
      (v, up), v not in z:  go to every parent (up) and every child (down);
      (v, down):            if v not in z, go to every child (down); if v is in z or an ancestor of z,
                            go to every parent (up) (an active v-structure).
    x and y are d-separated iff y (not in z) is never reached.
    """
    raise NotImplementedError  # TODO


def prior_sample(net: BayesNet, rng: np.random.Generator) -> dict:
    """One joint sample, drawing each node in network order from its CPT row given its sampled parents
    (rng.choice(k, p=row)).
    """
    raise NotImplementedError  # TODO


def rejection_sampling(net, query, evidence, n, rng):
    """Draw n prior samples, keep those that agree with the evidence, and return (normalized counts of the
    query's values among the kept samples, number kept). Return the zero vector if none are kept.
    """
    raise NotImplementedError  # TODO


def likelihood_weighting(net, query, evidence, n, rng):
    """Draw n samples in network order, fixing evidence variables to their values and multiplying the weight
    by their CPT probability, sampling the rest. Return (weighted, normalized histogram of the query's
    values, effective sample size (sum w)^2 / sum w^2).
    """
    raise NotImplementedError  # TODO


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
    """Scaled forward algorithm. alpha[t] is the filtered distribution P(X_t | o_1..o_t); c[t] is the
    normalizer at step t, P(o_t | o_1..o_{t-1}), so that log P(o_1..o_T) = sum(log c). Start from
    pi * B[:, o_1]; then alpha[t] is proportional to (alpha[t-1] @ A) * B[:, o_t].
    """
    raise NotImplementedError  # TODO


def backward(A, B, obs, c):
    """Scaled backward messages: beta[T-1] = 1 and beta[t] = A @ (B[:, o_{t+1}] * beta[t+1]) / c[t+1]."""
    raise NotImplementedError  # TODO


def smooth(pi, A, B, obs):
    """Posterior marginals P(X_t | o_1..o_T): alpha * beta, each row normalized."""
    raise NotImplementedError  # TODO


def viterbi(pi, A, B, obs) -> np.ndarray:
    """The most likely state sequence, by dynamic programming over log probabilities with back-pointers."""
    raise NotImplementedError  # TODO


def baum_welch(obs, pi, A, B, iters: int):
    """Run `iters` EM iterations from (pi, A, B) on a single sequence. Each iteration: run forward and backward,
    append the current log-likelihood to the history, compute gamma (posterior marginals) and xi[t, i, j]
    = P(X_t = i, X_{t+1} = j | obs) = alpha[t, i] A[i, j] B[j, o_{t+1}] beta[t+1, j] / c[t+1], then set
    pi = gamma[0], A[i, j] = sum_t xi[t, i, j] / sum_t,j xi[t, i, j], B[i, o] = expected count of
    (state i, symbol o) / expected count of state i. Return (pi, A, B, history). Do not modify the inputs.
    """
    raise NotImplementedError  # TODO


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
    """Kalman filter for x_t = F x_{t-1} + w (w ~ N(0, Q)), z_t = H x_t + v (v ~ N(0, R)), starting from the
    prior N(m0, P0) on x_0. For each z: predict m = F m, P = F P F^T + Q; then S = H P H^T + R,
    K = P H^T S^-1, m = m + K (z - H m), P = (I - K H) P. Return arrays of the updated means and covariances.
    """
    raise NotImplementedError  # TODO


def systematic_resample(weights, rng: np.random.Generator) -> np.ndarray:
    """Systematic resampling: one uniform u = rng.random(), positions (u + i) / n for i = 0..n-1, and for each
    position the first index whose cumulative weight reaches it (np.searchsorted on np.cumsum(weights)),
    clipped to n - 1. Returns n indices.
    """
    raise NotImplementedError  # TODO


def particle_filter(zs, F, H, Q, R, m0, P0, n: int, rng: np.random.Generator):
    """Bootstrap particle filter with n particles drawn from N(m0, P0) (rng.multivariate_normal(m0, P0, size=n)).
    For each z: move every particle through the dynamics with fresh process noise (one
    rng.multivariate_normal(zeros, Q, size=n) call), weight it by the Gaussian likelihood of z (compute log
    weights and subtract the max before exponentiating), normalize, record the weighted mean and the
    effective sample size 1 / sum w^2, then resample with systematic_resample. Return (means, ess).
    """
    raise NotImplementedError  # TODO

