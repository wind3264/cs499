from itertools import permutations

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import mixtures as M


def matched_accuracy(pred, true, k):
    return max(np.mean(np.array(p)[pred] == true) for p in permutations(range(k)))


# --- Part 1 --------------------------------------------------------------------


def test_lloyd_basics():
    X, _ = M.grid_blobs(5, 40, np.random.default_rng(0))
    C, labels, hist = M.lloyd(X, M.random_init(X, 25, np.random.default_rng(1)))
    assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:]))  # inertia never increases
    assert np.isclose(hist[-1], M.sq_dists(X, C)[np.arange(len(X)), labels].sum())
    for k in range(25):
        if (labels == k).any():
            assert np.allclose(C[k], X[labels == k].mean(0))
    assert np.array_equal(labels, M.sq_dists(X, C).argmin(1))  # a fixed point


def test_kmeans_pp_beats_random():
    X, _ = M.grid_blobs(5, 40, np.random.default_rng(0))
    seed_cost = lambda init: np.median([M.sq_dists(X, init(X, 25, np.random.default_rng(s))).min(1).sum() for s in range(20)])
    final = lambda init: np.median([M.lloyd(X, init(X, 25, np.random.default_rng(s)))[2][-1] for s in range(50)])
    assert seed_cost(M.kmeans_pp_init) < 0.6 * seed_cost(M.random_init)
    assert final(M.kmeans_pp_init) < 0.85 * final(M.random_init)
    C = M.kmeans_pp_init(X, 25, np.random.default_rng(0))
    assert len({tuple(c) for c in C}) == 25


# --- Part 2 --------------------------------------------------------------------


def test_log_gaussian_and_e_step():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((20, 2))
    for k in range(3):
        assert np.allclose(M.log_gaussian(X, M.TRUE_MEANS[k], M.TRUE_COVS[k]),
                           multivariate_normal(M.TRUE_MEANS[k], M.TRUE_COVS[k]).logpdf(X))
    r, ll = M.e_step(X, M.TRUE_WEIGHTS, M.TRUE_MEANS, M.TRUE_COVS)
    dens = sum(w * multivariate_normal(m, c).pdf(X) for w, m, c in zip(M.TRUE_WEIGHTS, M.TRUE_MEANS, M.TRUE_COVS))
    assert np.allclose(r.sum(1), 1) and np.isclose(ll, np.log(dens).sum())
    far = np.array([[1e3, 1e3]])  # every density underflows to 0 here; logs must not
    r_far, ll_far = M.e_step(far, M.TRUE_WEIGHTS, M.TRUE_MEANS, M.TRUE_COVS)
    assert np.all(np.isfinite(r_far)) and np.isfinite(ll_far)


def test_m_step_is_weighted_mle():
    X, z = M.sample_gmm(600, np.random.default_rng(3))
    w, mu, S = M.m_step(X, np.eye(3)[z], reg=0.0)
    for k in range(3):
        Xk = X[z == k]
        assert np.isclose(w[k], len(Xk) / len(X)) and np.allclose(mu[k], Xk.mean(0))
        assert np.allclose(S[k], np.cov(Xk.T, bias=True))


def test_em_recovers_mixture():
    X, z = M.sample_gmm(1500, np.random.default_rng(1))
    w, mu, S, r, hist = M.em_gmm(X, 3, np.random.default_rng(2))
    assert all(b >= a - 1e-6 for a, b in zip(hist, hist[1:]))  # EM never decreases the likelihood
    _, ll_true = M.e_step(X, M.TRUE_WEIGHTS, M.TRUE_MEANS, M.TRUE_COVS)
    assert hist[-1] >= ll_true  # the MLE fits the sample at least as well as the truth
    for m in M.TRUE_MEANS:
        assert np.min(np.linalg.norm(mu - m, axis=1)) < 0.2
    em_acc = matched_accuracy(r.argmax(1), z, 3)
    km_acc = matched_accuracy(M.lloyd(X, M.kmeans_pp_init(X, 3, np.random.default_rng(2)))[1], z, 3)
    assert em_acc > 0.95 and em_acc > km_acc + 0.05  # covariances matter for elongated clusters


def test_elbo():
    X, _ = M.sample_gmm(500, np.random.default_rng(4))
    w, mu, S, r, hist = M.em_gmm(X, 3, np.random.default_rng(5), n_iter=3)
    post, ll = M.e_step(X, w, mu, S)
    assert np.isclose(M.elbo(X, post, w, mu, S), ll)  # tight at the posterior
    q = np.random.default_rng(6).dirichlet(np.ones(3), len(X))
    assert M.elbo(X, q, w, mu, S) < ll
    hard = np.eye(3)[post.argmax(1)]
    assert M.elbo(X, hard, w, mu, S) <= ll


# --- Part 3 --------------------------------------------------------------------


def test_bic_selects_three():
    X, _ = M.sample_gmm(1500, np.random.default_rng(1))
    assert M.n_params(3, 2) == 17
    scores = {k: M.bic(max(M.em_gmm(X, k, np.random.default_rng(s))[4][-1] for s in range(2)), k, 2, len(X))
              for k in range(1, 6)}
    assert min(scores, key=scores.get) == 3


def test_likelihood_is_unbounded():
    X, _ = M.sample_gmm(50, np.random.default_rng(1))
    lls = [M.em_gmm(X, 10, np.random.default_rng(3), n_iter=2000, reg=reg)[4][-1] for reg in (1e-2, 1e-6, 1e-10)]
    assert lls[0] < lls[1] < lls[2] and lls[2] - lls[0] > 40  # collapsing components: no maximum exists
