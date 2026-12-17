import math

import numpy as np
import pytest
from scipy import stats

import mc


def normal_sampler(mu=0.0, sigma=1.0):
    return lambda n, rng: mu + sigma * rng.standard_normal(n)


def bernoulli_sampler(p):
    return lambda n, rng: (rng.uniform(size=n) < p).astype(float)


# --- Part 1 --------------------------------------------------------------------


def test_simulate_estimator():
    est = mc.simulate_estimator(np.mean, normal_sampler(), 10, 500, np.random.default_rng(0))
    assert est.shape == (500,)
    again = mc.simulate_estimator(np.mean, normal_sampler(), 10, 500, np.random.default_rng(0))
    np.testing.assert_array_equal(est, again)
    assert est.std() == pytest.approx(1 / math.sqrt(10), rel=0.1)


def test_bias_variance_mse_identity():
    est = np.array([1.0, 2.0, 4.0])
    bias, var, mse = mc.bias_variance_mse(est, 2.0)
    assert bias == pytest.approx(1 / 3)
    assert var == pytest.approx(np.var(est))
    assert mse == pytest.approx(np.mean((est - 2.0) ** 2))


def test_variance_mle_bias():
    rng = np.random.default_rng(1)
    est = mc.simulate_estimator(lambda x: x.var(), normal_sampler(sigma=2.0), 5, 40_000, rng)
    bias, _, _ = mc.bias_variance_mse(est, 4.0)
    assert bias == pytest.approx(-4.0 / 5, abs=0.06)  # E = (n-1)/n sigma^2


def test_shrinkage_can_beat_unbiased():
    # For normal data, dividing the sum of squares by n + 1 has lower MSE than dividing by n - 1.
    rng = np.random.default_rng(2)
    unbiased = mc.simulate_estimator(lambda x: x.var(ddof=1), normal_sampler(), 5, 40_000, rng)
    shrunk = mc.simulate_estimator(lambda x: ((x - x.mean()) ** 2).sum() / 6, normal_sampler(), 5, 40_000, rng)
    assert mc.bias_variance_mse(shrunk, 1.0)[2] < mc.bias_variance_mse(unbiased, 1.0)[2]


def test_fisher_information_bernoulli_and_normal():
    p = 0.2
    score = lambda x: x / p - (1 - x) / (1 - p)  # noqa: E731
    est = mc.fisher_information_mc(score, bernoulli_sampler(p), 400_000, np.random.default_rng(3))
    assert est == pytest.approx(1 / (p * (1 - p)), rel=0.02)
    est = mc.fisher_information_mc(lambda x: (x - 1.0) / 4.0, normal_sampler(1.0, 2.0), 400_000, np.random.default_rng(4))
    assert est == pytest.approx(1 / 4, rel=0.02)


# --- Part 2 --------------------------------------------------------------------


def test_bound_formulas():
    assert mc.hoeffding_bound(1000, 0.05) == pytest.approx(2 * math.exp(-5))
    assert mc.hoeffding_bound(10, 0.01) == 1.0
    assert mc.hoeffding_bound(400, 0.1, a=-1, b=1) == pytest.approx(2 * math.exp(-2))
    assert mc.chebyshev_bound(1000, 0.05, 0.25) == pytest.approx(0.1)
    assert mc.bernstein_bound(1000, 0.01, 0.0099, 1.0) == pytest.approx(2 * math.exp(-0.1 / (0.0198 + 0.02 / 3)))


def test_hoeffding_samples():
    n = mc.hoeffding_samples(0.01, 0.05)
    assert n == 18445
    assert mc.hoeffding_bound(n, 0.01) <= 0.05 < mc.hoeffding_bound(n - 1, 0.01)


def test_bounds_hold_empirically():
    rng = np.random.default_rng(5)
    emp = mc.empirical_tail(bernoulli_sampler(0.5), 0.5, 200, 0.07, 20_000, rng)
    assert emp <= mc.hoeffding_bound(200, 0.07)
    assert emp <= mc.chebyshev_bound(200, 0.07, 0.25)
    assert emp > 0  # the event is rare but not impossible at this size


def test_bernstein_beats_hoeffding_for_low_variance():
    p, n, eps = 0.01, 1000, 0.01
    emp = mc.empirical_tail(bernoulli_sampler(p), p, n, eps, 20_000, np.random.default_rng(6))
    bern = mc.bernstein_bound(n, eps, p * (1 - p), 1.0)
    assert emp <= bern < 0.1 < mc.hoeffding_bound(n, eps)


# --- Part 3 --------------------------------------------------------------------


def test_mc_estimate():
    est, se = mc.mc_estimate(lambda x: x**2, normal_sampler(), 100_000, np.random.default_rng(7))
    assert se == pytest.approx(math.sqrt(2 / 100_000), rel=0.05)
    assert abs(est - 1) < 4 * se


def test_importance_sampling_rare_event():
    f = lambda x: (x > 4).astype(float)  # noqa: E731
    true = stats.norm.sf(4)
    rng = np.random.default_rng(8)
    naive, naive_se = mc.mc_estimate(f, normal_sampler(), 100_000, rng)
    est, se = mc.importance_estimate(
        f, stats.norm.logpdf, lambda x: stats.norm.logpdf(x, 4), normal_sampler(4.0), 100_000, rng
    )
    assert abs(est - true) < 4 * se
    assert se < true / 50 and se < naive_se / 20


def test_importance_sampling_unbiased_for_bad_proposal():
    # A wider proposal is wasteful but still correct.
    rng = np.random.default_rng(9)
    est, se = mc.importance_estimate(
        lambda x: x**2, stats.norm.logpdf, lambda x: stats.norm.logpdf(x, 0, 3), normal_sampler(0, 3), 200_000, rng
    )
    assert abs(est - 1.0) < 4 * se


def test_self_normalized():
    rng = np.random.default_rng(10)
    log_p_tilde = lambda x: -0.5 * (x - 1.0) ** 2 + 1234.5  # N(1, 1) up to a huge constant  # noqa: E731
    est = mc.self_normalized_estimate(lambda x: x**2, log_p_tilde, lambda x: stats.norm.logpdf(x, 0, 2), normal_sampler(0, 2), 200_000, rng)
    assert est == pytest.approx(2.0, abs=0.03)  # E[x^2] = 1 + 1


def test_effective_sample_size():
    assert mc.effective_sample_size(np.zeros(100)) == pytest.approx(100)
    assert mc.effective_sample_size(np.array([0.0, -50.0, -50.0])) == pytest.approx(1.0, abs=1e-9)
    assert mc.effective_sample_size(np.array([1000.0, 1000.0])) == pytest.approx(2.0)  # no overflow
    logw = np.random.default_rng(11).normal(size=50)
    assert mc.effective_sample_size(logw) == pytest.approx(mc.effective_sample_size(logw + 7.0))


# --- Part 4 --------------------------------------------------------------------


def test_score_function_unbiased_and_noisy():
    rng = np.random.default_rng(12)
    g = mc.score_function_grad(lambda x: x**2, 1.0, 400_000, rng)
    assert g.shape == (400_000,)
    assert g.mean() == pytest.approx(2.0, abs=0.04)
    assert g.var() == pytest.approx(30.0, rel=0.05)


def test_baseline_reduces_variance_without_bias():
    rng = np.random.default_rng(13)
    g = mc.score_function_grad(lambda x: x**2, 1.0, 400_000, rng, baseline=2.0)
    assert g.mean() == pytest.approx(2.0, abs=0.04)
    assert g.var() == pytest.approx(18.0, rel=0.05)
    g_bad = mc.score_function_grad(lambda x: x**2, 1.0, 400_000, rng, baseline=-10.0)
    assert g_bad.mean() == pytest.approx(2.0, abs=0.1)  # any constant baseline is unbiased
    assert g_bad.var() > 100


def test_reparam_lower_variance():
    g = mc.reparam_grad(lambda x: 2 * x, 1.0, 400_000, np.random.default_rng(14))
    assert g.mean() == pytest.approx(2.0, abs=0.02)
    assert g.var() == pytest.approx(4.0, rel=0.03)


def test_control_variate():
    rng = np.random.default_rng(15)
    u = rng.uniform(size=2000)
    est, beta = mc.control_variate(np.exp(u), u, 0.5)
    assert abs(est - (math.e - 1)) < 0.002  # plain MC's standard error here is about 0.011
    c = np.cov(np.exp(u), u)
    assert beta == pytest.approx(c[0, 1] / c[1, 1])
