import ast
import inspect
import textwrap

import numpy as np
import pytest
from scipy import optimize, stats

import prob as P

RNG = np.random.default_rng(0)


def random_spd(d, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(d, d))
    return A @ A.T + 0.5 * np.eye(d)


def called_names(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return {
        (n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None))
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
    }


# --- Part 1 --------------------------------------------------------------------


def test_sample_mvn_moments():
    mu = np.array([1.0, -2.0, 0.5])
    Sigma = random_spd(3)
    X = P.sample_mvn(mu, Sigma, 200_000, np.random.default_rng(1))
    assert X.shape == (200_000, 3)
    np.testing.assert_allclose(X.mean(axis=0), mu, atol=0.05)
    np.testing.assert_allclose(np.cov(X.T), Sigma, rtol=0.03, atol=0.03)
    assert "multivariate_normal" not in called_names(P.sample_mvn)


def test_sample_mvn_reproducible():
    mu, Sigma = np.zeros(2), np.eye(2)
    a = P.sample_mvn(mu, Sigma, 5, np.random.default_rng(7))
    b = P.sample_mvn(mu, Sigma, 5, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


def test_mvn_logpdf_matches_scipy():
    mu = RNG.normal(size=4)
    Sigma = random_spd(4, seed=2)
    X = RNG.normal(size=(10, 4))
    np.testing.assert_allclose(P.mvn_logpdf(X, mu, Sigma), stats.multivariate_normal(mu, Sigma).logpdf(X), rtol=1e-10)


def test_mvn_logpdf_ill_conditioned_and_no_inverse():
    # Eigenvalues from 1e-8 to 1: inverting explicitly loses accuracy; Cholesky solves do not.
    Q, _ = np.linalg.qr(RNG.normal(size=(5, 5)))
    Sigma = Q @ np.diag(np.logspace(-8, 0, 5)) @ Q.T
    Sigma = (Sigma + Sigma.T) / 2
    x = Q @ (np.sqrt(np.logspace(-8, 0, 5)) * np.array([0.3, -1.0, 0.5, 2.0, -0.7]))
    expected = -0.5 * (5 * np.log(2 * np.pi) + np.sum(np.log(np.logspace(-8, 0, 5))) + np.sum(np.array([0.3, -1.0, 0.5, 2.0, -0.7]) ** 2))
    assert P.mvn_logpdf(x[None, :], np.zeros(5), Sigma)[0] == pytest.approx(expected, rel=1e-6)
    assert not called_names(P.mvn_logpdf) & {"inv", "pinv", "det", "slogdet"}


def test_condition_gaussian_bivariate():
    mu = np.array([0.0, 1.0])
    Sigma = np.array([[2.0, 0.8], [0.8, 1.0]])
    m, S = P.condition_gaussian(mu, Sigma, np.array([1]), np.array([3.0]))
    # x0 | x1 = 3: mean 0 + 0.8 / 1 * (3 - 1) = 1.6, variance 2 - 0.64 = 1.36.
    np.testing.assert_allclose(m, [1.6])
    np.testing.assert_allclose(S, [[1.36]])


def test_condition_gaussian_against_samples():
    mu = np.array([0.5, -1.0, 2.0, 0.0])
    Sigma = random_spd(4, seed=3)
    m, S = P.condition_gaussian(mu, Sigma, np.array([3, 0]), np.array([0.2, 1.0]))
    assert m.shape == (2,) and S.shape == (2, 2)
    # Check with the regression characterization: free - K obs is independent of obs.
    free, obs = [1, 2], [3, 0]
    K = Sigma[np.ix_(free, obs)] @ np.linalg.inv(Sigma[np.ix_(obs, obs)])
    np.testing.assert_allclose(m, mu[free] + K @ (np.array([0.2, 1.0]) - mu[obs]))
    # Conditioning on everything but one variable: variance is 1 / (precision diagonal).
    m1, S1 = P.condition_gaussian(mu, Sigma, np.array([0, 1, 3]), np.array([0.0, 0.0, 0.0]))
    np.testing.assert_allclose(S1, [[1 / np.linalg.inv(Sigma)[2, 2]]])


# --- Part 2 --------------------------------------------------------------------


def test_fit_gaussian_is_mle():
    X = RNG.normal(size=(50, 3)) @ np.array([[1, 0, 0], [0.5, 1, 0], [0, 0.3, 2.0]])
    mu, Sigma = P.fit_gaussian(X)
    np.testing.assert_allclose(mu, X.mean(axis=0))
    np.testing.assert_allclose(Sigma, np.cov(X.T, bias=True))
    # It maximizes the likelihood: perturbing either parameter lowers it.
    best = P.mvn_logpdf(X, mu, Sigma).sum()
    for _ in range(20):
        E = 0.05 * RNG.normal(size=(3, 3))
        assert P.mvn_logpdf(X, mu + 0.05 * RNG.normal(size=3), Sigma + E @ E.T).sum() < best


def logistic_data(n=300, d=4, seed=0, separable=False):
    rng = np.random.default_rng(seed)
    X = np.column_stack([np.ones(n), rng.normal(size=(n, d - 1))])
    w_true = np.array([-0.5, 2.0, -1.0, 0.5])[:d]
    if separable:
        y = (X @ w_true > 0).astype(float)
    else:
        y = (rng.uniform(size=n) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
    return X, y


def test_logistic_nll_value_and_stability():
    X, y = logistic_data()
    w = RNG.normal(size=4)
    p = 1 / (1 + np.exp(-X @ w))
    ref = -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * 0.3 * w @ w
    assert P.logistic_nll(w, X, y, lam=0.3) == pytest.approx(ref)
    big = P.logistic_nll(np.array([1000.0]), np.array([[1.0], [-1.0]]), np.array([1.0, 1.0]))
    assert big == pytest.approx(1000.0)


def test_newton_matches_scipy():
    X, y = logistic_data()
    w = P.fit_logistic_newton(X, y, lam=0.1)
    ref = optimize.minimize(lambda w: P.logistic_nll(w, X, y, 0.1), np.zeros(4), method="BFGS", options={"gtol": 1e-9}).x
    np.testing.assert_allclose(w, ref, atol=1e-5)


def test_newton_converges_fast():
    X, y = logistic_data(n=2000, seed=1)
    w5 = P.fit_logistic_newton(X, y, iters=6)
    w50 = P.fit_logistic_newton(X, y, iters=50)
    np.testing.assert_allclose(w5, w50, atol=1e-8)  # quadratic convergence: a handful of steps


def test_newton_mle_recovers_truth():
    X, y = logistic_data(n=20000, seed=2)
    w = P.fit_logistic_newton(X, y)
    np.testing.assert_allclose(w, [-0.5, 2.0, -1.0, 0.5], atol=0.08)


def test_separable_needs_regularization():
    X, y = logistic_data(n=100, seed=3, separable=True)
    w_reg = P.fit_logistic_newton(X, y, lam=1.0)
    assert np.all(np.isfinite(w_reg)) and np.linalg.norm(w_reg) < 50
    w_small = P.fit_logistic_newton(X, y, lam=1e-6)
    assert np.linalg.norm(w_small) > 5 * np.linalg.norm(w_reg)  # the MLE runs off to infinity


# --- Part 3 --------------------------------------------------------------------


def test_beta_bernoulli():
    a, b = P.beta_bernoulli_update(1.0, 1.0, np.array([1, 1, 1]))
    assert (a, b) == (4.0, 1.0)
    assert P.beta_bernoulli_predictive(a, b) == pytest.approx(0.8)  # Laplace's rule of succession
    a2, b2 = P.beta_bernoulli_update(*P.beta_bernoulli_update(2.0, 5.0, np.array([0, 1])), np.array([1, 1, 0]))
    assert (a2, b2) == (5.0, 7.0)  # sequential updating = batch updating


def blr_data(n=20, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1, 1, n)
    X = np.column_stack([np.ones(n), x, x**2])
    y = X @ np.array([0.5, -1.0, 2.0]) + 0.1 * rng.normal(size=n)
    return X, y


def test_blr_posterior_mean_is_ridge():
    X, y = blr_data()
    alpha, beta = 2.0, 100.0
    mean, cov = P.blr_posterior(X, y, alpha, beta)
    ridge = np.linalg.solve(X.T @ X + (alpha / beta) * np.eye(3), X.T @ y)
    np.testing.assert_allclose(mean, ridge, rtol=1e-10)
    np.testing.assert_allclose(cov, cov.T)
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_blr_posterior_by_sequential_updates():
    # Updating on the first half, then using that posterior as the prior for the second half,
    # gives the same answer as using all the data at once. Check via the precision matrices.
    X, y = blr_data(n=30, seed=1)
    alpha, beta = 1.0, 50.0
    _, cov_all = P.blr_posterior(X, y, alpha, beta)
    _, cov_half = P.blr_posterior(X[:15], y[:15], alpha, beta)
    np.testing.assert_allclose(np.linalg.inv(cov_all), np.linalg.inv(cov_half) + beta * X[15:].T @ X[15:], rtol=1e-8)


def test_blr_predictive_uncertainty_grows_away_from_data():
    X, y = blr_data(n=40, seed=2)
    beta = 100.0
    mean, cov = P.blr_posterior(X, y, 1.0, beta)
    xs = np.array([0.0, 0.9, 3.0, 10.0])
    m, v = P.blr_predictive(np.column_stack([np.ones(4), xs, xs**2]), mean, cov, beta)
    assert m.shape == (4,) and v.shape == (4,)
    assert np.all(v >= 1 / beta) and v[0] < v[2] < v[3]
    assert v[0] == pytest.approx(1 / beta, rel=0.2)  # near the data, mostly observation noise


def test_blr_log_evidence_matches_integral_identity():
    X, y = blr_data(n=8, seed=4)
    alpha, beta = 1.5, 20.0
    # log p(y) = log p(y|w) + log p(w) - log p(w|y), for any w (here the posterior mean).
    mean, cov = P.blr_posterior(X, y, alpha, beta)
    loglik = stats.multivariate_normal(X @ mean, np.eye(8) / beta).logpdf(y)
    logprior = stats.multivariate_normal(np.zeros(3), np.eye(3) / alpha).logpdf(mean)
    logpost = stats.multivariate_normal(mean, cov).logpdf(mean)
    assert P.blr_log_evidence(X, y, alpha, beta) == pytest.approx(loglik + logprior - logpost, rel=1e-8)


def test_evidence_selects_polynomial_degree():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(-1, 1, 30))
    y = x**3 - 0.5 * x + 0.1 * rng.normal(size=30)
    ev = [P.blr_log_evidence(np.vander(x, d + 1, increasing=True), y, 1.0, 100.0) for d in range(1, 10)]
    assert int(np.argmax(ev)) + 1 == 3
