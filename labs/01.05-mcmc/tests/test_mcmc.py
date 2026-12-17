import numpy as np
import pytest
from scipy import integrate, stats

import mcmc as M

# A non-Gaussian target, p(x) proportional to exp(-x^4 / 4), with E[x^2] computed by quadrature.
QUARTIC_EX2 = integrate.quad(lambda x: x**2 * np.exp(-(x**4) / 4), -np.inf, np.inf)[0] / integrate.quad(
    lambda x: np.exp(-(x**4) / 4), -np.inf, np.inf
)[0]


def quartic_log_p(x):
    return -np.sum(x**4) / 4


def quartic_grad(x):
    return -(x**3)


# --- Part 1 --------------------------------------------------------------------


def test_sample_exponential():
    x = M.sample_exponential(2.0, 100_000, np.random.default_rng(0))
    assert x.shape == (100_000,) and np.all(x >= 0)
    assert stats.kstest(x, stats.expon(scale=0.5).cdf).pvalue > 0.01


def test_rejection_sample_beta():
    target = stats.beta(2, 5)
    log_M = target.logpdf(0.2)  # the mode of Beta(2, 5) is 1/5; the proposal is uniform on [0, 1]
    x, rate = M.rejection_sample(
        target.logpdf, lambda x: np.zeros_like(x), lambda n, rng: rng.uniform(size=n), log_M, 50_000, np.random.default_rng(1)
    )
    assert x.shape == (50_000,)
    assert rate == pytest.approx(np.exp(-log_M), rel=0.03)  # acceptance rate is 1 / M
    assert stats.kstest(x, target.cdf).pvalue > 0.01


# --- Part 2 --------------------------------------------------------------------


def test_random_walk_metropolis_gaussian():
    log_p = lambda x: -0.5 * np.sum((x - 3.0) ** 2) / 4.0  # noqa: E731  N(3, 2^2)
    s, acc = M.random_walk_metropolis(log_p, np.array([0.0]), 60_000, 2.5, np.random.default_rng(2))
    assert s.shape == (60_000, 1) and 0.2 < acc < 0.8
    s = s[2000:, 0]
    assert s.mean() == pytest.approx(3.0, abs=0.1)
    assert s.var() == pytest.approx(4.0, rel=0.08)


def test_random_walk_metropolis_rejections_repeat():
    s, acc = M.random_walk_metropolis(lambda x: -0.5 * np.sum(x**2), np.zeros(2), 1000, 50.0, np.random.default_rng(3))
    assert acc < 0.05
    repeats = np.mean(np.all(s[1:] == s[:-1], axis=1))
    assert repeats == pytest.approx(1 - acc, abs=0.01)


def test_random_walk_metropolis_quartic():
    s, _ = M.random_walk_metropolis(quartic_log_p, np.zeros(1), 80_000, 1.5, np.random.default_rng(4))
    assert np.mean(s[2000:, 0] ** 2) == pytest.approx(QUARTIC_EX2, rel=0.05)


def test_gibbs():
    s = M.gibbs_bivariate_normal(0.8, 50_000, np.random.default_rng(5))
    assert s.shape == (50_000, 2)
    assert np.corrcoef(s[1000:].T)[0, 1] == pytest.approx(0.8, abs=0.03)
    assert s[1000:].var(axis=0) == pytest.approx([1, 1], rel=0.08)


def test_gibbs_slows_with_correlation():
    ess = [M.effective_sample_size(M.gibbs_bivariate_normal(r, 20_000, np.random.default_rng(6))[:, 0]) for r in (0.5, 0.99)]
    assert ess[0] > 20 * ess[1]


def test_mala_needs_correction():
    # With a large step, unadjusted Langevin is visibly biased on the quartic target; MALA is not.
    s, acc = M.mala(quartic_log_p, quartic_grad, np.zeros(1), 80_000, 0.4, np.random.default_rng(7))
    assert 0.3 < acc < 0.99
    assert np.mean(s[2000:, 0] ** 2) == pytest.approx(QUARTIC_EX2, rel=0.05)


def test_mala_correlated_gaussian():
    C = np.array([[1.0, 0.6], [0.6, 2.0]])
    P = np.linalg.inv(C)
    s, _ = M.mala(lambda x: -0.5 * x @ P @ x, lambda x: -P @ x, np.zeros(2), 60_000, 0.3, np.random.default_rng(8))
    np.testing.assert_allclose(np.cov(s[2000:].T), C, atol=0.1)


def test_leapfrog_reversible_and_volume_preserving():
    rng = np.random.default_rng(9)
    x0, p0 = rng.normal(size=3), rng.normal(size=3)
    x1, p1 = M.leapfrog(quartic_grad, x0, p0, 0.1, 25)
    xb, pb = M.leapfrog(quartic_grad, x1, -p1, 0.1, 25)
    np.testing.assert_allclose(xb, x0, atol=1e-10)
    np.testing.assert_allclose(pb, -p0, atol=1e-10)
    # Jacobian of the map (x, p) -> leapfrog(x, p) has determinant 1.
    z0, h = np.concatenate([x0, p0]), 1e-6
    J = np.zeros((6, 6))
    for i in range(6):
        e = np.zeros(6)
        e[i] = h
        fp = np.concatenate(M.leapfrog(quartic_grad, (z0 + e)[:3], (z0 + e)[3:], 0.1, 25))
        fm = np.concatenate(M.leapfrog(quartic_grad, (z0 - e)[:3], (z0 - e)[3:], 0.1, 25))
        J[:, i] = (fp - fm) / (2 * h)
    assert np.linalg.det(J) == pytest.approx(1.0, abs=1e-5)


def test_leapfrog_energy_error_is_second_order():
    def energy_error(step):
        x, p = np.array([1.0]), np.array([0.5])
        H0 = -quartic_log_p(x) + 0.5 * p @ p
        x1, p1 = M.leapfrog(quartic_grad, x, p, step, int(round(1.0 / step)))
        return abs(-quartic_log_p(x1) + 0.5 * p1 @ p1 - H0)

    ratio = energy_error(0.02) / energy_error(0.01)
    assert 3.0 < ratio < 5.0  # halving the step quarters the error


def test_hmc_quartic_and_gaussian():
    s, acc = M.hmc(quartic_log_p, quartic_grad, np.zeros(1), 20_000, 0.2, 10, np.random.default_rng(10))
    assert acc > 0.8
    assert np.mean(s[500:, 0] ** 2) == pytest.approx(QUARTIC_EX2, rel=0.05)
    sd = np.linspace(0.5, 2.0, 10)
    s, _ = M.hmc(lambda x: -0.5 * np.sum(x**2 / sd**2), lambda x: -x / sd**2, np.zeros(10), 4000, 0.3, 15, np.random.default_rng(11))
    np.testing.assert_allclose(s[200:].std(axis=0), sd, rtol=0.12)


# --- Part 3 --------------------------------------------------------------------


def ar1(phi, n, seed):
    rng = np.random.default_rng(seed)
    x = np.empty(n)
    x[0] = rng.normal() / np.sqrt(1 - phi**2)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + rng.normal()
    return x


def test_autocorrelation_ar1():
    rho = M.autocorrelation(ar1(0.9, 200_000, 12), 5)
    assert rho[0] == pytest.approx(1.0)
    np.testing.assert_allclose(rho, 0.9 ** np.arange(6), atol=0.02)


def test_effective_sample_size():
    n = 100_000
    assert M.effective_sample_size(np.random.default_rng(13).normal(size=n)) == pytest.approx(n, rel=0.1)
    # AR(1): tau = (1 + phi) / (1 - phi) = 19 for phi = 0.9.
    assert M.effective_sample_size(ar1(0.9, n, 14)) == pytest.approx(n / 19, rel=0.15)
    alternating = np.tile([1.0, -1.0], 500)
    assert np.isfinite(M.effective_sample_size(alternating)) and M.effective_sample_size(alternating) > 0


def test_rhat():
    rng = np.random.default_rng(15)
    good = rng.normal(size=(4, 5000))
    assert M.rhat(good) == pytest.approx(1.0, abs=0.01)
    bad = good + np.array([0.0, 0.0, 0.0, 1.0])[:, None]
    assert M.rhat(bad) > 1.1
