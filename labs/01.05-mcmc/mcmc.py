"""Lab 01.05: sampling and Markov chain Monte Carlo.

Part 1: exact samplers - inverse-CDF sampling and rejection sampling.
Part 2: MCMC - random-walk Metropolis, Gibbs sampling, MALA (Langevin), and Hamiltonian Monte Carlo.
Part 3: diagnostics - autocorrelation, effective sample size, and R-hat.

All samplers take log densities known only up to an additive constant.
Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.05-mcmc
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: exact samplers
# ---------------------------------------------------------------------------


def sample_exponential(lam: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """n samples from the Exponential(lam) distribution by inverting its CDF. Use rng.uniform only."""
    raise NotImplementedError  # TODO


def rejection_sample(log_p, log_q, sample_q, log_M: float, n: int, rng: np.random.Generator):
    """n exact samples from p by rejection sampling with proposal q, where log_p(x) - log_q(x) <= log_M.

    Propose in batches of n with sample_q(n, rng), accept each x with probability p(x) / (M q(x)),
    and repeat until n samples are accepted. Return (samples, overall acceptance rate).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: Markov chain Monte Carlo
# ---------------------------------------------------------------------------


def random_walk_metropolis(log_p, x0: np.ndarray, n: int, step: float, rng: np.random.Generator):
    """Random-walk Metropolis: propose y = x + step * N(0, I), accept with probability min(1, p(y) / p(x)).

    Return (samples of shape (n, dim), acceptance rate). A rejected proposal repeats the current x.
    """
    raise NotImplementedError  # TODO


def gibbs_bivariate_normal(rho: float, n: int, rng: np.random.Generator, x0=(0.0, 0.0)) -> np.ndarray:
    """Gibbs sampling for a standard bivariate normal with correlation rho: alternately draw
    x | y ~ N(rho y, 1 - rho^2) and y | x ~ N(rho x, 1 - rho^2). Return the n (x, y) pairs after each sweep.
    """
    raise NotImplementedError  # TODO


def mala(log_p, grad_log_p, x0: np.ndarray, n: int, step: float, rng: np.random.Generator):
    """Metropolis-adjusted Langevin algorithm.

    Propose y = x + step * grad_log_p(x) + sqrt(2 step) * N(0, I), and accept with the Metropolis-Hastings
    probability, which must include the ratio q(x | y) / q(y | x) because the proposal is not symmetric.
    Return (samples, acceptance rate).
    """
    raise NotImplementedError  # TODO


def leapfrog(grad_log_p, x: np.ndarray, p: np.ndarray, step: float, n_steps: int):
    """n_steps leapfrog steps for the Hamiltonian H(x, p) = -log_p(x) + |p|^2 / 2. Return (x, p).

    Half step in p, then alternate full steps in x and p, ending with a half step in p.
    """
    raise NotImplementedError  # TODO


def hmc(log_p, grad_log_p, x0: np.ndarray, n: int, step: float, n_steps: int, rng: np.random.Generator):
    """Hamiltonian Monte Carlo with identity mass matrix.

    Each iteration: draw p ~ N(0, I), run leapfrog with a step size jittered uniformly in
    [0.8 step, 1.2 step] (rng.uniform), and accept the endpoint with probability min(1, exp(-dH)).
    Return (samples, acceptance rate).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: diagnostics
# ---------------------------------------------------------------------------


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelation of a 1-D chain at lags 0..max_lag (normalize by the lag-0 autocovariance)."""
    raise NotImplementedError  # TODO


def effective_sample_size(x: np.ndarray) -> float:
    """Effective sample size n / tau of a 1-D chain, with tau = 1 + 2 * sum of autocorrelations.

    Truncate the sum with Geyer's initial positive sequence: add up pairs rho_{2k} + rho_{2k+1} only while
    the pair is positive (tau = -1 + 2 * sum of those pairs). Then cap tau below at 1 / log10(n).
    """
    raise NotImplementedError  # TODO


def rhat(chains: np.ndarray) -> float:
    """Gelman-Rubin R-hat for an array of m chains of length n (shape (m, n)).

    W = mean within-chain variance, B = n * variance of the chain means (both with ddof=1),
    var_plus = (n - 1) / n * W + B / n, and R-hat = sqrt(var_plus / W).
    """
    raise NotImplementedError  # TODO

