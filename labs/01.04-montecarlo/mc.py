"""Lab 01.04: estimators, concentration, and Monte Carlo.

Part 1: measure the bias, variance, and MSE of estimators by simulation, and estimate Fisher information.
Part 2: concentration inequalities (Chebyshev, Hoeffding, Bernstein) against empirical tail probabilities.
Part 3: Monte Carlo, importance sampling (plain and self-normalized), and effective sample size.
Part 4: gradient estimators - score function (REINFORCE) with a baseline, reparameterization, and
        control variates.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.04-montecarlo
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Part 1: estimators and Fisher information
# ---------------------------------------------------------------------------


def simulate_estimator(estimator, sampler, n: int, trials: int, rng: np.random.Generator) -> np.ndarray:
    """Apply `estimator` to `trials` independent datasets of size n drawn with sampler(n, rng).

    Return the estimates as a 1-D array.
    """
    raise NotImplementedError  # TODO


def bias_variance_mse(estimates: np.ndarray, true_value: float) -> tuple[float, float, float]:
    """(bias, variance, MSE) of an array of estimates of `true_value`. Use the population variance
    (divide by the number of estimates), so that MSE = bias^2 + variance exactly.
    """
    raise NotImplementedError  # TODO


def fisher_information_mc(score, sampler, n: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate of the Fisher information of a one-parameter model: E[score(x)^2],
    with x drawn from the model at the true parameter (sampler(n, rng)) and score(x) = d/dtheta log p(x | theta).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: concentration inequalities
# ---------------------------------------------------------------------------


def hoeffding_bound(n: int, eps: float, a: float = 0.0, b: float = 1.0) -> float:
    """Hoeffding's bound on P(|mean of n i.i.d. samples in [a, b] - true mean| >= eps), capped at 1."""
    raise NotImplementedError  # TODO


def hoeffding_samples(eps: float, delta: float, a: float = 0.0, b: float = 1.0) -> int:
    """The smallest n for which hoeffding_bound(n, eps, a, b) <= delta."""
    raise NotImplementedError  # TODO


def chebyshev_bound(n: int, eps: float, var: float) -> float:
    """Chebyshev's bound on the same probability, for samples with variance `var`, capped at 1."""
    raise NotImplementedError  # TODO


def bernstein_bound(n: int, eps: float, var: float, c: float) -> float:
    """Bernstein's bound: 2 exp(-n eps^2 / (2 var + 2 c eps / 3)) for samples with variance `var` and
    |X - mean| <= c, capped at 1.
    """
    raise NotImplementedError  # TODO


def empirical_tail(sampler, mean: float, n: int, eps: float, trials: int, rng: np.random.Generator) -> float:
    """The fraction of `trials` datasets of size n whose sample mean is at least eps away from `mean`."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: Monte Carlo and importance sampling
# ---------------------------------------------------------------------------


def mc_estimate(f, sampler, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Plain Monte Carlo estimate of E[f(x)], x ~ sampler: return (estimate, standard error), with the
    standard error computed from the sample standard deviation (ddof=1).
    """
    raise NotImplementedError  # TODO


def importance_estimate(f, log_p, log_q, sample_q, n: int, rng: np.random.Generator) -> tuple[float, float]:
    """Importance sampling estimate of E_p[f(x)] using samples from q: return (estimate, standard error).

    log_p and log_q are NORMALIZED log densities. Compute weights as exp(log_p - log_q).
    """
    raise NotImplementedError  # TODO


def self_normalized_estimate(f, log_p_tilde, log_q, sample_q, n: int, rng: np.random.Generator) -> float:
    """Self-normalized importance sampling estimate of E_p[f(x)] when p is known only up to a constant:
    log_p_tilde = log p + unknown constant. Normalize the weights to sum to 1, computing them stably from
    log weights (subtract their logsumexp before exponentiating).
    """
    raise NotImplementedError  # TODO


def effective_sample_size(logw: np.ndarray) -> float:
    """Kish's effective sample size (sum w)^2 / sum(w^2), computed stably from log weights."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: gradient estimators
# ---------------------------------------------------------------------------


def score_function_grad(f, theta: float, n: int, rng: np.random.Generator, baseline: float = 0.0) -> np.ndarray:
    """Per-sample score-function (REINFORCE) estimates of d/dtheta E[f(x)], x ~ N(theta, 1), with an
    optional constant baseline subtracted from f. Return the n per-sample estimates (an array), not their mean.
    """
    raise NotImplementedError  # TODO


def reparam_grad(df, theta: float, n: int, rng: np.random.Generator) -> np.ndarray:
    """Per-sample reparameterization estimates of the same gradient: write x = theta + eps, eps ~ N(0, 1),
    so the gradient is E[f'(theta + eps)]. `df` is f'. Return the n per-sample estimates.
    """
    raise NotImplementedError  # TODO


def control_variate(samples: np.ndarray, cv: np.ndarray, cv_mean: float) -> tuple[float, float]:
    """Control-variate estimate of the mean of `samples`, using `cv` (a correlated quantity, computed on
    the same draws) whose true mean `cv_mean` is known. Use the variance-minimizing coefficient
    beta = Cov(samples, cv) / Var(cv). Return (estimate, beta).
    """
    raise NotImplementedError  # TODO

