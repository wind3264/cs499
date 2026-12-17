"""Reference solution for lab 01.04."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import logsumexp

# ---------------------------------------------------------------------------
# Part 1: estimators and Fisher information
# ---------------------------------------------------------------------------


def simulate_estimator(estimator, sampler, n: int, trials: int, rng: np.random.Generator) -> np.ndarray:
    return np.array([estimator(sampler(n, rng)) for _ in range(trials)])


def bias_variance_mse(estimates: np.ndarray, true_value: float) -> tuple[float, float, float]:
    bias = float(estimates.mean() - true_value)
    var = float(estimates.var())
    return bias, var, bias**2 + var


def fisher_information_mc(score, sampler, n: int, rng: np.random.Generator) -> float:
    s = score(sampler(n, rng))
    return float(np.mean(s**2))


# ---------------------------------------------------------------------------
# Part 2: concentration inequalities
# ---------------------------------------------------------------------------


def hoeffding_bound(n: int, eps: float, a: float = 0.0, b: float = 1.0) -> float:
    return min(1.0, 2.0 * math.exp(-2.0 * n * eps**2 / (b - a) ** 2))


def hoeffding_samples(eps: float, delta: float, a: float = 0.0, b: float = 1.0) -> int:
    return math.ceil((b - a) ** 2 * math.log(2.0 / delta) / (2.0 * eps**2))


def chebyshev_bound(n: int, eps: float, var: float) -> float:
    return min(1.0, var / (n * eps**2))


def bernstein_bound(n: int, eps: float, var: float, c: float) -> float:
    return min(1.0, 2.0 * math.exp(-n * eps**2 / (2.0 * var + 2.0 * c * eps / 3.0)))


def empirical_tail(sampler, mean: float, n: int, eps: float, trials: int, rng: np.random.Generator) -> float:
    means = np.array([sampler(n, rng).mean() for _ in range(trials)])
    return float(np.mean(np.abs(means - mean) >= eps))


# ---------------------------------------------------------------------------
# Part 3: Monte Carlo and importance sampling
# ---------------------------------------------------------------------------


def mc_estimate(f, sampler, n: int, rng: np.random.Generator) -> tuple[float, float]:
    v = f(sampler(n, rng))
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(n))


def importance_estimate(f, log_p, log_q, sample_q, n: int, rng: np.random.Generator) -> tuple[float, float]:
    x = sample_q(n, rng)
    w = np.exp(log_p(x) - log_q(x))
    v = w * f(x)
    return float(v.mean()), float(v.std(ddof=1) / math.sqrt(n))


def self_normalized_estimate(f, log_p_tilde, log_q, sample_q, n: int, rng: np.random.Generator) -> float:
    x = sample_q(n, rng)
    logw = log_p_tilde(x) - log_q(x)
    w = np.exp(logw - logsumexp(logw))
    return float(np.sum(w * f(x)))


def effective_sample_size(logw: np.ndarray) -> float:
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / np.sum(w**2))


# ---------------------------------------------------------------------------
# Part 4: gradient estimators
# ---------------------------------------------------------------------------


def score_function_grad(f, theta: float, n: int, rng: np.random.Generator, baseline: float = 0.0) -> np.ndarray:
    x = theta + rng.standard_normal(n)
    return (f(x) - baseline) * (x - theta)


def reparam_grad(df, theta: float, n: int, rng: np.random.Generator) -> np.ndarray:
    eps = rng.standard_normal(n)
    return df(theta + eps)


def control_variate(samples: np.ndarray, cv: np.ndarray, cv_mean: float) -> tuple[float, float]:
    c = np.cov(samples, cv)
    beta = c[0, 1] / c[1, 1]
    adjusted = samples - beta * (cv - cv_mean)
    return float(adjusted.mean()), float(beta)
