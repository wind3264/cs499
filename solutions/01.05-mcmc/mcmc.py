"""Reference solution for lab 01.05."""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: exact samplers
# ---------------------------------------------------------------------------


def sample_exponential(lam: float, n: int, rng: np.random.Generator) -> np.ndarray:
    u = rng.uniform(size=n)
    return -np.log1p(-u) / lam


def rejection_sample(log_p, log_q, sample_q, log_M: float, n: int, rng: np.random.Generator):
    out, proposed = [], 0
    while len(out) < n:
        x = sample_q(n, rng)
        accept = np.log(rng.uniform(size=n)) < log_p(x) - log_q(x) - log_M
        proposed += n
        out.extend(x[accept])
    return np.array(out[:n]), len(out) / proposed


# ---------------------------------------------------------------------------
# Part 2: Markov chain Monte Carlo
# ---------------------------------------------------------------------------


def random_walk_metropolis(log_p, x0: np.ndarray, n: int, step: float, rng: np.random.Generator):
    x = np.array(x0, dtype=float)
    lp = log_p(x)
    samples = np.empty((n, x.size))
    accepted = 0
    for t in range(n):
        y = x + step * rng.standard_normal(x.size)
        lq = log_p(y)
        if np.log(rng.uniform()) < lq - lp:
            x, lp = y, lq
            accepted += 1
        samples[t] = x
    return samples, accepted / n


def gibbs_bivariate_normal(rho: float, n: int, rng: np.random.Generator, x0=(0.0, 0.0)) -> np.ndarray:
    x, y = x0
    s = np.sqrt(1 - rho**2)
    out = np.empty((n, 2))
    for t in range(n):
        x = rho * y + s * rng.standard_normal()
        y = rho * x + s * rng.standard_normal()
        out[t] = (x, y)
    return out


def mala(log_p, grad_log_p, x0: np.ndarray, n: int, step: float, rng: np.random.Generator):
    def log_q(to, frm, g_frm):  # log density of proposing `to` from `frm`, up to a constant
        mean = frm + step * g_frm
        return -np.sum((to - mean) ** 2) / (4 * step)

    x = np.array(x0, dtype=float)
    lp, g = log_p(x), grad_log_p(x)
    samples = np.empty((n, x.size))
    accepted = 0
    for t in range(n):
        y = x + step * g + np.sqrt(2 * step) * rng.standard_normal(x.size)
        lpy, gy = log_p(y), grad_log_p(y)
        log_alpha = lpy - lp + log_q(x, y, gy) - log_q(y, x, g)
        if np.log(rng.uniform()) < log_alpha:
            x, lp, g = y, lpy, gy
            accepted += 1
        samples[t] = x
    return samples, accepted / n


def leapfrog(grad_log_p, x: np.ndarray, p: np.ndarray, step: float, n_steps: int):
    p = p + 0.5 * step * grad_log_p(x)
    for i in range(n_steps):
        x = x + step * p
        if i < n_steps - 1:
            p = p + step * grad_log_p(x)
    p = p + 0.5 * step * grad_log_p(x)
    return x, p


def hmc(log_p, grad_log_p, x0: np.ndarray, n: int, step: float, n_steps: int, rng: np.random.Generator):
    x = np.array(x0, dtype=float)
    lp = log_p(x)
    samples = np.empty((n, x.size))
    accepted = 0
    for t in range(n):
        p0 = rng.standard_normal(x.size)
        eps = step * rng.uniform(0.8, 1.2)  # jitter, so no trajectory length resonates with a period
        y, p1 = leapfrog(grad_log_p, x, p0, eps, n_steps)
        lpy = log_p(y)
        log_alpha = (lpy - 0.5 * p1 @ p1) - (lp - 0.5 * p0 @ p0)
        if np.log(rng.uniform()) < log_alpha:
            x, lp = y, lpy
            accepted += 1
        samples[t] = x
    return samples, accepted / n


# ---------------------------------------------------------------------------
# Part 3: diagnostics
# ---------------------------------------------------------------------------


def autocorrelation(x: np.ndarray, max_lag: int) -> np.ndarray:
    x = np.asarray(x, dtype=float) - np.mean(x)
    var = np.mean(x**2)
    n = x.size
    return np.array([np.mean(x[: n - k] * x[k:]) / var for k in range(max_lag + 1)])


def effective_sample_size(x: np.ndarray) -> float:
    n = len(x)
    rho = autocorrelation(x, min(n - 1, 10_000))
    # Geyer's initial positive sequence: sum consecutive pairs while their sum stays positive.
    tau = -1.0
    for k in range(0, len(rho) - 1, 2):
        pair = rho[k] + rho[k + 1]
        if pair <= 0:
            break
        tau += 2 * pair
    # Strongly anticorrelated chains can make tau tiny or negative; cap the ESS at n log10(n) as ArviZ does.
    tau = max(tau, 1.0 / np.log10(n))
    return n / tau


def rhat(chains: np.ndarray) -> float:
    m, n = chains.shape
    means = chains.mean(axis=1)
    W = chains.var(axis=1, ddof=1).mean()
    B = n * means.var(ddof=1)
    var_plus = (n - 1) / n * W + B / n
    return float(np.sqrt(var_plus / W))
