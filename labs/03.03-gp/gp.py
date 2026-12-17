"""Lab 03.03: Gaussian processes.

Part 1: Bayesian linear regression - the weight posterior, the predictive distribution, and the evidence.
Part 2: Gaussian process regression - the RBF kernel, prior samples, and the exact posterior and log
        marginal likelihood through a Cholesky factorization.
Part 3: learning kernel hyperparameters by maximizing the marginal likelihood with analytic gradients.
Part 4: Bayesian optimization with expected improvement.

Inputs are arrays with one row per point. Use scipy.linalg.cholesky, cho_solve, and solve_triangular
(imported below) rather than explicit inverses wherever a factorization will do.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/03.03-gp
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.optimize import minimize
from scipy.stats import norm

# ---------------------------------------------------------------------------
# Part 1: Bayesian linear regression
# ---------------------------------------------------------------------------


def blr_posterior(Phi: np.ndarray, y: np.ndarray, alpha: float, beta: float):
    """Posterior N(m, S) over the weights for the prior N(0, I / alpha) and Gaussian noise with precision beta:
    S = (alpha I + beta Phi^T Phi)^-1, m = beta S Phi^T y.
    """
    raise NotImplementedError  # TODO


def blr_predict(Phi_test: np.ndarray, m: np.ndarray, S: np.ndarray, beta: float):
    """Predictive mean Phi_test m and variance 1/beta + phi^T S phi (noise included) at each test row."""
    raise NotImplementedError  # TODO


def blr_log_evidence(Phi: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> float:
    """log p(y | alpha, beta), where marginally y ~ N(0, Phi Phi^T / alpha + I / beta). Use a Cholesky
    factor L of the covariance: with a = L^-1 y, the answer is -a.a/2 - sum(log diag L) - (n/2) log(2 pi).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: Gaussian process regression
# ---------------------------------------------------------------------------


def rbf(A: np.ndarray, B: np.ndarray, lengthscale: float, variance: float) -> np.ndarray:
    """variance * exp(-||a - b||^2 / (2 lengthscale^2)) for all pairs of rows (clip squared distances at 0)."""
    raise NotImplementedError  # TODO


def sample_prior(X: np.ndarray, kernel, n_samples: int, rng: np.random.Generator, jitter: float = 1e-8):
    """Draw n_samples functions from GP(0, kernel) at the rows of X: factor K + jitter I = L L^T and return
    (L @ rng.standard_normal((len(X), n_samples))).T.
    """
    raise NotImplementedError  # TODO


def gp_posterior(X: np.ndarray, y: np.ndarray, X_test: np.ndarray, kernel, noise: float):
    """Exact GP regression (Rasmussen and Williams, Algorithm 2.1): with L = cholesky(K + noise I),
    alpha = K_y^-1 y (by cho_solve), mean = K_*^T alpha, V = L^-1 K_*, var = diag(K_**) - column sums of V^2
    (clipped at 0), and log marginal likelihood -y.alpha/2 - sum(log diag L) - (n/2) log(2 pi).
    Returns (mean, var, lml); var is for the latent f, without the noise.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: learning hyperparameters
# ---------------------------------------------------------------------------


def neg_lml_and_grad(log_params: np.ndarray, X: np.ndarray, y: np.ndarray):
    """Negative log marginal likelihood of a GP with an RBF kernel and Gaussian noise, and its gradient with
    respect to log_params = (log lengthscale, log variance, log noise). With W = alpha alpha^T - K_y^-1, the
    derivative of the log marginal likelihood along a parameter theta is (1/2) sum(W * dK/dtheta). For the
    log parameters, dK/dlog(lengthscale) = K_f * D / lengthscale^2 (D: squared distances),
    dK/dlog(variance) = K_f, and dK/dlog(noise) = noise * I.
    """
    raise NotImplementedError  # TODO


def fit_hyperparameters(X, y, init=(0.0, 0.0, -2.0), min_noise: float = 1e-6, lengthscale_range=(1e-4, 1e4)):
    """Minimize neg_lml_and_grad with L-BFGS from init, keeping the noise variance at least min_noise and
    the lengthscale inside lengthscale_range. Returns exp(optimal log params). (Given.)"""
    bounds = [tuple(np.log(lengthscale_range)), (-10, 10), (np.log(min_noise), 10)]
    res = minimize(neg_lml_and_grad, np.array(init, dtype=float), args=(X, y), jac=True, method="L-BFGS-B", bounds=bounds)
    return np.exp(res.x)


# ---------------------------------------------------------------------------
# Part 4: Bayesian optimization
# ---------------------------------------------------------------------------


def expected_improvement(mean: np.ndarray, var: np.ndarray, best: float, xi: float = 0.0) -> np.ndarray:
    """Expected improvement for minimization, E[max(best - xi - f, 0)] for f ~ N(mean, var):
    (best - xi - mean) Phi(z) + sd phi(z) with z = (best - xi - mean) / sd (use sd = sqrt(max(var, 1e-18))).
    """
    raise NotImplementedError  # TODO


def bayes_opt(f, grid: np.ndarray, n_init: int, n_iter: int, rng: np.random.Generator, noise: float = 1e-6):
    """Minimize f over a 1-D grid. Start with X = list(rng.choice(grid, n_init, replace=False)) and their values.
    Then n_iter times: standardize the observed values (z = (y - mean) / (std + 1e-12)); fit hyperparameters
    with fit_hyperparameters(X[:, None], z, init=(log(0.1 * range), 0, log(noise)), min_noise=noise,
    lengthscale_range=(0.01 * range, range)), where range is np.ptp(grid); compute the GP posterior on the
    whole grid with the fitted kernel and noise; evaluate f at the grid point with the largest expected
    improvement over min(z). Returns all observed values in order.
    """
    raise NotImplementedError  # TODO

