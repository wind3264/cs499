"""Lab 01.03: Gaussians, maximum likelihood, and Bayesian inference.

Part 1: sampling from, evaluating, and conditioning multivariate Gaussians.
Part 2: maximum likelihood - Gaussian fitting, and logistic regression by Newton's method.
Part 3: Bayesian inference - Beta-Bernoulli updating, Bayesian linear regression, and the
        marginal likelihood (evidence) for model selection.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.03-probability
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

# ---------------------------------------------------------------------------
# Part 1: multivariate Gaussians
# ---------------------------------------------------------------------------


def sample_mvn(mu: np.ndarray, Sigma: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """n samples (rows) from N(mu, Sigma), using the Cholesky factor of Sigma and rng.standard_normal.

    Do not call rng.multivariate_normal.
    """
    raise NotImplementedError  # TODO


def mvn_logpdf(X: np.ndarray, mu: np.ndarray, Sigma: np.ndarray) -> np.ndarray:
    """Log density of N(mu, Sigma) at each row of X, returned as a 1-D array.

    Use the Cholesky factor L: the log-determinant is 2 * sum(log(diag(L))), and the Mahalanobis term
    is ||z||^2 where L z = x - mu (scipy.linalg.solve_triangular). Never form Sigma^{-1}.
    """
    raise NotImplementedError  # TODO


def condition_gaussian(mu: np.ndarray, Sigma: np.ndarray, obs: np.ndarray, x_obs: np.ndarray):
    """The conditional distribution of the unobserved coordinates given x[obs] = x_obs.

    Return (mean, covariance) over the coordinates NOT in obs, in increasing index order.
    Use the Schur-complement formulas from section 2 of the lesson, with np.linalg.solve.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: maximum likelihood
# ---------------------------------------------------------------------------


def fit_gaussian(X: np.ndarray):
    """Maximum-likelihood mean and covariance of the rows of X (divide by n, not n - 1)."""
    raise NotImplementedError  # TODO


def sigmoid(z):
    """The logistic function, written with tanh so it never overflows. (Given.)"""
    return 0.5 * (1 + np.tanh(0.5 * z))


def logistic_nll(w: np.ndarray, X: np.ndarray, y: np.ndarray, lam: float = 0.0) -> float:
    """Negative log-likelihood of labels y in {0, 1} under P(y=1|x) = sigmoid(x . w), plus (lam/2)||w||^2.

    Compute it stably for any logits: -log sigmoid(z) = softplus(-z), and np.logaddexp(0, z) is
    a stable softplus(z).
    """
    raise NotImplementedError  # TODO


def fit_logistic_newton(X: np.ndarray, y: np.ndarray, lam: float = 0.0, iters: int = 50, tol: float = 1e-10):
    """Minimize logistic_nll by Newton's method, starting from w = 0.

    Gradient: X^T (p - y) + lam w. Hessian: X^T diag(p(1-p)) X + lam I. Stop after `iters`
    steps or when the step's norm falls below tol.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: Bayesian inference
# ---------------------------------------------------------------------------


def beta_bernoulli_update(a: float, b: float, data: np.ndarray) -> tuple[float, float]:
    """Posterior Beta parameters after observing 0/1 data, starting from a Beta(a, b) prior."""
    raise NotImplementedError  # TODO


def beta_bernoulli_predictive(a: float, b: float) -> float:
    """Posterior predictive probability that the next observation is 1, under Beta(a, b)."""
    raise NotImplementedError  # TODO


def blr_posterior(X: np.ndarray, y: np.ndarray, alpha: float, beta: float):
    """Bayesian linear regression: prior w ~ N(0, I / alpha), likelihood y ~ N(X w, I / beta).

    Return the posterior (mean, covariance) of w.
    """
    raise NotImplementedError  # TODO


def blr_predictive(Xstar: np.ndarray, mean: np.ndarray, cov: np.ndarray, beta: float):
    """Predictive mean and variance of y* at each row of Xstar, under the posterior N(mean, cov).

    The variance includes the observation noise 1 / beta.
    """
    raise NotImplementedError  # TODO


def blr_log_evidence(X: np.ndarray, y: np.ndarray, alpha: float, beta: float) -> float:
    """log p(y | X, alpha, beta), with w integrated out.

    y is Gaussian with mean 0 and covariance I / beta + X X^T / alpha; reuse mvn_logpdf.
    """
    raise NotImplementedError  # TODO

