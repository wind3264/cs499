# Lab 01.03: Gaussians, maximum likelihood, and Bayesian inference

**Part 1** samples from a multivariate Gaussian with its Cholesky factor, evaluates its log density without ever inverting the covariance, and conditions it on observed coordinates with the Schur-complement formulas.

**Part 2** fits models by maximum likelihood: a Gaussian (closed form) and logistic regression (Newton's method, which converges in a handful of steps).
You will also see the maximum-likelihood estimate run off to infinity on separable data, and a prior bring it back.

**Part 3** does exact Bayesian inference in the two classic conjugate models: the Beta-Bernoulli coin and Bayesian linear regression.
It ends with the marginal likelihood (the "evidence"), which picks the right polynomial degree for a dataset where the training error keeps falling as the degree grows.

Read lesson 01.03 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.03-probability
```

## Hints

- If $\Sigma = L L^\top$ and $z \sim N(0, I)$, then $\mu + L z \sim N(\mu, \Sigma)$. With samples as rows, that is `mu + Z @ L.T`.
- `scipy.linalg.solve_triangular(L, B, lower=True)` solves $L Z = B$ for a matrix of right-hand sides; put the centered samples in the columns of $B$.
- In `condition_gaussian`, `np.ix_(rows, cols)` extracts a sub-block, and `np.setdiff1d` finds the unobserved indices in increasing order.
- `np.logaddexp(0, z)` computes $\log(1 + e^z)$ without overflow. The negative log-likelihood of one example is $\operatorname{softplus}(z) - y z$ (problem 3 of lesson 01.02).
- In Newton's method, solve $H \delta = g$ with `np.linalg.solve` and set $w \leftarrow w - \delta$.
- For the Bayesian linear regression posterior, the precision (inverse covariance) is $\alpha I + \beta X^\top X$ and the mean is $\beta \Sigma_\text{post} X^\top y$.

## Stretch goals

- Plot the predictive mean and a two-standard-deviation band of Bayesian linear regression with polynomial features, for 5, 20, and 100 data points.
- Maximize the evidence over $\alpha$ and $\beta$ (on a grid, or with `scipy.optimize.minimize` on their logarithms), and compare the fitted noise level with the true one.
- Implement Thompson sampling for a three-armed Bernoulli bandit with Beta posteriors, and plot how often it pulls each arm over time. (Unit 11 covers bandits properly.)
