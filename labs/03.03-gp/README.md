# Lab 03.03: Gaussian processes

**Part 1** is Bayesian linear regression.
You will compute the posterior over weights, the predictive distribution, and the evidence.
You will also check that the posterior mean is ridge regression in disguise.

**Part 2** builds exact Gaussian process regression on a Cholesky factorization, and confirms three things:
- A GP with a linear kernel is exactly Bayesian linear regression.
- With tiny noise, the posterior interpolates the data.
- When the prior is right, its 95% intervals cover about 95% of the truth.

**Part 3** learns the kernel's lengthscale, variance, and noise by maximizing the marginal likelihood.
You will use analytic gradients and check them against finite differences.

**Part 4** puts it all together in Bayesian optimization.
A GP surrogate with expected improvement finds the global minimum of a function with nine local minima in about 17 evaluations, where random search needs hundreds.

Read lesson 03.03 first.

## Running the tests

```sh
uv run pytest workspace/labs/03.03-gp
```

The suite takes about 10 seconds; Bayesian optimization is the slowest part.

## Hints

- Never invert $K$ explicitly. `L = cholesky(K, lower=True)`, then `cho_solve((L, True), b)` solves $Kx = b$, and `solve_triangular(L, B, lower=True)` gives $L^{-1}B$.
- $\log\det K = 2\sum_i \log L_{ii}$.
- In `neg_lml_and_grad`, build the matrix of squared distances once and reuse it for the kernel and for the lengthscale derivative.
- Differentiating with respect to log parameters keeps the optimizer away from negative lengthscales and variances, and the chain rule only multiplies each derivative by the parameter itself.
- In `bayes_opt`, standardize the observed values before fitting, so that a kernel variance near 1 is a sensible starting point.

## Stretch goals

- Replace expected improvement with the GP upper confidence bound ($\mu - \kappa\sigma$ for minimization) and compare how quickly each finds the minimum for a few values of $\kappa$.
- Implement a sparse GP with $m$ inducing points (the subset-of-regressors or FITC approximation) and compare its accuracy and speed with the exact GP at $n = 5{,}000$.
- Fit a GP with a sum of an RBF kernel and a periodic kernel to a seasonal time series, and inspect the learned period.
