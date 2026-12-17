# Lab 03.05: clustering, mixtures, and EM

**Part 1** is k-means.
You will write Lloyd's algorithm and check that it never increases the inertia.
Then you will compare random seeding with k-means++ on a grid of 25 tight clusters, where a bad start traps Lloyd's algorithm.

**Part 2** fits Gaussian mixture models by expectation-maximization.
You will write stable log-densities, the E and M steps, and the evidence lower bound.
You will verify that EM never decreases the likelihood, that the ELBO touches the log-likelihood exactly at the posterior, and that full covariances let EM classify elongated clusters that k-means cuts in half.

**Part 3** chooses the number of components with BIC.
It also demonstrates that the Gaussian mixture likelihood has no maximum at all: shrink the covariance floor and the likelihood climbs forever.

Read lesson 03.05 first.

## Running the tests

```sh
uv run pytest workspace/labs/03.05-mixtures
```

The suite takes a few seconds.

## Hints

- Work in log space throughout: `scipy.special.logsumexp` normalizes responsibilities without underflow, even for points far from every component.
- `log_gaussian` needs one Cholesky factorization and one triangular solve per component; never invert the covariance.
- In `m_step`, `r.T @ X` gives all weighted sums of points at once; the covariance of component $k$ is `(r[:, k, None] * D).T @ D / N_k` with `D = X - mean_k`.
- The ELBO at `q = responsibilities` should equal the log-likelihood to rounding error; if it does not, your E step or your ELBO is wrong.

## Stretch goals

- Fit the mixture with diagonal and spherical covariances as well, and compare their BIC scores with the full-covariance model's.
- Run EM from 20 random initializations and plot the final log-likelihoods: how often does it reach the best optimum?
- Implement "hard EM" (assign each point to its most likely component in the E step) and show that with equal spherical covariances it reduces to k-means.
