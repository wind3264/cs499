# Lab 01.05: sampling and Markov chain Monte Carlo

**Part 1** implements exact samplers: inverting a CDF, and rejection sampling, whose acceptance rate is exactly $1/M$.

**Part 2** implements four MCMC algorithms and checks them on a non-Gaussian target, $p(x) \propto e^{-x^4/4}$, whose second moment is known by numerical integration:

- random-walk Metropolis,
- Gibbs sampling for a correlated bivariate Gaussian, which slows to a crawl as the correlation approaches 1,
- the Metropolis-adjusted Langevin algorithm (MALA), which follows the gradient and needs a Hastings correction for its asymmetric proposal,
- Hamiltonian Monte Carlo, built on a leapfrog integrator whose reversibility, volume preservation, and second-order energy error are each tested.

**Part 3** implements the diagnostics you need to trust any of this: autocorrelation, effective sample size, and the Gelman-Rubin $\hat{R}$.

Read lesson 01.05 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.05-mcmc
```

## Hints

- If $U$ is uniform on $[0, 1]$, then $F^{-1}(U)$ has CDF $F$. Use `np.log1p(-u)` for $\log(1 - u)$.
- Work with log densities and accept when `np.log(rng.uniform()) < log_alpha`, which avoids overflow.
- In MALA, the proposal density is Gaussian, $q(y \mid x) \propto \exp\left(-\lVert y - x - \epsilon \nabla \log p(x) \rVert^2 / (4\epsilon)\right)$. The normalizing constants cancel in the ratio.
- Leapfrog with $L$ steps uses $L + 1$ gradient evaluations if written naively; merging consecutive half steps in $p$ gives the standard form (half, full, ..., full, half).
- The energy is $H = -\log p(x) + \frac{1}{2}\lVert p \rVert^2$, and the acceptance probability is $\min(1, e^{H_\text{old} - H_\text{new}})$.
- For `effective_sample_size`, compute autocorrelations up to a large lag once (say `min(n - 1, 10_000)`), then accumulate pairs.

## Stretch goals

- Compare the samplers on a 100-dimensional Gaussian with standard deviations from 0.1 to 1, at a fixed budget of 20,000 evaluations, as the lesson does. Then remove the step-size jitter from HMC and watch some coordinates stop mixing.
- Implement the unadjusted Langevin algorithm (MALA without the accept/reject step) and plot its bias on the quartic target as a function of the step size.
- Sample a two-dimensional "banana" distribution, $\log p(x, y) = -\frac{x^2}{2} - \frac{(y - x^2)^2}{2 \cdot 0.1}$, with each sampler, and plot the samples.
