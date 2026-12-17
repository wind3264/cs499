# Lab 01.04: estimators, concentration, and Monte Carlo

**Part 1** measures estimators by simulation: the bias of the variance MLE, a biased estimator that beats the unbiased one in mean squared error, and Fisher information estimated as the mean squared score.

**Part 2** implements Chebyshev's, Hoeffding's, and Bernstein's inequalities and compares them with tail probabilities measured by simulation.
You will see Bernstein's bound be useful where Hoeffding's is vacuous, because it uses the variance.

**Part 3** implements Monte Carlo with standard errors, importance sampling (which estimates a $3 \times 10^{-5}$ tail probability to within 1% where plain Monte Carlo cannot), self-normalized importance sampling for unnormalized targets, and the effective sample size.

**Part 4** compares the two ways of estimating $\nabla_\theta \mathbb{E}_{x \sim p_\theta}[f(x)]$: the score-function (REINFORCE) estimator, with and without a baseline, and the reparameterization estimator.
This is the core of policy-gradient RL (Unit 11) and of VAEs (Unit 18).

Read lesson 01.04 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.04-montecarlo
```

## Hints

- Every sampler has the signature `sampler(n, rng)` and returns an array of `n` draws.
- `np.var` divides by $n$ by default; `np.std(ddof=1)` divides by $n - 1$.
- For `hoeffding_samples`, solve $2 e^{-2 n \varepsilon^2 / (b - a)^2} \le \delta$ for $n$ and round up.
- `scipy.special.logsumexp` normalizes log weights stably.
- For $x \sim N(\theta, 1)$, the score is $\nabla_\theta \log p_\theta(x) = x - \theta$.

## Stretch goals

- Find the variance-minimizing constant baseline for the score-function estimator in Part 4 analytically, and check it numerically. Is it $\mathbb{E}[f]$?
- Estimate $P(Z > 6)$ for a standard normal with importance sampling, and work out which mean shift of the proposal minimizes the variance.
- Implement antithetic sampling (pair each $\varepsilon$ with $-\varepsilon$) for the reparameterization estimator. Why does it help for some functions and not others?
