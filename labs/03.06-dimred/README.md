# Lab 03.06: dimensionality reduction and density estimation

**Part 1** is PCA through the singular value decomposition.
You will check that the reconstruction error equals the discarded variance and that no other subspace of the same dimension does better.

**Part 2** fits probabilistic PCA in closed form.
You will see that the fit is unchanged by rotating $W$, and you will use held-out log-likelihood to recover the true dimension of the data, which training likelihood never can.

**Part 3** builds exact t-SNE from scratch: perplexity calibration by bisection, symmetric affinities, the gradient of the KL divergence (checked by finite differences), and the optimizer with early exaggeration.

**Part 4** is kernel density estimation.
You will pick a bandwidth by leave-one-out likelihood, see Silverman's rule oversmooth a ring, and detect anomalies that sit exactly where a Gaussian model puts its peak.

Read lesson 03.06 first.

## Running the tests

```sh
uv run pytest workspace/labs/03.06-dimred
```

The suite takes a few seconds.

## Hints

- `np.linalg.svd(X - mean, full_matrices=False)` gives everything PCA needs; the explained variances are `s**2 / (n - 1)`.
- `np.linalg.eigh` returns eigenvalues in increasing order; reverse them for PPCA.
- In `conditional_p`, the entropy of `p` decreases as `beta` increases. Keep a lower bound `lo` and an upper bound `hi` (initially infinite) and bisect.
- The t-SNE gradient is `4 * (diag(A.sum(1)) - A) @ Y` with `A = (P - Q) * w`; deriving it is problem 5 of the lesson.
- Every log-density in Part 4 goes through `scipy.special.logsumexp`.

## Stretch goals

- Plot your t-SNE embedding of the six clusters at perplexities 2, 5, 30, and 100, and of the `two_spreads` data, and compare with what the lesson says to expect.
- Implement Barnes-Hut or a k-nearest-neighbor approximation of `joint_p` and time t-SNE on 5,000 points.
- Fit PPCA by EM instead of in closed form, and check that it converges to the same log-likelihood.
