# Lab 03.01: linear models and GLMs

**Part 1** compares two ways of solving least squares on a degree-15 polynomial fit: the normal equations and a QR factorization.
One of them loses about 11 digits.
You will also compute leverages and get every leave-one-out residual from a single fit.

**Part 2** is about regularization.
You will write ridge regression through the SVD, measure its effective degrees of freedom, and watch it rescue a polynomial fit whose test error is otherwise 33.
Then you will write the lasso by coordinate descent, check its optimality conditions, and watch it recover a sparse signal that ridge cannot.

**Part 3** turns to classification.
You will fit logistic regression with gradient descent and with Newton's method on badly scaled features, see what happens on separable data, and write a softmax cross-entropy that does not overflow.

**Part 4** fits a Poisson regression by iteratively reweighted least squares, the general algorithm for generalized linear models.

Read lesson 03.01 first.

## Running the tests

```sh
uv run pytest workspace/labs/03.01-linear
```

The suite takes a few seconds.

## Hints

- `np.linalg.qr(X)` returns the thin factorization by default.
- In `lasso_cd`, `rho` is the correlation of column $j$ with the residual that you would have if $w_j$ were zero; after updating $w_j$, update the residual by `X[:, j] * (new - old)` rather than recomputing it.
- `np.logaddexp(0, z)` computes $\log(1 + e^z)$ without overflow.
- In `softmax_loss_grad`, compute the probabilities as `np.exp(log_softmax(...))` and subtract 1 at each row's true label to get $P - Y$.
- In `poisson_irls`, the weighted normal equations are `(X * mu[:, None]).T @ X` and `(X * mu[:, None]).T @ z`.

## Stretch goals

- Add warm starts to `lasso_cd` and compute a whole regularization path from `lasso_lambda_max` downward; time it against cold starts.
- Implement the elastic net (an L1 plus an L2 penalty) by changing one line of the coordinate update.
- Write a general IRLS for any GLM with a canonical link, and fit a Bernoulli model with it; check that it matches `logistic_newton`.
