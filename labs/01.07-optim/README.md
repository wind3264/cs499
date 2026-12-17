# Lab 01.07: optimization I

**Part 1** runs gradient descent on convex problems and checks the classical rates: linear convergence at rate $(\kappa - 1)/(\kappa + 1)$ on a strongly convex quadratic, and the $L \lVert x_0 - x^* \rVert^2 / (2t)$ bound on a convex problem that is not strongly convex.

**Part 2** looks at stochastic gradient descent: minibatch gradient noise falls like $1/B$, a constant step size stalls at a noise floor proportional to the step, and a decaying step size gets below it.
You will also implement the learning-rate schedules used in practice (warmup, cosine, linear, and warmup-stable-decay).

**Part 3** handles constraints: projections onto the simplex and the $\ell_2$ ball, projected gradient descent, and a checker for the KKT conditions of a quadratic program over the simplex.

**Part 4** reproduces the **edge of stability** (Cohen et al., 2021) on your laptop.
You will compute the sharpness of a small network's loss with Hessian-vector products and track it during full-batch gradient descent: it settles at $2/\eta$, exactly the threshold beyond which classical analysis says gradient descent should diverge, while the loss keeps going down.

Read lesson 01.07 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.07-optim
```

The edge-of-stability tests train a small network twice and take about 10 seconds.

## Hints

- In `minibatch_grad_variance`, compute the full gradient once, outside the loop.
- For `project_simplex`, sort `v` in decreasing order as `u`, and find the largest $k$ with $u_k - \frac{1}{k}\left(\sum_{j \le k} u_j - 1\right) > 0$; then $\theta = \frac{1}{k}\left(\sum_{j \le k} u_j - 1\right)$.
- For `sharpness`, keep `v` as a list of tensors with the same shapes as the parameters; the norm of the list is the square root of the sum of squared entries over all of them.
- In `train_and_track`, re-wrap the parameters with `.detach().requires_grad_()` at every step so that graphs from earlier steps are freed.

## Stretch goals

- Plot the sharpness and the loss at every step for $\eta = 0.05$: you should see **progressive sharpening** (sharpness rising toward $2/\eta$), then oscillation at the threshold, with small non-monotone bumps in the loss.
- Repeat with SGD (minibatches of 32) and compare the sharpness it settles at. Is it below $2/\eta$?
- Implement the Frank-Wolfe algorithm for the simplex-constrained quadratic and compare its convergence with projected gradient descent.
