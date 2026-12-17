# Lab 01.10: learning theory

**Part 1** puts generalization bounds next to simulations.
You will check the finite-class (Hoeffding plus union bound) guarantee on a family of threshold classifiers and see how loose it is.
You will also estimate the Rademacher complexity of a norm-bounded linear class and compare it with its closed-form bound, and verify by linear programming that halfplanes shatter three points but not four, which is the VC dimension of halfplanes in the plane.

**Part 2** reproduces **double descent**.
Random-features regression with $p$ features and $n = 200$ training points has a test-error spike at $p = n$, where the model can barely interpolate.
The error then falls again as $p$ grows, to below the best model with $p < n$, and ridge regularization removes the spike.

**Part 3** checks two cases of **implicit bias**: gradient descent from zero on underdetermined least squares converges to the minimum-norm solution, and on separable logistic regression its direction converges, slowly, to the maximum-margin direction.

**Part 4** computes the **neural tangent kernel** of a two-layer network and shows that, as the width grows, training moves the kernel and the first-layer weights less and less: the "lazy" regime in which a wide network behaves like a kernel method.

Read lesson 01.10 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.10-theory
```

## Hints

- `threshold_erm`: build a (thresholds x points) boolean matrix of predictions and compare it with `y`; `np.argmin` returns the first minimizer.
- `linearly_separable`: the variables are $(w, b)$ with no bounds, so pass `bounds=[(None, None)] * (d + 1)`; `linprog`'s default bounds are $[0, \infty)$.
- `min_norm_regression`: `np.linalg.pinv` is fine; near $p = n$ the result is enormous, which is the point.
- `gd_logistic`: the gradient of the loss is $-\frac{1}{n}\sum_i \sigma(-s_i w \cdot x_i)\, s_i x_i$. Precompute $Z = s \odot X$ (each row times its label).
- `empirical_ntk`: loop over the points, take `torch.autograd.grad` of the scalar output with respect to both parameter tensors, and flatten.

## Stretch goals

- Plot the full double-descent curve for $p$ from 10 to 10,000 on a log axis, with and without a small ridge, and for two noise levels.
- Train `gd_logistic` for $10^6$ steps and plot $1 - \cos(w_t, w^*)$ against $t$ on log-log axes. Soudry et al. predict the direction error decays like $1 / \log t$; does it?
- Replace the NTK parameterization by the standard one ($f(x) = a \cdot \tanh(Wx)$ with $a \sim N(0, 1/m)$) and repeat Part 4. Does the kernel still freeze?
