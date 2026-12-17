# Lab 03.02: kernel methods and SVMs

**Part 1** builds kernel matrices: the linear, polynomial, and RBF kernels.
It also builds an explicit feature map that reproduces the degree-2 polynomial kernel, so you can see that a kernel really is an inner product.

**Part 2** solves the soft-margin support vector machine.
You will write SMO, the classic dual solver, and check strong duality and the KKT conditions on its output.
You will also measure how the cost parameter $C$ trades margin against training errors, and fit RBF SVMs to the two-moons dataset, where a linear classifier fails and a too-narrow kernel memorizes.
Then you will write Pegasos, the stochastic subgradient method that scales linear SVMs to huge datasets.

**Part 3** covers kernel ridge regression.
You will confirm that it gives exactly the predictions of ridge on explicit features, which is the representer theorem at work.
You will then approximate the RBF kernel with random Fourier features, trading a little accuracy for a solver that is linear in the number of points.

Read lesson 03.02 first.

## Running the tests

```sh
uv run pytest workspace/labs/03.02-kernels
```

The suite takes a few seconds.

## Hints

- `sq_dists` is the workhorse of every kernel here; vectorize it with one matrix product, never with loops.
- In `svm_smo`, keep the gradient `G` up to date incrementally: each step changes only two coordinates of `alpha`, so `G` changes by `t * y * (K[:, i] - K[:, j])`.
- The two index sets in SMO are the coordinates that can still move "up" and "down" along the constraint $\sum_i y_i \alpha_i = 0$; build them with boolean masks.
- In `pegasos`, update `w` in place; one epoch is $n$ updates, so 30 epochs over 1,000 points is fast enough in plain Python.
- In `random_fourier_features`, draw `W` before `b`; the tests depend on the order of random draws.

## Stretch goals

- Add LIBSVM's second-order working set selection to `svm_smo` and count how many fewer iterations it needs.
- Implement multiclass classification by one-versus-rest and by one-versus-one, and compare on a three-class version of the moons.
- Compare random Fourier features with the Nystrom approximation (use a random subset of columns of $K$) at the same feature dimension.
