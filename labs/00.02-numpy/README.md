# Lab 00.02: NumPy from the inside

This lab has two parts.

**Part 1** rebuilds the machinery behind NumPy arrays: computing strides, locating elements in memory, the broadcasting rule, and zero-copy views built with `as_strided`.
After this, nothing NumPy does with shapes should feel like magic.

**Part 2** is a set of operations that come up constantly in ML code (pairwise distances, a numerically stable softmax and log-sum-exp, one-hot encoding, segment sums, convolution, batched gathers), written **without any Python loops or comprehensions**.
The tests read the source code of these functions and fail if they find a `for`, `while`, or comprehension.

Read lesson 00.02 first.

## Running the tests

```sh
uv run pytest workspace/labs/00.02-numpy
```

Useful flags: `-x` stops at the first failure; `-k softmax` runs only tests whose names contain "softmax".

## Hints

- `as_strided(a, shape=..., strides=..., writeable=False)` makes a view of `a`'s memory with whatever shape and strides you give it.
  It does no bounds checking, so a wrong stride reads garbage memory instead of raising an error.
  Test small cases by hand.
- For `broadcast_to`, pad `a`'s shape and strides on the left first, then decide each axis's stride.
- For `pairwise_sq_dists`, the expensive part becomes a single matrix multiplication.
- For `logsumexp`, subtract the maximum first; then think about what the maximum is when every entry is `-inf`.
- For `segment_sum`, try `out[ids] += values` with repeated ids and see what happens, then look up `np.add.at`.
- For `batched_gather`, an index array of shape `(B, 1)` broadcasts against one of shape `(B, K)`.

## Stretch goals

- Write `sliding_windows_2d(a, h, w)` for a 2-D array, returning shape `(H - h + 1, W - w + 1, h, w)`, and use it to implement a 2-D convolution as one `einsum` (you will meet `einsum` properly in lesson 00.03).
- Time `pairwise_sq_dists` against the naive `((X[:, None] - Y[None]) ** 2).sum(-1)` for growing sizes and explain the crossover.
- The expansion trick loses precision when points are far from the origin but close to each other. Construct an example where the relative error exceeds 1%, and fix it by centering the data first.
