# Lab 03.04: trees and ensembles

**Part 1** builds CART regression trees from scratch.
You will write exact best splits by sorting and prefix sums, recursive growth, and vectorized prediction.
You will then see a single tree's test error bottom out at moderate depth.

**Part 2** turns trees into ensembles.
You will grow bagged trees and random forests and watch averaging cancel variance.
You will also check that the out-of-bag error, which needs no held-out data, tracks the test error.

**Part 3** is gradient boosting in the style of XGBoost and LightGBM:
- quantile histograms;
- the regularized second-order split gain and optimal leaf weights;
- depth-wise and leaf-wise tree growth;
- boosting with squared and logistic losses.

You will see why shrinkage matters, and that 16 bins per feature are as good as exact splits here.

Read lesson 03.04 first.

## Running the tests

```sh
uv run pytest workspace/labs/03.04-trees
```

The suite takes about 10 seconds; the random forest test is the slowest.

## Hints

- In `best_split_exact`, after sorting, the left child of cut point $k$ holds the first $k + 1$ samples; with prefix sums of $y$, the children's total SSE is $\sum y^2 - S_L^2/n_L - S_R^2/n_R$.
- `build_tree` is easiest as a recursive inner function that creates the node with `tree.add_node`, then fills in `feature`, `threshold`, `left`, and `right` after growing the children.
- In `best_split_hist`, `np.cumsum` of the gradient histogram gives $G_L$ for every threshold at once; guard the division when `lam = 0` and a side is empty (the `min_child_weight` mask removes those splits anyway).
- In `grow_tree_hist`, `heapq` with tuples `(key, counter, ...)` gives the required tie-breaking for free.
- Boosting reuses the same binned training matrix every round; only `g` and `h` change.

## Stretch goals

- Add row subsampling (stochastic gradient boosting) and column subsampling to `gbm_fit` and measure their effect on test error.
- Implement LightGBM's histogram subtraction trick: compute the histogram of the smaller child and get the larger one as parent minus smaller, and time the speedup.
- Compute permutation feature importance for the boosted model and check that it identifies the five informative features of the Friedman dataset (lesson 03.07 returns to this).
