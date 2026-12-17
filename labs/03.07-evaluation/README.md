# Lab 03.07: evaluation and practice

**Part 1** builds validation splits: k-fold, stratified, and expanding-window splits for time series.
Then it runs the classic leakage experiment: on data where the labels are pure noise, choosing features before cross-validation reports near-perfect accuracy, and choosing them inside each fold reports the truth.

**Part 2** implements the classification metrics: confusion counts, precision, recall, F1, the ROC curve and its area, and average precision.
You will see that ROC-AUC does not change when positives become rare, while average precision collapses.

**Part 3** is calibration.
You will measure the overconfidence of an overfit logistic regression with reliability bins, the expected calibration error, and the Brier score.
Then you will fix it with temperature scaling, Platt scaling, and isotonic regression, and correct a model trained on balanced data for deployment where positives are rare.

**Part 4** computes feature importance: permutation importance, and exact Shapley values by enumerating every coalition of features.

Read lesson 03.07 first.

## Running the tests

```sh
uv run pytest workspace/labs/03.07-evaluation
```

The suite takes a few seconds.

## Hints

- Ties matter for ranking metrics: treat a group of equal scores as a single threshold, or your ROC area will depend on the order of tied points. With ties handled correctly, the ROC area equals the Mann-Whitney statistic exactly.
- `np.bincount(bins, weights=p, minlength=n_bins)` gives per-bin sums in one call.
- Optimize the temperature over $\log T$, so the search cannot reach $T \le 0$.
- In pool adjacent violators, a merged block's value is the weighted mean of the two blocks it replaces, and a merge can create a new violation with the block before it, so keep merging in a loop.
- For Shapley values, compute $v(S)$ once for every coalition and store the results; each $\phi_j$ then only needs lookups.

## Stretch goals

- Plot reliability diagrams before and after temperature scaling.
- Repeat the leakage experiment with feature selection replaced by standardization computed on all of the data. Does that leak too, and how much?
- Implement Kernel SHAP (a weighted linear regression over sampled coalitions) and compare it with your exact values for $d = 10$.
