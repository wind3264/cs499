# Lab 04.04: regularization

**Part 1** writes the common regularizers as plain functions: inverted dropout, stochastic depth (drop path), label smoothing, random circular shifts as data augmentation, and mixup.
One test checks a fact from the lesson by Monte Carlo: for a linear model, dropout on the inputs is the same, in expectation, as a ridge penalty weighted by each feature's scale.

**Part 2** writes a training loop that combines them, then uses it on a small dataset of 1-D signals (a class-specific bump at a random position, plus noise).
The tests check three things from the lesson: a network memorizes random labels perfectly, the right data augmentation beats generic regularizers by a wide margin, and label smoothing lowers the model's confidence.

Read lesson 04.04 first.

## Running the tests

```sh
uv run pytest workspace/labs/04.04-regularization
```

The suite takes about 15 seconds.

## Hints

- Use `torch.rand(..., generator=gen)` and `torch.randint(..., generator=gen)` exactly as the docstrings describe, so the tests can reproduce your random draws.
- For `random_shift`, build an index matrix of shape `(n, L)` and use `X.gather(1, idx)`; `torch.roll` is fine for checking, but it shifts every row by the same amount.
- In `train`, build soft targets with `F.one_hot(yb, K).float()`; the given `soft_cross_entropy` takes them directly, so label smoothing and mixup need no special loss.
- Switch to `model.eval()` and `torch.no_grad()` for the per-epoch measurements, and back to `model.train()` before the next epoch, or dropout stays on (or off) at the wrong time.

## Stretch goals

- Sweep the training-set size from 100 to 5,000 with and without augmentation, and plot validation accuracy against size.
- Train on labels where 30% are randomized and plot training and validation accuracy per epoch. When does early stopping help most?
- Add drop path to the residual network of lab 04.03 and measure its effect on a deeper network.
