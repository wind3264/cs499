# Lab 04.05: training in practice

**Part 1** covers two tools every training loop uses.
Gradient accumulation computes the gradient of a big batch from several small ones, so a batch that does not fit in memory can still be used.
Gradient clipping rescales all gradients together when their combined norm is too large.

**Part 2** is about low-precision arithmetic.
You will compute the spacing between neighboring numbers in float16, bfloat16, and float32, watch bfloat16 weights ignore every small update, and fix it with float32 master weights.
Then you will write mixed-precision training with dynamic loss scaling, and see float16 training fail completely when the gradients are small, and recover with loss scaling.

**Part 3** builds diagnostics and search: update-to-weight ratios, the learning-rate range test, random search over a log scale, and successive halving.

Read lesson 04.05 first.
Everything runs on CPU; PyTorch supports float16 and bfloat16 arithmetic there, just slowly.

## Running the tests

```sh
uv run pytest workspace/labs/04.05-practice
```

The suite takes about 20 seconds.

## Hints

- In `accumulated_grads`, call `backward()` once per micro-batch without zeroing in between; gradients add up in `p.grad`. Scale each micro-batch's mean loss by its share of the examples.
- `clip_grad_norm` must compute one norm over all parameters together, not one per parameter.
- For `spacing`, a normal float with `m` mantissa bits stores numbers `2^e * (1 + k / 2^m)`, so neighbors in `[2^e, 2^(e+1))` are `2^(e - m)` apart.
- In `mixed_precision_train`, read the scale before calling `scaler.update`, because the update may change it.
- In `successive_halving`, `sorted(range(n), key=...)` is stable, so ties keep their original order.

## Stretch goals

- Train the post-norm network of lab 04.03 at the learning rate where it diverged, with linear warmup over 50 and 200 steps.
- Make `mixed_precision_train` count the fraction of gradient entries that are exactly zero in float16 with and without loss scaling, as a function of `loss_multiplier`.
- Run the learning-rate range test for SGD and for Adam on the same network and compare the ranges.
