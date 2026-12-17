# Lab 04.03: normalization and residual connections

**Part 1** builds normalization layers by hand.
You will write training-mode batch normalization with its closed-form backward pass, a `BatchNorm` module with running statistics that matches `nn.BatchNorm1d`, and LayerNorm and RMSNorm.
Then you will check two facts from the lesson: a normalized layer's weights are scale-invariant (their gradient is orthogonal to them and shrinks as they grow), and batch normalization with a batch of two passes no gradient at all.

**Part 2** builds residual blocks in three arrangements: no residual, pre-norm, and post-norm.
You will measure how the residual stream grows with depth and how much gradient reaches each block at initialization.

**Part 3** (in the tests) trains 16-block networks to see which arrangements learn at all.

Read lesson 04.03 first.

## Running the tests

```sh
uv run pytest workspace/labs/04.03-norm
```

The suite takes about 20 seconds; the training test is the slow one.

## Hints

- Normalize over dimension 0 for BatchNorm and over the last dimension for LayerNorm and RMSNorm, and use the biased variance (`unbiased=False`) for normalizing.
- `BatchNorm` must update its running statistics without recording gradients. `tensor.lerp_(target, w)` computes `tensor + w * (target - tensor)` in place. PyTorch stores the unbiased variance in `running_var`, so match it.
- Check `self.training` to choose between batch and running statistics; `model.train()` and `model.eval()` set it on every submodule.
- In `Block.forward`, the branch is `self.branch(...)` and the normalization is `self.norm(...)`; only where they are applied differs between the three arrangements.

## Stretch goals

- Add GroupNorm and compare it with BatchNorm at batch sizes 2, 8, and 128.
- Plot the gradient norm of each block at initialization for pre-norm and post-norm networks of depth 8, 32, and 128.
- Train the post-norm network at the learning rate where it diverges, but with a linear warmup over the first 100 steps. Does warmup rescue it?
