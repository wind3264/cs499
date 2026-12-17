# Lab 00.04: PyTorch fundamentals

Three parts, each covering one layer of how PyTorch code works.

**Part 1 (autograd).**
Write a finite-difference gradient checker, then two custom `torch.autograd.Function`s with hand-written backward passes: a numerically stable log-sum-exp, and rounding with a "straight-through" gradient.
You will verify the first with your own checker idea and with `torch.autograd.gradcheck`.

**Part 2 (modules).**
Write your own `Linear` layer with `nn.Parameter`s and PyTorch's default initialization, and an `MLP` built from it with ReLU and dropout.
The tests check that every parameter is registered and that dropout behaves differently in training and evaluation mode.

**Part 3 (the training loop).**
Write a reproducible `DataLoader`, one training epoch, and an evaluation function, then train a classifier on a toy "spirals" dataset to at least 95% validation accuracy.
The tests catch the classic training-loop bugs: stale gradients, wrong loss averaging, forgetting `eval()` or `no_grad()`, and not restoring the model's mode.

Read lesson 00.04 first.

## Running the tests

```sh
uv run pytest workspace/labs/00.04-pytorch
```

The `fit` test trains a real model, so it takes 10 to 30 seconds; use `-k "not fit"` while working on the other parts.

## Hints

- `numerical_grad`: modify one entry of a float64 copy at a time, and put it back afterwards. `x.view(-1)` gives a flat view whose writes go to `x`.
- `LogSumExp.backward`: you need $x$ and the output; save both. The gradient with respect to $x_i$ is $e^{x_i - \text{output}}$, which never overflows.
- `backward` receives the gradient of the loss with respect to the output (shape: `x.shape[:-1]`) and must return one of shape `x.shape`.
- `MLP`: a plain Python list of layers is invisible to `nn.Module`. Use `nn.ModuleList`.
- `make_loader`: `torch.utils.data.TensorDataset` wraps the pair of tensors; pass a seeded `torch.Generator` to the `DataLoader`.
- `evaluate`: `model.training` tells you the current mode, and `model.train(mode)` restores it.
- `fit`: if accuracy stalls around 33% or 60%, try a wider network, a larger learning rate with Adam, or more epochs. Plot the decision regions to see what the network has learned.

## Stretch goals

- Plot the decision regions of your trained model (evaluate it on a grid of points and color by the predicted class) with matplotlib.
- Time `fit` with `torch.set_num_threads(1)` and with the default. Explain the result (lesson 00.04, section 9).
- Replace Adam with plain SGD and find a learning rate and momentum that still reach 95%. How many more epochs does it need?
