# Lab 01.02: automatic differentiation from scratch

You will build both modes of automatic differentiation and use them for real work.

**Part 1** implements forward mode with dual numbers: every number carries its derivative along with it, and one forward pass computes one Jacobian-vector product.

**Part 2** implements reverse mode on NumPy arrays: a `Tensor` that records how it was computed, a topological sort, and a backward sweep that accumulates gradients, including the broadcasting rules that trip everyone up.

**Part 3** writes fused operations with hand-derived backward passes (softmax cross-entropy and layer norm, derived in the lesson), then trains a three-layer network on the spirals from lab 00.04 with nothing but your engine.

**Part 4** computes Hessian-vector products by differentiating twice with PyTorch, and uses them to estimate the trace of a Hessian without ever forming it.

Read lesson 01.02 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.02-autodiff
```

## Hints

- For `Dual`, write the rules on paper first: $(a + a'\varepsilon)(b + b'\varepsilon) = ab + (a'b + ab')\varepsilon$ because $\varepsilon^2 = 0$.
- `Dual.lift` and `Tensor.lift` wrap plain numbers so that `x * 3` and `3 * x` work.
- In `unbroadcast`, first sum away the extra leading axes, then sum (with `keepdims=True`) over every axis where the target has size 1 but the gradient does not.
- Each operation's `backward_fn` is a closure: it can use arrays saved during the forward pass. Return a tuple with one gradient per parent, in the order of `parents`.
- For the topological sort, a depth-first search that appends a node after all its parents works. The deep-chain test builds a graph 500 levels deep, which is fine for Python's default recursion limit of 1000; an explicit stack avoids the limit entirely.
- If `train_spirals` stalls near 33% or 50% accuracy, check your initialization scale and the learning rate; 2000 full-batch steps at a learning rate around 0.5 to 1 are enough.
- For `hvp`, `torch.autograd.grad(outputs, inputs, grad_outputs=v)` computes a vector-Jacobian product $v^\top J$ without forming $J$.

## Stretch goals

- Add `tanh`, `reshape`, and `sum(axis=...)` to `Tensor`, and a `mean` built from them.
- Add a second-order capability to your own engine: make `backward_fn` build Tensors instead of arrays, so the backward pass is itself differentiable. Use it to compute a Hessian-vector product without PyTorch.
- Rewrite `Dual` to carry a vector of tangents (one per input), so one forward pass computes a whole gradient. How does its cost compare with reverse mode as the number of inputs grows?
