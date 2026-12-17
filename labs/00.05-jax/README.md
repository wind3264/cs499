# Lab 00.05: JAX fundamentals

You will rebuild the small training pipeline from lab 00.04 in JAX's style: pure functions, explicit random keys, parameters as plain nested data, and transformations (`grad`, `jit`, `vmap`, `lax.scan`) applied to functions.

**Part 1:** dropout with an explicit key, MLP parameters as a pytree (a list of dicts), and a norm over a whole pytree.

**Part 2:** a loss, a jittable SGD step, and **per-example gradients** with `vmap`, used to implement the gradient clipping at the heart of differentially private training.
In PyTorch, per-example gradients take real effort; here they take one line.

**Part 3:** control flow that works under tracing: a piecewise function with no Python `if`, and a recurrent network written with `lax.scan`.

**Part 4:** Adam as a pure function on pytrees, checked step for step against `torch.optim.Adam`, then a full training run on the spirals.

Read lesson 00.05 first.

## Running the tests

```sh
uv run pytest workspace/labs/00.05-jax
```

## Hints

- Never use a key twice. `k1, k2 = jax.random.split(key)` gives two fresh keys; `jax.random.split(key, n)` gives `n`.
- `jax.tree.map(f, tree1, tree2)` applies `f` leaf by leaf to trees with the same structure, and `jax.tree.leaves(tree)` lists the leaves.
- For per-example gradients, write a function that computes the gradient for one example (as a batch of size 1, `x[None]`), then `vmap` it with `in_axes=(None, 0, 0)`: do not map over the parameters, map over `x` and `y`.
- A Python `if x > 0` fails under `jit` because `x` has no value yet during tracing. `jnp.where` evaluates both branches and picks elementwise.
- `lax.scan(step, init, xs)` calls `step(carry, x)` for each row of `xs`; `step` returns `(new_carry, output)`, and `scan` stacks the outputs.
- Adam's step counter can live in the state as a JAX integer; `b1 ** t` works with a traced `t`.
- `jax.jit` compiles once per input shape and dtype. In `fit`, close over the dataset and pass only what changes (params, state, key).

## Stretch goals

- Time `per_example_grads` against a Python loop over examples for a batch of 256, with and without `jit`.
- Add noise to `clipped_mean_grad` to complete one step of DP-SGD (Abadi et al., 2016): add Gaussian noise with standard deviation `sigma * max_norm / N` to the averaged gradient.
- Use `jax.make_jaxpr` on your `fit` step and find the operations that come from `adam_update`.
