# Lab 01.08: optimization II

**Part 1** implements heavy-ball and Nesterov momentum and measures the speedup on an ill-conditioned quadratic: with condition number 100, plain gradient descent needs about 700 steps and tuned heavy ball fewer than 100.

**Part 2** implements Adam and AdamW from scratch and checks them against `torch.optim` to twelve decimal places.
You will also verify two properties that explain a lot about Adam's behavior: its first step is sign descent, and rescaling one coordinate's gradients does not change its path.

**Part 3** builds the pieces of Muon: the polar factor $UV^\top$ by SVD, the Newton-Schulz iteration that approximates it with matrix multiplications only, and one-step Shampoo, which turns out to compute the same thing.
You then implement Muon, check it against `torch.optim.Muon`, and race SGD with momentum, AdamW, and Muon on a small network learning a random "teacher" network.

**Part 4** implements evolution strategies, which estimate gradients from function values alone, and uses them to minimize a function whose gradient is zero almost everywhere.

Read lesson 01.08 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.08-optim2
```

The training race takes about 10 seconds.

## Hints

- In `heavy_ball` and `nesterov`, keep the previous iterate in a variable; at the first step it equals `x0`, so the momentum term is zero.
- In `AdamW.step`, use in-place operations (`mul_`, `add_`, `addcmul_`) on `self.m` and `self.v`, and compute the bias corrections from `self.t` after incrementing it. PyTorch adds `eps` after the square root.
- In `newton_schulz`, remember that `A = X @ X.T` is the small Gram matrix only when `X` is wide; that is the reason for transposing tall inputs.
- For `shampoo_direction`, `torch.linalg.eigh(M)` returns `(eigenvalues, eigenvectors)`, and $M^{-1/4} = Q \operatorname{diag}(w^{-1/4}) Q^\top$.
- `Muon` uses `torch.Tensor.lerp_`: `buf.lerp_(g, w)` sets `buf` to `buf + w * (g - buf)`.

## Stretch goals

- Plot the polynomial $s \mapsto as + bs^3 + cs^5$ for Muon's coefficients, composed with itself 5 times, on $[0, 1]$. Why does it not converge to 1 everywhere, and why is that acceptable?
- Tune the learning rate of each optimizer in the training race over a grid (say, factors of 2) and plot the final validation loss against the learning rate. Which optimizer is least sensitive to the learning rate?
- Implement Adafactor's factored second-moment estimate for a matrix parameter, and compare its memory use with Adam's.
