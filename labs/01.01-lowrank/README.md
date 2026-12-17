# Lab 01.01: low-rank structure

**Part 1** computes singular values by power iteration, checks the Eckart-Young theorem numerically, measures how much of a matrix's "energy" a few singular values capture, and implements the randomized SVD of Halko, Martinsson, and Tropp, which is how very large matrices are factored in practice.

**Part 2** fits a LoRA update: a rank-$r$ product $BA$, initialized the way LoRA initializes it, trained with Adam to approximate a target change $\Delta$.
Gradient descent on the factored form reaches the same error as the truncated SVD, the best possible.

**Part 3** multiplies by and solves with Kronecker products without forming them, using the identity $(A \otimes B)\,\mathrm{vec}(X) = \mathrm{vec}(B X A^\top)$.
This is what makes second-order optimizers such as K-FAC and Shampoo affordable.

Read lesson 01.01 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.01-lowrank
```

## Hints

- Power iteration converges at a rate set by $\sigma_2 / \sigma_1$; the test matrix has a clear gap, so 500 iterations are plenty.
- `np.linalg.svd(A, full_matrices=False)` returns `U, s, Vt` with `s` sorted from largest to smallest; `(U[:, :k] * s[:k]) @ Vt[:k]` rebuilds the truncated product.
- By Eckart-Young, the rank-$k$ error in Frobenius norm is $\sqrt{\sum_{i > k} \sigma_i^2}$.
- In `randomized_svd`, `np.linalg.qr(Y)` returns `(Q, R)`; you only need `Q`.
- For LoRA, use `torch.optim.Adam([A, B], lr=lr)` and the loss `((B @ A - target) ** 2).sum()`.
  With $B = 0$ at the start, the gradient with respect to $A$ is zero at step 0, but not the gradient with respect to $B$.
- `vec` stacks columns (Fortran order). Work out the identity on a $2 \times 2$ example by hand before coding it.

## Stretch goals

- Plot the singular values of a weight matrix from a trained network (for example, the first layer of your spirals model from lab 00.04) next to those of a random matrix of the same shape. Is the trained matrix closer to low rank?
- Fine-tune the spirals model from lab 00.04 on a rotated version of the data, then compute the SVD of the change $W_\text{after} - W_\text{before}$ in each layer. How much of the change is captured by rank 1? Rank 4?
- Implement Shampoo's preconditioner for one matrix parameter: keep $L = \sum G G^\top$ and $R = \sum G^\top G$, and precondition with $L^{-1/4} G R^{-1/4}$.
