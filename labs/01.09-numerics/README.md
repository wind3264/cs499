# Lab 01.09: numerical computing

**Part 1** takes floating point apart.
You will read the sign, exponent, and mantissa fields of an fp32 number, then write one function that rounds to any small float format: bf16, fp16, the two fp8 formats, and fp4.
The tests check it bit for bit against PyTorch's own conversions.
Then you will see a bf16 accumulator get permanently stuck when increments fall below half a unit in the last place, and watch stochastic rounding fix it.

**Part 2** implements the numerically stable building blocks that every ML framework relies on: log-sum-exp, softmax, cross-entropy from logits, Welford's one-pass variance, and compensated (Kahan) and pairwise summation.

**Part 3** simulates the block-scaled 4-bit formats used by current accelerators, MXFP4 and NVFP4, and compares them with scaling a whole tensor at once, on Gaussian data and on data with a few large outliers.

**Part 4** implements the conjugate gradient method and checks that its iteration count grows like $\sqrt{\kappa}$, and that it finishes in a handful of steps when the matrix has few distinct eigenvalues.

Read lesson 01.09 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.09-numerics
```

## Hints

- `np.floor(np.log2(a))` gives the binary exponent $e$ with $2^e \le a < 2^{e+1}$, exactly, for positive float64 values.
- In `round_to_format`, `a / step` is an exact operation, because `step` is a power of two; all the rounding happens in `np.round`.
- `stochastic_round` uses the same grid: with `lo = np.floor(a / step)`, round up with probability `a / step - lo`.
- In `kahan_sum_f32`, the compensation is `c = (t - s) - y`: the part of `y` that did not make it into `t`. Wrap every intermediate in `np.float32`, or NumPy will silently promote to float64.
- For conjugate gradient, keep `r @ r` from the previous iteration; you need it for both the step size and the next search direction.

## Stretch goals

- Train the spirals MLP from lab 01.02 with every matrix multiplication's inputs rounded to fp8_e4m3 (per tensor), and then with MXFP4. How much does accuracy drop?
- Apply a random orthogonal rotation (for example, a normalized Hadamard matrix) to the outlier data before NVFP4 quantization and rotate back afterwards. What happens to the error, and why? (This is the trick behind QuaRot and the NVFP4 training recipe.)
- Implement preconditioned conjugate gradient with a diagonal (Jacobi) preconditioner, and find a matrix where it helps a lot.
