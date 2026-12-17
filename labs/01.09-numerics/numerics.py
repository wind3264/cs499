"""Lab 01.09: numerical computing.

Part 1: floating-point formats - take an fp32 number apart, simulate any small float format (bf16, fp16,
        fp8, fp4) with round-to-nearest-even, and see why stochastic rounding matters for accumulation.
Part 2: stable primitives - log-sum-exp, softmax, cross-entropy, Welford variance, Kahan and pairwise sums.
Part 3: block-scaled formats - per-tensor scaling versus MXFP4 and NVFP4, with and without outliers.
Part 4: conjugate gradient, and how its iteration count depends on the spectrum.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.09-numerics
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: floating-point formats
# ---------------------------------------------------------------------------

# (exponent bits, mantissa bits, largest finite value)
FORMATS = {
    "fp32": (8, 23, 3.4028234663852886e38),
    "bf16": (8, 7, 3.3895313892515355e38),
    "fp16": (5, 10, 65504.0),
    "fp8_e4m3": (4, 3, 448.0),
    "fp8_e5m2": (5, 2, 57344.0),
    "fp4_e2m1": (2, 1, 6.0),
}


def decompose_fp32(x: float) -> tuple[int, int, int]:
    """Return (sign, biased exponent, mantissa) of x stored as float32: the 1-, 8-, and 23-bit fields of
    its bit pattern. (Use np.array(x, dtype=np.float32).view(np.uint32).)
    """
    raise NotImplementedError  # TODO


def compose_fp32(sign: int, exponent: int, mantissa: int) -> float:
    """Inverse of decompose_fp32: build the float32 with these fields and return it as a Python float."""
    raise NotImplementedError  # TODO


def _grid_step(a: np.ndarray, exp_bits: int, man_bits: int) -> np.ndarray:
    """Spacing of the format's representable numbers at each |x| = a (a >= 0), as float64.

    With bias = 2^(exp_bits - 1) - 1, the smallest normal exponent is emin = 1 - bias. A number in
    [2^e, 2^(e+1)) has spacing 2^(e - man_bits); below 2^emin (the subnormal range) the spacing stays
    2^(emin - man_bits). Treat a = 0 as if it were 1 (any finite answer is fine there).
    """
    raise NotImplementedError  # TODO


def round_to_format(x, exp_bits: int, man_bits: int, max_value: float) -> np.ndarray:
    """Round x (any array of float64 values) to the nearest number representable in the format, ties to
    even, saturating at +-max_value instead of overflowing. Return float64. np.round rounds ties to even.
    """
    raise NotImplementedError  # TODO


def stochastic_round(x, exp_bits: int, man_bits: int, max_value: float, rng: np.random.Generator) -> np.ndarray:
    """Like round_to_format, but round |x| down or up to its two neighbors on the grid at random, rounding
    up with probability equal to the fractional distance (so the result is unbiased). Use rng.random.
    """
    raise NotImplementedError  # TODO


def accumulate(increments: np.ndarray, start: float, fmt: str, stochastic: bool, rng: np.random.Generator) -> float:
    """Starting from `start`, add each increment and round the running sum to format FORMATS[fmt] after every
    addition, with stochastic_round if `stochastic` else round_to_format. Return the final sum.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: stable primitives
# ---------------------------------------------------------------------------


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable log(sum(exp(x))) along `axis` (the axis is removed). Subtract the max first; handle
    a max of -inf (all entries -inf) without producing nan.
    """
    raise NotImplementedError  # TODO


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """x - logsumexp(x), keeping the axis."""
    raise NotImplementedError  # TODO


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Stable softmax along `axis`."""
    raise NotImplementedError  # TODO


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    """Mean over rows of -log softmax(logits)[target], computed stably from logits. logits has shape
    (n, classes) and targets has shape (n,) of integer class indices.
    """
    raise NotImplementedError  # TODO


def naive_variance(xs: np.ndarray) -> float:
    """E[x^2] - E[x]^2, the textbook one-pass formula. (Given.)"""
    xs = np.asarray(xs, dtype=np.float64)
    return float(np.mean(xs**2) - np.mean(xs) ** 2)


def welford(xs) -> tuple[float, float]:
    """Mean and population variance of the iterable xs in one pass with Welford's update:
    delta = x - mean; mean += delta / n; m2 += delta * (x - mean). Return (mean, m2 / n).
    """
    raise NotImplementedError  # TODO


def naive_sum_f32(xs: np.ndarray) -> float:
    """Left-to-right summation in float32. (Given.)"""
    s = np.float32(0)
    for x in xs.astype(np.float32):
        s = np.float32(s + x)
    return float(s)


def kahan_sum_f32(xs: np.ndarray) -> float:
    """Compensated (Kahan) summation, with every operation done in float32 (wrap each result in np.float32).
    Keep a running compensation c of the low-order bits lost so far and subtract it from the next term.
    """
    raise NotImplementedError  # TODO


def pairwise_sum_f32(xs: np.ndarray) -> float:
    """Pairwise summation in float32: repeatedly add adjacent pairs (padding with a zero when the length is
    odd) until one number is left.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: block-scaled formats
# ---------------------------------------------------------------------------


def quantize_per_tensor(x: np.ndarray, fmt: str) -> np.ndarray:
    """Scale x so that its largest magnitude maps to the format's max_value, round to the format, and scale
    back. Returns the dequantized array.
    """
    raise NotImplementedError  # TODO


def quantize_mxfp4(x: np.ndarray, block: int = 32) -> np.ndarray:
    """MXFP4 (OCP microscaling): split x into blocks of `block` consecutive values. Each block gets a
    power-of-two scale 2^(floor(log2(amax)) - 2) (FP4's largest exponent is 2), and its values divided by
    the scale are rounded to fp4_e2m1 (saturating). Return the dequantized array, same shape as x.
    """
    raise NotImplementedError  # TODO


def quantize_nvfp4(x: np.ndarray, block: int = 16) -> np.ndarray:
    """NVFP4: one float32 scale for the whole tensor, amax / (6 * 448), plus an FP8 E4M3 scale per block of 16:
    round_to_format(block_amax / 6) in fp8_e4m3, computed on the tensor-scaled values. Elements divided by
    both scales are rounded to fp4_e2m1. Return the dequantized array.
    """
    raise NotImplementedError  # TODO


def relative_error(x: np.ndarray, q: np.ndarray) -> float:
    """||x - q|| / ||x||. (Given.)"""
    return float(np.linalg.norm(x - q) / np.linalg.norm(x))


# ---------------------------------------------------------------------------
# Part 4: conjugate gradient
# ---------------------------------------------------------------------------


def conjugate_gradient(matvec, b: np.ndarray, tol: float = 1e-10, max_iter: int | None = None):
    """Solve A x = b for symmetric positive definite A, given only matvec(v) = A v. Start from x = 0.
    Stop when ||r|| <= tol * ||b|| (checked before each iteration) or after max_iter iterations (default
    10 * len(b)). Return (x, number of iterations performed).
    """
    raise NotImplementedError  # TODO

