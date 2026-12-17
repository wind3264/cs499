"""Reference solution for lab 01.09."""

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
    bits = int(np.array(x, dtype=np.float32).view(np.uint32))
    return bits >> 31, (bits >> 23) & 0xFF, bits & 0x7FFFFF


def compose_fp32(sign: int, exponent: int, mantissa: int) -> float:
    bits = np.array((sign << 31) | (exponent << 23) | mantissa, dtype=np.uint32)
    return float(bits.view(np.float32))


def _grid_step(a: np.ndarray, exp_bits: int, man_bits: int) -> np.ndarray:
    emin = 2 - 2 ** (exp_bits - 1)  # 1 - bias
    e = np.floor(np.log2(np.where(a > 0, a, 1.0)))
    return 2.0 ** (np.maximum(e, emin) - man_bits)


def round_to_format(x, exp_bits: int, man_bits: int, max_value: float) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    step = _grid_step(a, exp_bits, man_bits)
    return np.sign(x) * np.minimum(np.round(a / step) * step, max_value)


def stochastic_round(x, exp_bits: int, man_bits: int, max_value: float, rng: np.random.Generator) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    a = np.abs(x)
    step = _grid_step(a, exp_bits, man_bits)
    lo = np.floor(a / step)
    up = rng.random(a.shape) < (a / step - lo)
    return np.sign(x) * np.minimum((lo + up) * step, max_value)


def accumulate(increments: np.ndarray, start: float, fmt: str, stochastic: bool, rng: np.random.Generator) -> float:
    e, m, mx = FORMATS[fmt]
    acc = start
    for d in increments:
        acc = float(stochastic_round(acc + d, e, m, mx, rng) if stochastic else round_to_format(acc + d, e, m, mx))
    return acc


# ---------------------------------------------------------------------------
# Part 2: stable primitives
# ---------------------------------------------------------------------------


def logsumexp(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return np.squeeze(m, axis) + np.log(np.sum(np.exp(x - m), axis=axis))


def log_softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x - np.expand_dims(logsumexp(x, axis), axis)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return np.exp(log_softmax(x, axis))


def cross_entropy(logits: np.ndarray, targets: np.ndarray) -> float:
    lp = log_softmax(logits, -1)
    return float(-np.mean(lp[np.arange(len(targets)), targets]))


def naive_variance(xs: np.ndarray) -> float:
    """E[x^2] - E[x]^2, the textbook one-pass formula. (Given.)"""
    xs = np.asarray(xs, dtype=np.float64)
    return float(np.mean(xs**2) - np.mean(xs) ** 2)


def welford(xs) -> tuple[float, float]:
    mean, m2 = 0.0, 0.0
    for n, x in enumerate(xs, start=1):
        delta = x - mean
        mean += delta / n
        m2 += delta * (x - mean)
    return mean, m2 / n


def naive_sum_f32(xs: np.ndarray) -> float:
    """Left-to-right summation in float32. (Given.)"""
    s = np.float32(0)
    for x in xs.astype(np.float32):
        s = np.float32(s + x)
    return float(s)


def kahan_sum_f32(xs: np.ndarray) -> float:
    s, c = np.float32(0), np.float32(0)
    for x in xs.astype(np.float32):
        y = np.float32(x - c)
        t = np.float32(s + y)
        c = np.float32(np.float32(t - s) - y)
        s = t
    return float(s)


def pairwise_sum_f32(xs: np.ndarray) -> float:
    xs = xs.astype(np.float32)
    while len(xs) > 1:
        if len(xs) % 2:
            xs = np.append(xs, np.float32(0))
        xs = (xs[0::2] + xs[1::2]).astype(np.float32)
    return float(xs[0]) if len(xs) else 0.0


# ---------------------------------------------------------------------------
# Part 3: block-scaled formats
# ---------------------------------------------------------------------------


def quantize_per_tensor(x: np.ndarray, fmt: str) -> np.ndarray:
    e, m, mx = FORMATS[fmt]
    amax = np.max(np.abs(x))
    scale = amax / mx if amax > 0 else 1.0
    return round_to_format(x / scale, e, m, mx) * scale


def quantize_mxfp4(x: np.ndarray, block: int = 32) -> np.ndarray:
    e, m, mx = FORMATS["fp4_e2m1"]
    blocks = x.reshape(-1, block)
    amax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scale = 2.0 ** (np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2)  # E8M0; FP4's largest exponent is 2
    return (round_to_format(blocks / scale, e, m, mx) * scale).reshape(x.shape)


def quantize_nvfp4(x: np.ndarray, block: int = 16) -> np.ndarray:
    e, m, mx = FORMATS["fp4_e2m1"]
    se, sm, smx = FORMATS["fp8_e4m3"]
    amax = np.max(np.abs(x))
    tensor_scale = amax / (mx * smx) if amax > 0 else 1.0
    blocks = x.reshape(-1, block) / tensor_scale
    bamax = np.max(np.abs(blocks), axis=1, keepdims=True)
    scale = round_to_format(bamax / mx, se, sm, smx)
    scale = np.where(scale > 0, scale, 1.0)
    return (round_to_format(blocks / scale, e, m, mx) * scale * tensor_scale).reshape(x.shape)


def relative_error(x: np.ndarray, q: np.ndarray) -> float:
    """||x - q|| / ||x||. (Given.)"""
    return float(np.linalg.norm(x - q) / np.linalg.norm(x))


# ---------------------------------------------------------------------------
# Part 4: conjugate gradient
# ---------------------------------------------------------------------------


def conjugate_gradient(matvec, b: np.ndarray, tol: float = 1e-10, max_iter: int | None = None):
    x = np.zeros_like(b, dtype=float)
    r = b.astype(float).copy()
    p = r.copy()
    rr = r @ r
    max_iter = max_iter or 10 * len(b)
    bnorm = np.linalg.norm(b)
    for k in range(max_iter):
        if np.sqrt(rr) <= tol * bnorm:
            return x, k
        Ap = matvec(p)
        alpha = rr / (p @ Ap)
        x += alpha * p
        r -= alpha * Ap
        rr_new = r @ r
        p = r + (rr_new / rr) * p
        rr = rr_new
    return x, max_iter
