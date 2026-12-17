"""Reference solution for lab 00.02."""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import as_strided

# ---------------------------------------------------------------------------
# Part 1: the machinery
# ---------------------------------------------------------------------------


def contiguous_strides(shape: tuple[int, ...], itemsize: int, order: str = "C") -> tuple[int, ...]:
    strides = [0] * len(shape)
    step = itemsize
    # Walk from the fastest-varying axis to the slowest.
    axes = range(len(shape) - 1, -1, -1) if order == "C" else range(len(shape))
    for axis in axes:
        strides[axis] = step
        step *= shape[axis]
    return tuple(strides)


def element_offset(index: tuple[int, ...], strides: tuple[int, ...]) -> int:
    return sum(i * s for i, s in zip(index, strides))


def broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    ndim = max((len(s) for s in shapes), default=0)
    result = []
    for axis in range(-ndim, 0):
        sizes = {s[axis] for s in shapes if len(s) >= -axis} - {1}
        if len(sizes) > 1:
            raise ValueError(f"shapes {shapes} are not broadcastable (axis {axis}: sizes {sorted(sizes)})")
        result.append(sizes.pop() if sizes else 1)
    return tuple(result)


def broadcast_to(a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    a = np.asarray(a)
    shape = tuple(shape)
    if len(shape) < a.ndim or broadcast_shapes(a.shape, shape) != shape:
        raise ValueError(f"cannot broadcast {a.shape} to {shape}")
    # New leading axes, and axes of length 1 being stretched, re-read the same memory: stride 0.
    padded_shape = (1,) * (len(shape) - a.ndim) + a.shape
    padded_strides = (0,) * (len(shape) - a.ndim) + a.strides
    strides = tuple(0 if n == 1 else st for n, st in zip(padded_shape, padded_strides))
    return as_strided(a, shape=shape, strides=strides, writeable=False)


def sliding_windows(a: np.ndarray, w: int) -> np.ndarray:
    a = np.asarray(a)
    if not 1 <= w <= len(a):
        raise ValueError(f"window width {w} must be between 1 and {len(a)}")
    (s,) = a.strides
    # Moving to the next window and moving to the next element within a window are both one element over.
    return as_strided(a, shape=(len(a) - w + 1, w), strides=(s, s), writeable=False)


# ---------------------------------------------------------------------------
# Part 2: vectorized operations
# ---------------------------------------------------------------------------


def pairwise_sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    x2 = (X * X).sum(axis=1)[:, None]  # (N, 1)
    y2 = (Y * Y).sum(axis=1)[None, :]  # (1, M)
    D = x2 + y2 - 2.0 * (X @ Y.T)  # (N, M); the matmul does the heavy lifting
    return np.maximum(D, 0.0)


def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    # If a whole slice is -inf, m is -inf and x - m would be nan; shift by 0 instead.
    m = np.where(np.isfinite(m), m, 0.0)
    with np.errstate(divide="ignore"):  # log(0) = -inf is the right answer for all -inf slices
        out = np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True)) + m
    return out if keepdims else np.squeeze(out, axis=axis)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    z = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return z / z.sum(axis=axis, keepdims=True)


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    return np.eye(num_classes, dtype=np.float64)[labels]


def segment_sum(values: np.ndarray, segment_ids: np.ndarray, num_segments: int) -> np.ndarray:
    out = np.zeros((num_segments,) + values.shape[1:], dtype=values.dtype)
    # Unlike out[ids] += values, add.at is unbuffered: repeated ids accumulate.
    np.add.at(out, segment_ids, values)
    return out


def conv1d(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return sliding_windows(x, len(k)) @ k


def batched_gather(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    batch = np.arange(x.shape[0])[:, None]  # (B, 1) broadcasts against idx (B, K)
    return x[batch, idx]
