"""Lab 00.02: NumPy from the inside.

Part 1 rebuilds the machinery behind ndarrays (strides, broadcasting, views).
Part 2 is a set of everyday ML operations that must be written WITHOUT Python
loops or comprehensions: the tests check the source code of those functions.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/00.02-numpy
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import as_strided

# ---------------------------------------------------------------------------
# Part 1: the machinery
# ---------------------------------------------------------------------------


def contiguous_strides(shape: tuple[int, ...], itemsize: int, order: str = "C") -> tuple[int, ...]:
    """Byte strides of a contiguous array with this shape and element size.

    order="C" is row-major (last index varies fastest); order="F" is column-major
    (first index varies fastest). Example: shape (3, 4), itemsize 8, order "C" -> (32, 8).
    Loops are fine here.
    """
    raise NotImplementedError  # TODO


def element_offset(index: tuple[int, ...], strides: tuple[int, ...]) -> int:
    """Byte offset of the element at `index`, relative to the array's first element."""
    raise NotImplementedError  # TODO


def broadcast_shapes(*shapes: tuple[int, ...]) -> tuple[int, ...]:
    """The shape that arrays of the given shapes broadcast to.

    Raise ValueError if they are not compatible. Do not call np.broadcast_shapes
    (or any other NumPy broadcasting helper); implement the rule yourself. Loops are fine.
    """
    raise NotImplementedError  # TODO


def broadcast_to(a: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """A read-only VIEW of `a` broadcast to `shape`, without copying any data.

    Build it with `as_strided` (imported above): broadcast dimensions get stride 0.
    Raise ValueError if `a` cannot be broadcast to `shape`. Do not call np.broadcast_to.
    Pass writeable=False to as_strided, so the result cannot be written through.
    """
    raise NotImplementedError  # TODO


def sliding_windows(a: np.ndarray, w: int) -> np.ndarray:
    """All length-`w` windows of the 1-D array `a`, as a read-only view of shape (len(a) - w + 1, w).

    Row i is a[i : i + w]. No data may be copied: build it with `as_strided`.
    Do not call sliding_window_view. Raise ValueError if w < 1 or w > len(a).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: vectorized operations (no for/while loops, no comprehensions)
# ---------------------------------------------------------------------------


def pairwise_sq_dists(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """D[i, j] = ||X[i] - Y[j]||^2 for X of shape (N, d) and Y of shape (M, d).

    Must not allocate an (N, M, d) intermediate: the tests measure peak memory.
    Use ||x - y||^2 = ||x||^2 + ||y||^2 - 2 x.y, and clamp tiny negative results
    (from floating-point cancellation) to 0.
    """
    raise NotImplementedError  # TODO


def logsumexp(x: np.ndarray, axis: int = -1, keepdims: bool = False) -> np.ndarray:
    """log(sum(exp(x), axis)), computed without overflow even for entries like 1000.

    Must handle a slice that is entirely -inf (the answer is -inf, with no warnings or nan).
    """
    raise NotImplementedError  # TODO


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """exp(x) / sum(exp(x)) along `axis`, numerically stable."""
    raise NotImplementedError  # TODO


def one_hot(labels: np.ndarray, num_classes: int) -> np.ndarray:
    """float64 array of shape labels.shape + (num_classes,) with a single 1 per position."""
    raise NotImplementedError  # TODO


def segment_sum(values: np.ndarray, segment_ids: np.ndarray, num_segments: int) -> np.ndarray:
    """Sum the rows of `values` that share a segment id.

    values: shape (n, ...); segment_ids: int array of shape (n,) with entries in [0, num_segments).
    Returns shape (num_segments, ...) where out[s] = sum of values[i] over i with segment_ids[i] == s.
    Ids may repeat and need not be sorted. Watch out: out[ids] += values is wrong. Why?
    """
    raise NotImplementedError  # TODO


def conv1d(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    """'Valid' 1-D cross-correlation: out[i] = sum_j x[i + j] * k[j], for i in 0..len(x)-len(k).

    Use your sliding_windows and a single matrix-vector product.
    """
    raise NotImplementedError  # TODO


def batched_gather(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """For x of shape (B, N, D) and integer idx of shape (B, K): out[b, k] = x[b, idx[b, k]].

    Returns shape (B, K, D). (This is how, for example, a model looks up the
    vectors at chosen positions for every example in a batch.)
    """
    raise NotImplementedError  # TODO
