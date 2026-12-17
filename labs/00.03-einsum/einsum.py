"""Lab 00.03: build einsum and rearrange yourself.

Part 1: parse einsum specs and implement the definition directly with loops.
Part 2: a vectorized einsum (broadcasting plus a stride trick for diagonals),
        and a two-operand einsum that turns any contraction into one matmul.
Part 3: an einops-style rearrange.

You may not call np.einsum, np.einsum_path, np.tensordot, or einops anywhere
in this file; the tests check. Run the tests with:
    uv run pytest workspace/labs/00.03-einsum
"""

from __future__ import annotations

import itertools
import math
import string
from collections import Counter

import numpy as np
from numpy.lib.stride_tricks import as_strided

LETTERS = set(string.ascii_letters)


# ---------------------------------------------------------------------------
# Part 1: parsing and the definition
# ---------------------------------------------------------------------------


def parse(spec: str, ndims: list[int]) -> tuple[list[str], str]:
    """Split an einsum spec into its input terms and its output term.

    `ndims` gives the number of axes of each operand. Spaces are ignored.
      parse("ij,jk->ik", [2, 2]) == (["ij", "jk"], "ik")
    Without "->" (implicit mode), the output is every letter that appears
    exactly once across all inputs, in sorted order:
      parse("ij,jk", [2, 2]) == (["ij", "jk"], "ik")
      parse("ba", [2]) == (["ba"], "ab")      # implicit mode transposes!
    Raise ValueError if: the number of terms differs from len(ndims); a term has
    a character that is not an ASCII letter; a term's length differs from its
    operand's ndim; the output repeats a letter or uses a letter not in any input;
    or there is more than one "->".
    """
    raise NotImplementedError  # TODO


def index_sizes(inputs: list[str], operands: list[np.ndarray]) -> dict[str, int]:
    """Map each index letter to the size of the axes it labels.

    Raise ValueError if a letter labels axes of different sizes
    (for example "ij,jk" with shapes (2, 3) and (4, 5)).
    """
    raise NotImplementedError  # TODO


def einsum_loops(spec: str, *operands: np.ndarray) -> np.ndarray:
    """einsum straight from the definition: loop over every combination of index values.

    For each combination, multiply the selected entries of all operands and add the
    product into the output entry named by the output letters. Slow, but obviously
    correct: it is your reference for everything else. (itertools.product helps.)
    The result dtype should be np.result_type(*operands).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: a vectorized einsum
# ---------------------------------------------------------------------------


def take_diagonal(x: np.ndarray, axis1: int, axis2: int) -> np.ndarray:
    """A read-only VIEW of x in which axes axis1 and axis2 are replaced by their diagonal.

    The result has x.ndim - 1 axes: axis2 is removed, and position axis1 now indexes
    the diagonal. For example, for x of shape (3, 4, 3), take_diagonal(x, 0, 2) has
    shape (3, 4) and element [i, j] equal to x[i, j, i].
    Build it with as_strided (no copying, and do not call np.diagonal).
    Raise ValueError unless 0 <= axis1 < axis2 < x.ndim and the two axes have equal size.
    """
    raise NotImplementedError  # TODO


def einsum(spec: str, *operands: np.ndarray) -> np.ndarray:
    """A vectorized einsum with no loops over elements.

    Suggested plan:
      1. Parse, get sizes, and choose an order for all letters: output letters first.
      2. For each operand: collapse repeated letters with take_diagonal; transpose its
         axes into that order; reshape to insert size-1 axes for letters it lacks.
      3. Multiply all operands together (broadcasting does the rest).
      4. Sum over the non-output axes.
    Loops over operands and letters are fine; loops over array elements are not
    (the tests time it).
    """
    raise NotImplementedError  # TODO


def contract_pair(spec: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Two-operand einsum computed with a single batched matrix multiplication.

    Classify every letter:
      batch:      in a, in b, in the output
      contracted: in a, in b, not in the output
      free in a:  only in a (and in the output)
      free in b:  only in b (and in the output)
    A letter found in only one operand and not in the output can simply be summed
    away first. Then transpose and reshape a to (batch, free_a, contracted) and b to
    (batch, contracted, free_b), multiply with @, reshape, and transpose to the
    output order. This is how real einsum implementations reach fast matmul kernels.
    You may assume no letter repeats within a single operand (raise ValueError if one does).
    Do not build the broadcast product of the operands: the tests measure peak memory.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: rearrange
# ---------------------------------------------------------------------------


def parse_side(side: str) -> list[list[str]]:
    """Parse one side of a rearrange pattern into groups of axis names.

    parse_side("b (h w) c") == [["b"], ["h", "w"], ["c"]]
    parse_side("a () b")    == [["a"], [], ["b"]]   # () is an axis of size 1
    Names are Python identifiers. Raise ValueError on nested or unmatched
    parentheses, or on a token that is not a valid name.
    """
    raise NotImplementedError  # TODO


def rearrange(x: np.ndarray, pattern: str, **sizes: int) -> np.ndarray:
    """A subset of einops.rearrange: reorder, split, and merge axes.

    rearrange(x, "b c h w -> b h w c")                  # transpose
    rearrange(x, "b (h d) n -> b h n d", h=8)           # split an axis (d is inferred)
    rearrange(x, "b c (h p) (w q) -> b (h w) (p q c)", p=4, q=4)   # image to patches
    A group (a b) means a is the slower (outer) index and b the faster (inner) one,
    exactly as in a C-order reshape. Each name must appear exactly once on each side.
    In each input group at most one size may be unknown; infer it from the axis size.
    Raise ValueError on any inconsistency (wrong number of axes, names that differ
    between sides, sizes that do not divide or do not match, two unknowns in a group,
    or keyword sizes for names that are not in the pattern).
    Hint: reshape to one axis per name, transpose, reshape to the output groups.
    """
    raise NotImplementedError  # TODO
