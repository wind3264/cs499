"""Reference solution for lab 00.03."""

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
    spec = spec.replace(" ", "")
    if "->" in spec:
        lhs, out = spec.split("->")  # more than one arrow raises ValueError here
    else:
        lhs, out = spec, None
    inputs = lhs.split(",")
    if len(inputs) != len(ndims):
        raise ValueError(f"spec has {len(inputs)} inputs but {len(ndims)} operands were given")
    for term, ndim in zip(inputs, ndims):
        if not set(term) <= LETTERS:
            raise ValueError(f"invalid characters in {term!r}")
        if len(term) != ndim:
            raise ValueError(f"{term!r} has {len(term)} indices but the operand has {ndim} axes")
    if out is None:
        counts = Counter("".join(inputs))
        out = "".join(sorted(c for c, n in counts.items() if n == 1))
    elif not set(out) <= set("".join(inputs)) or len(set(out)) != len(out):
        raise ValueError(f"bad output {out!r}")
    return inputs, out


def index_sizes(inputs: list[str], operands: list[np.ndarray]) -> dict[str, int]:
    sizes: dict[str, int] = {}
    for term, op in zip(inputs, operands):
        for c, n in zip(term, op.shape):
            if sizes.setdefault(c, n) != n:
                raise ValueError(f"index {c!r} has sizes {sizes[c]} and {n}")
    return sizes


def einsum_loops(spec: str, *operands: np.ndarray) -> np.ndarray:
    operands = [np.asarray(op) for op in operands]
    inputs, out = parse(spec, [op.ndim for op in operands])
    sizes = index_sizes(inputs, operands)
    letters = sorted(sizes)
    result = np.zeros([sizes[c] for c in out], dtype=np.result_type(*operands))
    for values in itertools.product(*(range(sizes[c]) for c in letters)):
        idx = dict(zip(letters, values))
        term = 1
        for t, op in zip(inputs, operands):
            term = term * op[tuple(idx[c] for c in t)]
        result[tuple(idx[c] for c in out)] += term
    return result


# ---------------------------------------------------------------------------
# Part 2: a vectorized einsum
# ---------------------------------------------------------------------------


def take_diagonal(x: np.ndarray, axis1: int, axis2: int) -> np.ndarray:
    if not 0 <= axis1 < axis2 < x.ndim:
        raise ValueError("need 0 <= axis1 < axis2 < x.ndim")
    if x.shape[axis1] != x.shape[axis2]:
        raise ValueError("diagonal axes must have the same size")
    shape, strides = list(x.shape), list(x.strides)
    # Stepping along the diagonal steps along both axes at once.
    strides[axis1] += strides[axis2]
    del shape[axis2], strides[axis2]
    return as_strided(x, shape=shape, strides=strides, writeable=False)


def einsum(spec: str, *operands: np.ndarray) -> np.ndarray:
    operands = [np.asarray(op) for op in operands]
    inputs, out = parse(spec, [op.ndim for op in operands])
    sizes = index_sizes(inputs, operands)
    # Output letters first, then the letters that get summed.
    letters = list(out) + sorted(set(sizes) - set(out))
    total = None
    for term, op in zip(inputs, operands):
        term = list(term)
        # A letter repeated within one operand means "take the diagonal".
        while len(set(term)) < len(term):
            c = next(c for c in term if term.count(c) > 1)
            p = term.index(c)
            q = term.index(c, p + 1)
            op = take_diagonal(op, p, q)
            del term[q]
        # Put this operand's axes in `letters` order, with size-1 axes for letters it lacks.
        order = sorted(range(len(term)), key=lambda i: letters.index(term[i]))
        op = op.transpose(order).reshape([sizes[c] if c in term else 1 for c in letters])
        total = op if total is None else total * op
    return total.sum(axis=tuple(range(len(out), len(letters))))


def contract_pair(spec: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a), np.asarray(b)
    (ta, tb), out = parse(spec, [a.ndim, b.ndim])
    if len(set(ta)) < len(ta) or len(set(tb)) < len(tb):
        raise ValueError("repeated index within one operand is not supported here")
    sizes = index_sizes([ta, tb], [a, b])

    # Letters in only one operand and not in the output can be summed away up front.
    a, ta = _sum_private(a, ta, tb, out)
    b, tb = _sum_private(b, tb, ta, out)

    batch = [c for c in ta if c in tb and c in out]
    contracted = [c for c in ta if c in tb and c not in out]
    free_a = [c for c in ta if c not in tb]
    free_b = [c for c in tb if c not in ta]

    def size(group):
        return math.prod(sizes[c] for c in group)

    A = a.transpose([ta.index(c) for c in batch + free_a + contracted])
    A = A.reshape(size(batch), size(free_a), size(contracted))
    B = b.transpose([tb.index(c) for c in batch + contracted + free_b])
    B = B.reshape(size(batch), size(contracted), size(free_b))
    C = (A @ B).reshape([sizes[c] for c in batch + free_a + free_b])
    order = batch + free_a + free_b
    return C.transpose([order.index(c) for c in out])


def _sum_private(x: np.ndarray, term: str, other: str, out: str) -> tuple[np.ndarray, str]:
    axes = tuple(i for i, c in enumerate(term) if c not in other and c not in out)
    kept = "".join(c for c in term if c in other or c in out)
    return x.sum(axis=axes), kept


# ---------------------------------------------------------------------------
# Part 3: rearrange
# ---------------------------------------------------------------------------


def parse_side(side: str) -> list[list[str]]:
    groups: list[list[str]] = []
    group: list[str] | None = None
    for tok in side.replace("(", " ( ").replace(")", " ) ").split():
        if tok == "(":
            if group is not None:
                raise ValueError("nested parentheses")
            group = []
        elif tok == ")":
            if group is None:
                raise ValueError("unmatched ')'")
            groups.append(group)
            group = None
        elif tok.isidentifier():
            if group is None:
                groups.append([tok])
            else:
                group.append(tok)
        else:
            raise ValueError(f"bad axis name {tok!r}")
    if group is not None:
        raise ValueError("unmatched '('")
    return groups


def rearrange(x: np.ndarray, pattern: str, **sizes: int) -> np.ndarray:
    x = np.asarray(x)
    lhs, rhs = pattern.split("->")
    left, right = parse_side(lhs), parse_side(rhs)
    lnames = [n for g in left for n in g]
    rnames = [n for g in right for n in g]
    if len(set(lnames)) != len(lnames) or sorted(lnames) != sorted(rnames):
        raise ValueError("each axis name must appear exactly once on each side")
    if not set(sizes) <= set(lnames):
        raise ValueError(f"unknown axis names {set(sizes) - set(lnames)}")
    if len(left) != x.ndim:
        raise ValueError(f"pattern has {len(left)} input axes but x has {x.ndim}")
    known = dict(sizes)
    for group, n in zip(left, x.shape):
        unknown = [m for m in group if m not in known]
        product = math.prod(known[m] for m in group if m in known)
        if len(unknown) > 1:
            raise ValueError(f"cannot infer more than one size in group {group}")
        if unknown:
            if product == 0 or n % product:
                raise ValueError(f"axis of size {n} cannot be split as {group}")
            known[unknown[0]] = n // product
        elif product != n:
            raise ValueError(f"group {group} has size {product}, but the axis has size {n}")
    x = x.reshape([known[m] for m in lnames])
    x = x.transpose([lnames.index(m) for m in rnames])
    return x.reshape([math.prod(known[m] for m in g) for g in right])
