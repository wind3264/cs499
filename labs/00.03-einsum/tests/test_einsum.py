import ast
import inspect
import time
import tracemalloc

import einops
import numpy as np
import pytest

import einsum as E

RNG = np.random.default_rng(0)

# (spec, operand shapes): a catalog that exercises every feature.
CASES = [
    ("i->", [(5,)]),
    ("i,i->", [(5,), (5,)]),
    ("i,i->i", [(5,), (5,)]),
    ("i,j->ij", [(3,), (4,)]),
    ("ij->ji", [(3, 4)]),
    ("ij->j", [(3, 4)]),
    ("ij,j->i", [(3, 4), (4,)]),
    ("ij,jk->ik", [(3, 4), (4, 5)]),
    ("ij,jk", [(3, 4), (4, 5)]),
    ("ba", [(3, 4)]),
    ("ii->", [(4, 4)]),
    ("ii->i", [(4, 4)]),
    ("iij->j", [(3, 3, 2)]),
    ("ij,ij->ij", [(3, 4), (3, 4)]),
    ("bij,bjk->bik", [(2, 3, 4), (2, 4, 5)]),
    ("bhqd,bhkd->bhqk", [(2, 3, 4, 5), (2, 3, 6, 5)]),
    ("i,ij,j->", [(3,), (3, 4), (4,)]),
    ("ij,jk,kl->il", [(2, 3), (3, 4), (4, 5)]),
    ("abc,cd->dba", [(2, 3, 4), (4, 5)]),
    ("Ab,bA->", [(3, 4), (4, 3)]),
    ("i j , j k -> i k", [(2, 3), (3, 4)]),
]


def operands(shapes, integer=False):
    if integer:
        return [RNG.integers(-3, 4, size=s) for s in shapes]
    return [RNG.normal(size=s) for s in shapes]


def calls_in(fn):
    tree = ast.parse(inspect.getsource(fn))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            names.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
    return names


def test_no_library_einsum():
    src = inspect.getsource(E)
    tree = ast.parse(src)
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "einops" not in imported and "opt_einsum" not in imported and "torch" not in imported
    for fn in (E.einsum_loops, E.einsum, E.contract_pair, E.take_diagonal):
        bad = calls_in(fn) & {"einsum", "einsum_path", "tensordot", "diagonal"}
        assert not bad, f"{fn.__name__} calls {bad}"


# --- Part 1 --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "ndims", "expected"),
    [
        ("ij,jk->ik", [2, 2], (["ij", "jk"], "ik")),
        ("ij,jk", [2, 2], (["ij", "jk"], "ik")),
        ("ba", [2], (["ba"], "ab")),
        ("ii", [2], (["ii"], "")),
        ("i,i", [1, 1], (["i", "i"], "")),
        ("aB", [2], (["aB"], "Ba")),
        ("i j -> j i", [2], (["ij"], "ji")),
        ("->", [0], ([""], "")),
    ],
)
def test_parse(spec, ndims, expected):
    inputs, out = E.parse(spec, ndims)
    assert (list(inputs), out) == expected


@pytest.mark.parametrize(
    ("spec", "ndims"),
    [("ij,jk->ik", [2]), ("ij->i", [3]), ("i1->i", [2]), ("ij->ii", [2]), ("ij->k", [2]), ("ij->j->i", [2]), ("i.j", [2])],
)
def test_parse_errors(spec, ndims):
    with pytest.raises(ValueError):
        E.parse(spec, ndims)


def test_index_sizes():
    a, b = np.zeros((2, 3)), np.zeros((3, 4))
    assert E.index_sizes(["ij", "jk"], [a, b]) == {"i": 2, "j": 3, "k": 4}
    with pytest.raises(ValueError):
        E.index_sizes(["ij", "jk"], [a, np.zeros((5, 4))])


@pytest.mark.parametrize(("spec", "shapes"), CASES, ids=[c[0] for c in CASES])
def test_einsum_loops(spec, shapes):
    ops = operands(shapes, integer=True)
    np.testing.assert_array_equal(E.einsum_loops(spec, *ops), np.einsum(spec, *ops))


# --- Part 2 --------------------------------------------------------------------


@pytest.mark.parametrize(("shape", "a1", "a2"), [((4, 4), 0, 1), ((3, 5, 3), 0, 2), ((2, 4, 4), 1, 2), ((3, 2, 3, 2), 1, 3)])
def test_take_diagonal(shape, a1, a2):
    x = RNG.normal(size=shape)
    d = E.take_diagonal(x, a1, a2)
    expected = np.moveaxis(np.diagonal(x, axis1=a1, axis2=a2), -1, a1)
    np.testing.assert_array_equal(d, expected)
    assert np.shares_memory(d, x) and not d.flags.writeable


def test_take_diagonal_strided_input():
    x = np.arange(64.0).reshape(8, 8)[::2, 1::2]
    np.testing.assert_array_equal(E.take_diagonal(x, 0, 1), np.diagonal(x))


@pytest.mark.parametrize(("shape", "a1", "a2"), [((3, 4), 0, 1), ((3, 3), 1, 0), ((3, 3), 0, 0), ((3, 3), 0, 2)])
def test_take_diagonal_errors(shape, a1, a2):
    with pytest.raises(ValueError):
        E.take_diagonal(np.zeros(shape), a1, a2)


@pytest.mark.parametrize(("spec", "shapes"), CASES, ids=[c[0] for c in CASES])
def test_einsum(spec, shapes):
    ops = operands(shapes)
    np.testing.assert_allclose(E.einsum(spec, *ops), np.einsum(spec, *ops), atol=1e-12)


def test_einsum_is_vectorized():
    a, b = RNG.normal(size=(200, 200)), RNG.normal(size=(200, 200))
    start = time.perf_counter()
    out = E.einsum("ij,jk->ik", a, b)
    elapsed = time.perf_counter() - start
    np.testing.assert_allclose(out, a @ b)
    assert elapsed < 2.0, f"took {elapsed:.1f} s; this needs 8 million multiplications, which should not be Python-level"


PAIR_CASES = [c for c in CASES if c[0].count(",") == 1 and not any(len(set(t)) < len(t) for t in c[0].split("->")[0].replace(" ", "").split(","))]
PAIR_CASES += [
    ("ikjb,bjl->bkil", [(2, 3, 4, 5), (5, 4, 6)]),
    ("ij,jk->k", [(3, 4), (4, 5)]),
    ("ijx,jky->ikx", [(2, 3, 7), (3, 4, 2)]),
    ("bnd,de->bne", [(2, 3, 4), (4, 5)]),
]


@pytest.mark.parametrize(("spec", "shapes"), PAIR_CASES, ids=[c[0] for c in PAIR_CASES])
def test_contract_pair(spec, shapes):
    a, b = operands(shapes)
    np.testing.assert_allclose(E.contract_pair(spec, a, b), np.einsum(spec, a, b), atol=1e-12)


def test_contract_pair_rejects_repeats():
    with pytest.raises(ValueError):
        E.contract_pair("ii,i->i", np.zeros((3, 3)), np.zeros(3))


def test_contract_pair_uses_matmul_memory():
    a, b = RNG.normal(size=(16, 128, 128)), RNG.normal(size=(16, 128, 128))
    tracemalloc.start()
    out = E.contract_pair("bij,bjk->bik", a, b)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    np.testing.assert_allclose(out, a @ b)
    # The broadcast product would have 16 * 128**3 elements: 268 MB.
    assert peak < 20e6, f"peak memory {peak / 1e6:.0f} MB; route the contraction through @"


# --- Part 3 --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("side", "expected"),
    [("b (h w) c", [["b"], ["h", "w"], ["c"]]), ("a () b", [["a"], [], ["b"]]), ("(a b c)", [["a", "b", "c"]]), ("x1 y_2", [["x1"], ["y_2"]])],
)
def test_parse_side(side, expected):
    assert E.parse_side(side) == expected


@pytest.mark.parametrize("side", ["a (b (c d))", "a b)", "(a b", "a 1b", "a-b"])
def test_parse_side_errors(side):
    with pytest.raises(ValueError):
        E.parse_side(side)


REARRANGE = [
    ("b c h w -> b h w c", (2, 3, 4, 5), {}),
    ("b (h d) n -> b h n d", (2, 6, 4), {"h": 2}),
    ("b (h d) n -> b h n d", (2, 6, 4), {"d": 2}),
    ("b c (h p) (w q) -> b (h w) (p q c)", (2, 3, 8, 12), {"p": 4, "q": 4}),
    ("b h n d -> b n (h d)", (2, 3, 4, 5), {}),
    ("(a b) -> b a", (12,), {"a": 3}),
    ("a b c -> (c a) b", (2, 3, 4), {}),
    ("a b -> a () b", (2, 3), {}),
    ("a () b -> b a", (2, 1, 3), {}),
    ("(a b c) -> (c b a)", (24,), {"a": 2, "b": 3}),
]


@pytest.mark.parametrize(("pattern", "shape", "sizes"), REARRANGE, ids=[r[0] for r in REARRANGE])
def test_rearrange(pattern, shape, sizes):
    x = np.arange(np.prod(shape)).reshape(shape)
    np.testing.assert_array_equal(E.rearrange(x, pattern, **sizes), einops.rearrange(x, pattern, **sizes))


@pytest.mark.parametrize(
    ("pattern", "shape", "sizes"),
    [
        ("a b -> b a", (2, 3, 4), {}),
        ("a b -> a c", (2, 3), {}),
        ("a b -> a b b", (2, 3), {}),
        ("(a b) -> a b", (12,), {}),
        ("(a b) -> a b", (12,), {"a": 5}),
        ("(a b) -> a b", (12,), {"a": 3, "b": 5}),
        ("a b -> b a", (2, 3), {"c": 2}),
    ],
)
def test_rearrange_errors(pattern, shape, sizes):
    with pytest.raises(ValueError):
        E.rearrange(np.zeros(shape), pattern, **sizes)
