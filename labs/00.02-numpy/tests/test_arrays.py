import ast
import inspect
import textwrap
import tracemalloc
import warnings

import numpy as np
import pytest

import arrays

RNG = np.random.default_rng(0)

VECTORIZED = [
    arrays.pairwise_sq_dists,
    arrays.logsumexp,
    arrays.softmax,
    arrays.one_hot,
    arrays.segment_sum,
    arrays.conv1d,
    arrays.batched_gather,
]

FORBIDDEN_NAMES = {
    "broadcast_shapes": ["broadcast_shapes"],
    "broadcast_to": ["broadcast_to", "broadcast_arrays"],
    "sliding_windows": ["sliding_window_view"],
}


def function_ast(fn):
    return ast.parse(textwrap.dedent(inspect.getsource(fn)))


@pytest.mark.parametrize("fn", VECTORIZED, ids=lambda f: f.__name__)
def test_no_python_loops(fn):
    loops = (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
    bad = [type(n).__name__ for n in ast.walk(function_ast(fn)) if isinstance(n, loops)]
    assert not bad, f"{fn.__name__} uses {bad}; express it with array operations instead"
    src = inspect.getsource(fn)
    for name in ("vectorize", "apply_along_axis", "frompyfunc"):
        assert f"{name}(" not in src, f"{fn.__name__} uses np.{name}, which is a loop in disguise"


@pytest.mark.parametrize("fname", FORBIDDEN_NAMES)
def test_no_shortcuts(fname):
    fn = getattr(arrays, fname)
    called = {
        n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
        for n in ast.walk(function_ast(fn))
        if isinstance(n, ast.Call)
    }
    for name in FORBIDDEN_NAMES[fname]:
        assert name not in called, f"{fname} must not call {name}"


# --- Part 1 --------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(5,), (3, 4), (2, 3, 4), (1, 7, 1, 2)])
@pytest.mark.parametrize("itemsize", [1, 4, 8])
@pytest.mark.parametrize("order", ["C", "F"])
def test_contiguous_strides(shape, itemsize, order):
    expected = np.empty(shape, dtype=f"V{itemsize}", order=order).strides
    assert tuple(arrays.contiguous_strides(shape, itemsize, order)) == expected


def address(a):
    return a.__array_interface__["data"][0]


def test_element_offset_matches_numpy():
    base = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)
    for a in [base, base.T, base[:, ::2, 1:], base[::-1]]:
        for index in np.ndindex(a.shape):
            # A 1-element slice at `index` starts exactly where a[index] lives in memory.
            element = a[tuple(slice(i, i + 1) for i in index)]
            assert arrays.element_offset(index, a.strides) == address(element) - address(a)


@pytest.mark.parametrize(
    "shapes",
    [[(3,), (3,)], [(4, 3), (3,)], [(8, 1, 6, 1), (7, 1, 5)], [(1,), (5, 4)], [(2, 1), (1, 3), (1, 1, 1)], [()], [(), (2, 3)], [(0,), (1,)]],
)
def test_broadcast_shapes(shapes):
    assert tuple(arrays.broadcast_shapes(*shapes)) == np.broadcast_shapes(*shapes)


@pytest.mark.parametrize("shapes", [[(3,), (4,)], [(2, 3), (3, 2)], [(8, 4, 3), (2, 1)], [(0,), (2,)]])
def test_broadcast_shapes_incompatible(shapes):
    with pytest.raises(ValueError):
        arrays.broadcast_shapes(*shapes)


@pytest.mark.parametrize(("src", "dst"), [((3,), (4, 3)), ((4, 1), (4, 5)), ((1, 1), (2, 3, 4)), ((), (2, 2)), ((2, 3), (2, 3))])
def test_broadcast_to(src, dst):
    a = RNG.normal(size=src)
    out = arrays.broadcast_to(a, dst)
    np.testing.assert_array_equal(out, np.broadcast_to(a, dst))
    assert np.shares_memory(out, a), "must be a view, not a copy"
    assert not out.flags.writeable


def test_broadcast_to_respects_existing_strides():
    a = np.arange(20.0).reshape(4, 5)[:, ::2]  # non-contiguous input
    np.testing.assert_array_equal(arrays.broadcast_to(a, (2, 4, 3)), np.broadcast_to(a, (2, 4, 3)))


def test_broadcast_to_incompatible():
    with pytest.raises(ValueError):
        arrays.broadcast_to(np.zeros(3), (3, 4))


@pytest.mark.parametrize("w", [1, 3, 10])
def test_sliding_windows(w):
    a = np.arange(10.0)
    out = arrays.sliding_windows(a, w)
    np.testing.assert_array_equal(out, np.lib.stride_tricks.sliding_window_view(a, w))
    assert np.shares_memory(out, a) and not out.flags.writeable


def test_sliding_windows_strided_input():
    a = np.arange(20.0)[::3]
    np.testing.assert_array_equal(arrays.sliding_windows(a, 2), np.lib.stride_tricks.sliding_window_view(a, 2))


@pytest.mark.parametrize("w", [0, 11])
def test_sliding_windows_bad_width(w):
    with pytest.raises(ValueError):
        arrays.sliding_windows(np.arange(10.0), w)


# --- Part 2 --------------------------------------------------------------------


def test_pairwise_sq_dists_correct():
    X, Y = RNG.normal(size=(7, 5)), RNG.normal(size=(4, 5))
    expected = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    np.testing.assert_allclose(arrays.pairwise_sq_dists(X, Y), expected, atol=1e-10)


def test_pairwise_sq_dists_nonnegative_on_identical_points():
    X = RNG.normal(size=(50, 30)) * 1e3
    D = arrays.pairwise_sq_dists(X, X)
    assert (D >= 0).all()
    np.testing.assert_allclose(np.diag(D), 0, atol=1e-6 * np.abs(D).max())


def test_pairwise_sq_dists_memory():
    X, Y = RNG.normal(size=(500, 256)), RNG.normal(size=(500, 256))
    tracemalloc.start()
    arrays.pairwise_sq_dists(X, Y)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # An (N, M, d) intermediate would be 500*500*256*8 bytes = 512 MB.
    assert peak < 20e6, f"peak memory {peak / 1e6:.0f} MB; avoid the (N, M, d) intermediate"


def test_logsumexp_matches_naive_on_safe_inputs():
    x = RNG.normal(size=(4, 6))
    for axis in (0, 1, -1):
        np.testing.assert_allclose(arrays.logsumexp(x, axis=axis), np.log(np.exp(x).sum(axis=axis)))
    np.testing.assert_allclose(arrays.logsumexp(x, axis=1, keepdims=True), np.log(np.exp(x).sum(1, keepdims=True)))


def test_logsumexp_large_and_inf():
    x = np.array([[1000.0, 1000.0], [-np.inf, -np.inf], [-1000.0, 0.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = arrays.logsumexp(x, axis=1)
    np.testing.assert_allclose(out[0], 1000 + np.log(2))
    assert out[1] == -np.inf
    np.testing.assert_allclose(out[2], 0.0, atol=1e-12)


def test_softmax():
    x = np.array([[1000.0, 1001.0, 1002.0], [-5.0, 0.0, 5.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = arrays.softmax(x, axis=1)
    np.testing.assert_allclose(p.sum(1), 1.0)
    np.testing.assert_allclose(p[0], np.exp([0, 1, 2]) / np.exp([0, 1, 2]).sum())
    np.testing.assert_allclose(arrays.softmax(x.T, axis=0), p.T)


def test_one_hot():
    labels = np.array([[0, 2], [1, 1]])
    out = arrays.one_hot(labels, 3)
    assert out.shape == (2, 2, 3) and out.dtype == np.float64
    np.testing.assert_array_equal(out.argmax(-1), labels)
    np.testing.assert_array_equal(out.sum(-1), 1)


def test_segment_sum_with_repeats():
    values = np.arange(12.0).reshape(6, 2)
    ids = np.array([2, 0, 2, 2, 1, 0])
    out = arrays.segment_sum(values, ids, 4)
    expected = np.zeros((4, 2))
    for i, s in enumerate(ids):
        expected[s] += values[i]
    np.testing.assert_array_equal(out, expected)


def test_segment_sum_1d():
    out = arrays.segment_sum(np.array([1.0, 2.0, 3.0]), np.array([1, 1, 1]), 2)
    np.testing.assert_array_equal(out, [0.0, 6.0])


def test_conv1d():
    x, k = RNG.normal(size=20), RNG.normal(size=4)
    np.testing.assert_allclose(arrays.conv1d(x, k), np.correlate(x, k, mode="valid"))


def test_batched_gather():
    x = RNG.normal(size=(3, 5, 2))
    idx = np.array([[0, 4], [1, 1], [3, 0]])
    out = arrays.batched_gather(x, idx)
    assert out.shape == (3, 2, 2)
    for b in range(3):
        for k in range(2):
            np.testing.assert_array_equal(out[b, k], x[b, idx[b, k]])
