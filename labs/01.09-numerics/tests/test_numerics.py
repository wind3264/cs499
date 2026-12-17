import math

import numpy as np
import pytest
import torch

import numerics as N

RNG = np.random.default_rng(0)


# --- Part 1 --------------------------------------------------------------------


def test_decompose_compose():
    assert N.decompose_fp32(1.0) == (0, 127, 0)
    assert N.decompose_fp32(-6.5) == (1, 129, 0x500000)  # -1.625 * 2^2
    assert N.decompose_fp32(2.0**-149) == (0, 0, 1)  # the smallest subnormal
    assert N.compose_fp32(0, 0xFF, 0) == math.inf
    for x in RNG.normal(size=100) * 10 ** RNG.uniform(-30, 30, 100):
        assert N.compose_fp32(*N.decompose_fp32(x)) == float(np.float32(x))


def test_grid_step():
    e, m, _ = N.FORMATS["bf16"]
    np.testing.assert_allclose(N._grid_step(np.array([1.0, 1.5, 2.0, 3.0]), e, m), [2**-7, 2**-7, 2**-6, 2**-6])
    e, m, _ = N.FORMATS["fp8_e4m3"]
    np.testing.assert_allclose(N._grid_step(np.array([2.0**-6, 2.0**-8, 2.0**-12]), e, m), [2**-9] * 3)  # subnormals


@pytest.mark.parametrize(
    "fmt,dtype",
    [("bf16", torch.bfloat16), ("fp16", torch.float16), ("fp8_e4m3", torch.float8_e4m3fn), ("fp8_e5m2", torch.float8_e5m2)],
)
def test_round_matches_torch(fmt, dtype):
    e, m, mx = N.FORMATS[fmt]
    x = np.concatenate([RNG.normal(size=20000) * 10 ** RNG.uniform(-8, 5, 20000), RNG.uniform(-2, 2, 2000)])
    x = x[np.abs(x) <= mx]
    expected = torch.tensor(x).to(dtype).double().numpy()
    np.testing.assert_array_equal(N.round_to_format(x, e, m, mx), expected)


def test_fp4_values_and_saturation():
    e, m, mx = N.FORMATS["fp4_e2m1"]
    grid = N.round_to_format(np.linspace(0, 6, 601), e, m, mx)
    assert sorted(set(grid.tolist())) == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    np.testing.assert_array_equal(N.round_to_format(np.array([7.0, -100.0, 2.5, 0.25]), e, m, mx), [6.0, -6.0, 2.0, 0.0])


def test_relative_rounding_error_bound():
    for fmt in ("bf16", "fp16", "fp8_e4m3"):
        e, m, mx = N.FORMATS[fmt]
        x = RNG.uniform(1, 2, 10000) * 2.0 ** RNG.integers(-3, 4, 10000)
        rel = np.abs(N.round_to_format(x, e, m, mx) - x) / x
        assert rel.max() <= 2.0 ** -(m + 1) * (1 + 1e-12)  # half an ulp: unit roundoff


def test_stochastic_round_is_unbiased():
    e, m, mx = N.FORMATS["bf16"]
    x = np.full(200_000, 1.0 + 2**-9)  # a quarter of the way from 1 to the next bf16 number
    r = N.stochastic_round(x, e, m, mx, np.random.default_rng(1))
    assert set(np.unique(r).tolist()) == {1.0, 1.0 + 2**-7}
    assert r.mean() == pytest.approx(1.0 + 2**-9, abs=2e-5)
    assert N.round_to_format(x, e, m, mx).mean() == 1.0


def test_accumulation_stalls_without_stochastic_rounding():
    inc = np.full(2000, 1e-3)
    rng = np.random.default_rng(2)
    assert N.accumulate(inc, 1.0, "bf16", False, rng) == 1.0  # every increment is below half an ulp
    assert N.accumulate(inc, 1.0, "bf16", True, rng) == pytest.approx(3.0, abs=0.5)  # standard deviation about 0.15
    assert N.accumulate(inc, 1.0, "fp32", False, rng) == pytest.approx(3.0, abs=1e-4)


# --- Part 2 --------------------------------------------------------------------


def test_logsumexp_and_softmax_are_stable():
    x = np.array([[1000.0, 1000.0, 999.0], [-1000.0, -1001.0, -1002.0]])
    expected = np.array([1000 + math.log(2 + math.e**-1), -1000 + math.log(1 + math.e**-1 + math.e**-2)])
    np.testing.assert_allclose(N.logsumexp(x), expected)
    p = N.softmax(x)
    assert np.all(np.isfinite(p))
    np.testing.assert_allclose(p.sum(-1), 1.0)
    np.testing.assert_allclose(N.log_softmax(x[:1]), np.log(p[:1]))
    assert N.logsumexp(np.array([-np.inf, -np.inf])) == -np.inf
    np.testing.assert_allclose(N.logsumexp(x, axis=0), np.log(np.exp(x - 1000).sum(0)) + 1000)


def test_cross_entropy():
    logits = RNG.normal(size=(64, 10)) * 3
    targets = RNG.integers(0, 10, 64)
    ref = torch.nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(targets)).item()
    assert N.cross_entropy(logits, targets) == pytest.approx(ref, rel=1e-12)
    big = np.array([[0.0, 2000.0], [3000.0, 0.0]])
    assert N.cross_entropy(big, np.array([0, 0])) == pytest.approx(1000.0)


def test_welford_vs_naive():
    data = 1e9 + np.random.default_rng(3).normal(size=50_000)
    mean, var = N.welford(data)
    assert mean == pytest.approx(np.mean(data), rel=1e-15)
    assert var == pytest.approx(np.var(data), rel=1e-6)
    assert abs(N.naive_variance(data) - np.var(data)) > 0.1  # catastrophic cancellation


def test_summation_accuracy():
    x = np.random.default_rng(4).uniform(0, 1, 200_000).astype(np.float32)
    exact = math.fsum(x.astype(np.float64))
    ulp = 2.0 ** (math.floor(math.log2(exact)) - 23)
    naive = abs(N.naive_sum_f32(x) - exact)
    assert naive > 20 * ulp
    assert abs(N.kahan_sum_f32(x) - exact) <= ulp
    assert abs(N.pairwise_sum_f32(x) - exact) <= 4 * ulp
    assert N.pairwise_sum_f32(np.arange(7, dtype=np.float32)) == 21.0


# --- Part 3 --------------------------------------------------------------------


def test_block_formats():
    x = np.random.default_rng(5).standard_normal(4096 * 16)
    errs = {
        "fp8": N.relative_error(x, N.quantize_per_tensor(x, "fp8_e4m3")),
        "fp4": N.relative_error(x, N.quantize_per_tensor(x, "fp4_e2m1")),
        "mx": N.relative_error(x, N.quantize_mxfp4(x)),
        "nv": N.relative_error(x, N.quantize_nvfp4(x)),
    }
    assert errs["fp8"] < 0.04
    assert errs["nv"] < errs["mx"] < errs["fp4"] < 0.2
    # Every MXFP4 block value is a power of two times an FP4 value.
    q = N.quantize_mxfp4(x[:32])
    s = 2.0 ** (math.floor(math.log2(np.abs(x[:32]).max())) - 2)
    assert set(np.abs(q / s).round(12).tolist()) <= {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}


def test_block_scaling_contains_outliers():
    r = np.random.default_rng(6)
    x = r.standard_normal(4096 * 16)
    x[r.choice(len(x), 64, replace=False)] *= 100
    pt = N.relative_error(x, N.quantize_per_tensor(x, "fp4_e2m1"))
    mx = N.relative_error(x, N.quantize_mxfp4(x))
    nv = N.relative_error(x, N.quantize_nvfp4(x))
    assert pt > 2 * mx and mx > 2 * nv
    # The damage of per-tensor scaling: almost every ordinary value rounds to zero.
    small = np.abs(x) < 3
    assert np.mean(N.quantize_per_tensor(x, "fp4_e2m1")[small] == 0) > 0.9


# --- Part 4 --------------------------------------------------------------------


def spd(eigs, seed=7):
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(len(eigs), len(eigs))))
    return Q @ np.diag(eigs) @ Q.T


def test_cg_solves_and_scales_with_sqrt_kappa():
    b = np.random.default_rng(8).normal(size=300)
    iters = {}
    for kappa in (100, 10_000):
        A = spd(np.logspace(0, np.log10(kappa), 300))
        x, k = N.conjugate_gradient(lambda v, A=A: A @ v, b, 1e-8)
        assert np.linalg.norm(A @ x - b) <= 1e-8 * np.linalg.norm(b) * 1.0001
        iters[kappa] = k
    assert 5 < iters[10_000] / iters[100] < 15  # about sqrt(100) = 10, not 100


def test_cg_few_distinct_eigenvalues():
    A = spd(np.concatenate([np.ones(290), np.linspace(10, 1000, 10)]))
    b = np.random.default_rng(9).normal(size=300)
    _, k = N.conjugate_gradient(lambda v: A @ v, b, 1e-8)
    assert k <= 13  # 11 distinct eigenvalues: exact in at most 11 steps, up to rounding
    _, k0 = N.conjugate_gradient(lambda v: A @ v, np.zeros(300), 1e-8)
    assert k0 == 0
