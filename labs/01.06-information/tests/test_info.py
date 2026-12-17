import math
import zlib

import numpy as np
import pytest
from pydoc_data.topics import topics

import info as I

TEXT = "".join(topics[k] for k in sorted(topics)).encode("utf-8")  # English docs shipped with Python


# --- Part 1 --------------------------------------------------------------------


def test_entropy():
    assert I.entropy([0.5, 0.5]) == pytest.approx(1.0)
    assert I.entropy([1.0, 0.0, 0.0]) == 0.0
    assert I.entropy(np.full(8, 1 / 8)) == pytest.approx(3.0)
    assert I.entropy([0.5, 0.5], base=math.e) == pytest.approx(math.log(2))
    assert I.entropy([0.9, 0.1]) == pytest.approx(0.4689955935892812)


def test_cross_entropy_and_kl():
    p, q = np.array([0.5, 0.25, 0.25]), np.array([0.25, 0.25, 0.5])
    assert I.cross_entropy(p, q) == pytest.approx(1.75)
    assert I.kl(p, q) == pytest.approx(0.25)
    assert I.kl(q, p) == pytest.approx(0.25)
    assert I.kl(p, p) == pytest.approx(0.0, abs=1e-12)
    assert I.kl([0.5, 0.5], [1.0, 0.0]) == math.inf
    assert I.kl([1.0, 0.0], [0.5, 0.5]) == pytest.approx(1.0)
    r = np.random.default_rng(0)
    for _ in range(50):
        a, b = r.dirichlet(np.ones(5)), r.dirichlet(np.ones(5))
        assert I.kl(a, b) >= 0  # Gibbs' inequality


def test_js():
    p, q = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    assert I.js(p, q) == pytest.approx(1.0)  # maximal, and finite, for disjoint supports
    a, b = np.array([0.2, 0.8]), np.array([0.6, 0.4])
    assert I.js(a, b) == pytest.approx(I.js(b, a))
    assert 0 < I.js(a, b) < 1


def test_mutual_information():
    assert I.mutual_information(np.outer([0.3, 0.7], [0.4, 0.6])) == pytest.approx(0.0, abs=1e-12)
    assert I.mutual_information(np.array([[0.5, 0.0], [0.0, 0.5]])) == pytest.approx(1.0)
    joint = np.array([[0.3, 0.1], [0.2, 0.4]])
    px, py = joint.sum(1), joint.sum(0)
    assert I.mutual_information(joint) == pytest.approx(I.kl(joint.ravel(), np.outer(px, py).ravel()))


def test_kl_estimators():
    # q = N(0, 1), p = N(0.5, 1): KL(q || p) = 0.125.
    x = np.random.default_rng(1).standard_normal(400_000)
    log_q = -0.5 * x**2
    log_p = -0.5 * (x - 0.5) ** 2
    k1, k2, k3 = I.kl_estimators(log_p, log_q)
    assert k1.mean() == pytest.approx(0.125, abs=0.005)
    assert k3.mean() == pytest.approx(0.125, abs=0.005)
    assert np.all(k3 >= 0) and np.all(k2 >= 0)
    assert k3.var() < k1.var() / 3  # unbiased and low-variance
    assert abs(k2.mean() - 0.125) < 0.01  # biased, but only slightly when p and q are close


def test_wasserstein_1d():
    r = np.random.default_rng(2)
    x = r.normal(size=10_000)
    assert I.wasserstein_1d(x, x + 3.0) == pytest.approx(3.0)
    assert I.wasserstein_1d(x, r.normal(size=10_000)) < 0.05
    assert I.wasserstein_1d(np.array([0.0, 1.0]), np.array([1.0, 0.0])) == 0.0


# --- Part 2 --------------------------------------------------------------------


def test_backoff_model_probs():
    m = I.BackoffModel(2, beta=1.0)
    np.testing.assert_allclose(m.probs(b""), np.full(256, 1 / 256))
    m.update(b"", ord("a"))
    p = m.probs(b"a")
    assert p.sum() == pytest.approx(1.0)
    assert p[ord("a")] == pytest.approx((1 + 1 / 256) / 2)  # order 0 only: context "a" unseen at order 1
    m.update(b"a", ord("b"))  # now order 0 has a, b; order 1 has a -> b
    p0 = (np.eye(256)[ord("a")] + np.eye(256)[ord("b")] + np.full(256, 1 / 256)) / 3
    p1 = (np.eye(256)[ord("b")] + p0) / 2
    np.testing.assert_allclose(m.probs(b"xa"), p1)


def test_ideal_code_length_learns():
    data = b"abc" * 2000
    bits = I.ideal_code_length(data, 3)
    assert bits / len(data) < 0.1  # a repeating pattern becomes almost free
    rand = np.random.default_rng(3).integers(0, 256, 3000).astype(np.uint8).tobytes()
    assert I.ideal_code_length(rand, 2) / len(rand) > 7.9  # random bytes cannot be compressed


def test_context_helps_on_text():
    data = TEXT[:20_000]
    bpb = [I.ideal_code_length(data, k) / len(data) for k in (0, 2, 4)]
    assert bpb[0] > bpb[1] > bpb[2]
    assert bpb[2] < 8 * len(zlib.compress(data, 9)) / len(data)  # beats zlib


@pytest.mark.parametrize(
    "data",
    [b"", b"x", b"\x00\xff" * 50, bytes(range(256)), TEXT[:5000]],
)
def test_arithmetic_roundtrip(data):
    code = I.arithmetic_encode(data, 3)
    assert I.arithmetic_decode(code, len(data), 3) == data


def test_arithmetic_roundtrip_random():
    data = np.random.default_rng(4).integers(0, 256, 4000).astype(np.uint8).tobytes()
    code = I.arithmetic_encode(data, 2)
    assert I.arithmetic_decode(code, len(data), 2) == data
    # Random bytes cannot be compressed; a model that learns spurious contexts even expands them a little.
    assert len(data) <= len(code) <= 1.02 * I.ideal_code_length(data, 2) / 8 + 8


def test_arithmetic_size_matches_ideal():
    data = TEXT[:20_000]
    code = I.arithmetic_encode(data, 5)
    ideal_bytes = I.ideal_code_length(data, 5) / 8
    assert 0.95 * ideal_bytes <= len(code) <= 1.02 * ideal_bytes + 8
    assert len(code) < len(zlib.compress(data, 9))


def test_unit_conversions():
    assert I.perplexity(math.log(50)) == pytest.approx(50)
    # 2.0 nats/token, 1000 tokens, 4000 bytes -> 0.5 nats/byte = 0.7213 bits/byte.
    assert I.bits_per_byte(2.0, 1000, 4000) == pytest.approx(0.5 / math.log(2))
