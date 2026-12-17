import math

import numpy as np
import pytest
import torch

import highdim as H

# --- Part 1 --------------------------------------------------------------------


def test_unit_vectors_and_cosines():
    rng = np.random.default_rng(0)
    V = H.random_unit_vectors(400, 500, rng)
    assert V.shape == (400, 500)
    np.testing.assert_allclose(np.linalg.norm(V, axis=1), 1.0)
    c = H.pairwise_cosines(V)
    assert c.shape == (400 * 399 // 2,)
    assert abs(c.mean()) < 0.003
    assert c.std() == pytest.approx(1 / math.sqrt(500), rel=0.05)  # random directions are nearly orthogonal
    assert np.abs(c).max() < 0.3
    np.testing.assert_allclose(H.pairwise_cosines(np.array([[2.0, 0.0], [1.0, 1.0], [0.0, -3.0]])), [1 / math.sqrt(2), 0.0, -1 / math.sqrt(2)])


def test_gaussian_norms_concentrate():
    z = np.random.default_rng(1).standard_normal((3000, 2000))
    n = np.linalg.norm(z, axis=1)
    assert n.mean() == pytest.approx(math.sqrt(2000), rel=0.001)
    assert n.std() == pytest.approx(1 / math.sqrt(2), rel=0.1)  # the spread does not grow with d


def test_volume_near_surface_and_equator():
    assert H.shell_volume_fraction(3, 0.01) == pytest.approx(0.029701)
    assert H.shell_volume_fraction(1000, 0.01) > 0.9999
    rng = np.random.default_rng(2)
    assert H.equator_fraction(3, 0.1, 50_000, rng) == pytest.approx(0.1, abs=0.01)  # Archimedes: uniform in x_1
    assert H.equator_fraction(1000, 0.1, 20_000, rng) > 0.99


# --- Part 2 --------------------------------------------------------------------


def test_jl_dimension():
    assert H.jl_dimension(500, 0.25) == math.ceil(4 * math.log(500) / (0.25**2 / 2 - 0.25**3 / 3))
    assert H.jl_dimension(10**6, 0.25) < 3 * H.jl_dimension(500, 0.25)  # logarithmic in n


def test_pairwise_sq_dists():
    X = np.random.default_rng(3).normal(size=(30, 7))
    D = H.pairwise_sq_dists(X)
    i, j = np.triu_indices(30, k=1)
    np.testing.assert_allclose(D, np.sum((X[i] - X[j]) ** 2, axis=1))


@pytest.mark.parametrize("kind", ["gaussian", "sign"])
def test_jl_projection(kind):
    rng = np.random.default_rng(4)
    X = rng.standard_normal((300, 5000))
    k = H.jl_dimension(300, 0.3)
    make = H.gaussian_projection if kind == "gaussian" else H.sign_projection
    P = make(5000, k, rng)
    assert P.shape == (5000, k)
    assert H.max_distortion(X, X @ P) < 0.3
    assert H.max_distortion(X, X @ make(5000, 20, rng)) > 0.5  # too few dimensions


# --- Part 3 --------------------------------------------------------------------


def test_distance_contrast_vanishes():
    rng = np.random.default_rng(5)
    c = [np.mean([H.relative_contrast(d, 1000, rng) for _ in range(10)]) for d in (2, 100, 1000)]
    assert c[0] > 10 and c[1] < 1 and c[2] < 0.2


def test_knn():
    rng = np.random.default_rng(6)
    X, Q = rng.normal(size=(500, 8)), rng.normal(size=(20, 8))
    idx = H.knn(Q, X, 3)
    D = np.linalg.norm(Q[:, None] - X[None], axis=2)
    np.testing.assert_array_equal(idx, np.argsort(D, axis=1)[:, :3])


def test_hyperplane_hash_collisions():
    rng = np.random.default_rng(7)
    d = 32
    u = H.random_unit_vectors(1, d, rng)[0]
    w = rng.standard_normal(d)
    w -= (w @ u) * u
    w /= np.linalg.norm(w)
    v = math.cos(1.0) * u + math.sin(1.0) * w  # angle of 1 radian
    planes = rng.standard_normal((d, 2000))
    # One-bit hashes with 2,000 independent hyperplanes: P(same bit) = 1 - angle / pi.
    bits_u = np.array([H.hyperplane_hash(u[None], planes[:, [i]])[0] for i in range(2000)])
    bits_v = np.array([H.hyperplane_hash(v[None], planes[:, [i]])[0] for i in range(2000)])
    assert set(bits_u.tolist()) == {0, 1}
    assert np.mean(bits_u == bits_v) == pytest.approx(1 - 1 / math.pi, abs=0.04)
    assert H.hyperplane_hash(np.array([[1.0, -1.0]]), np.array([[1.0, 1.0], [0.0, 1.0]]))[0] == 1


def test_lsh_search():
    rng = np.random.default_rng(8)
    d = 64
    C = rng.standard_normal((100, d))
    X = C[rng.integers(0, 100, 20_000)] + 0.5 * rng.standard_normal((20_000, d))
    Q = X[rng.choice(20_000, 200)] + 0.3 * rng.standard_normal((200, d))
    Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True)
    exact = H.knn(Qn, Xn, 1)[:, 0]
    best, frac = H.lsh_search(Qn, Xn, 8, 12, rng)
    assert np.mean(best == exact) > 0.9
    assert frac < 0.02  # while scanning under 2% of the data


# --- Part 4 --------------------------------------------------------------------


def test_many_nearly_orthogonal_directions():
    rng = np.random.default_rng(9)
    counts = {d: H.greedy_nearly_orthogonal(d, 0.3, 5000, rng) for d in (10, 40, 80)}
    assert counts[40] > 2 * 40 and counts[80] > 4 * 80  # far more than d, and growing faster than d


def test_toy_forward():
    W = torch.tensor([[1.0, 0.0, -1.0]])
    b = torch.tensor([0.0, 0.5, -0.1])
    x = torch.tensor([[1.0, 0.0, 0.0]])
    torch.testing.assert_close(H.toy_forward(W, b, x), torch.tensor([[1.0, 0.5, 0.0]]))


def test_superposition():
    dense, _ = H.train_toy_superposition(20, 5, 0.0)
    assert H.features_represented(dense) == 5  # no sparsity: the 5 most important features, orthogonal
    G = H.feature_cosines(dense)
    assert (G - torch.eye(5)).abs().max() < 0.05
    sparse, _ = H.train_toy_superposition(20, 5, 0.7)
    assert H.features_represented(sparse) == 10  # twice as many features as dimensions
    G = H.feature_cosines(sparse)
    assert torch.all(G.min(dim=1).values < -0.95)  # stored as antipodal pairs
    very_sparse, _ = H.train_toy_superposition(20, 5, 0.97)
    assert H.features_represented(very_sparse) >= 14
