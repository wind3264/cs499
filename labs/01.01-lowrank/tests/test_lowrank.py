import ast
import inspect
import textwrap
import time

import numpy as np
import pytest

import lowrank as L

RNG = np.random.default_rng(0)


def decaying(m, n, rate=0.8, seed=0):
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.normal(size=(m, min(m, n))))
    V, _ = np.linalg.qr(rng.normal(size=(n, min(m, n))))
    s = 10 * rate ** np.arange(min(m, n))
    return (U * s) @ V.T, s


def calls(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    return {n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None) for n in ast.walk(tree) if isinstance(n, ast.Call)}


# --- Part 1 --------------------------------------------------------------------


def test_top_singular():
    A, s = decaying(50, 30)
    sigma, u, v = L.top_singular(A)
    assert sigma == pytest.approx(s[0], rel=1e-8)
    assert np.linalg.norm(u) == pytest.approx(1) and np.linalg.norm(v) == pytest.approx(1)
    np.testing.assert_allclose(A @ v, sigma * u, atol=1e-8)
    np.testing.assert_allclose(A.T @ u, sigma * v, atol=1e-8)
    assert not calls(L.top_singular) & {"svd", "eig", "eigh", "eigvals", "eigvalsh"}


def test_best_rank_k_is_rank_k_and_optimal():
    A = RNG.normal(size=(20, 15))
    for k in (1, 3, 7):
        Ak = L.best_rank_k(A, k)
        assert np.linalg.matrix_rank(Ak) == k
        err = np.linalg.norm(A - Ak)
        assert err == pytest.approx(L.rank_k_error(A, k))
        # Eckart-Young: no other rank-k matrix does better. Try many random ones and some perturbations.
        for _ in range(50):
            X = RNG.normal(size=(20, k)) @ RNG.normal(size=(k, 15))
            assert np.linalg.norm(A - X) >= err
            U, s, Vt = np.linalg.svd(Ak, full_matrices=False)
            P = (U[:, :k] + 0.01 * RNG.normal(size=(20, k))) @ np.diag(s[:k]) @ Vt[:k]
            assert np.linalg.norm(A - P) >= err - 1e-12


def test_rank_k_error_no_reconstruction():
    A = RNG.normal(size=(10, 10))
    assert L.rank_k_error(A, 0) == pytest.approx(np.linalg.norm(A))
    assert L.rank_k_error(A, 10) == pytest.approx(0, abs=1e-10)


def test_energy_rank():
    A = np.diag([3.0, 2.0, 1.0, 0.0])  # energies 9, 4, 1 of 14
    assert L.energy_rank(A, 0.5) == 1
    assert L.energy_rank(A, 9 / 14) == 1
    assert L.energy_rank(A, 0.9) == 2
    assert L.energy_rank(A, 1.0) == 3
    x = np.linspace(0, 1, 200)
    smooth = np.sin(6 * np.pi * np.outer(x, x))
    noise = np.random.default_rng(1).normal(size=(200, 200))
    assert L.energy_rank(smooth, 0.99) < 15 < 100 < L.energy_rank(noise, 0.99)


def test_randomized_svd_accuracy():
    A, s = decaying(400, 300, rate=0.9, seed=2)
    U, sk, Vt = L.randomized_svd(A, 10)
    assert U.shape == (400, 10) and sk.shape == (10,) and Vt.shape == (10, 300)
    np.testing.assert_allclose(sk, s[:10], rtol=1e-4)
    np.testing.assert_allclose(U.T @ U, np.eye(10), atol=1e-10)
    err = np.linalg.norm(A - (U * sk) @ Vt)
    assert err <= 1.0001 * L.rank_k_error(A, 10)


def test_randomized_svd_power_iterations_help():
    A, _ = decaying(300, 300, rate=0.99, seed=3)  # slowly decaying spectrum: the hard case
    optimal = L.rank_k_error(A, 5)
    e0 = np.linalg.norm(A - (lambda U, s, Vt: (U * s) @ Vt)(*L.randomized_svd(A, 5, oversample=2, power_iters=0)))
    e3 = np.linalg.norm(A - (lambda U, s, Vt: (U * s) @ Vt)(*L.randomized_svd(A, 5, oversample=2, power_iters=3)))
    assert e3 < e0 and e3 < 1.01 * optimal


def test_randomized_svd_only_decomposes_small_matrix():
    tree = ast.parse(textwrap.dedent(inspect.getsource(L.randomized_svd)))
    svd_calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "svd"]
    assert len(svd_calls) <= 1, "call np.linalg.svd only once, on the small projected matrix"


# --- Part 2 --------------------------------------------------------------------


def test_lora_fit_reaches_optimum():
    rng = np.random.default_rng(4)
    U, _ = np.linalg.qr(rng.normal(size=(60, 8)))
    V, _ = np.linalg.qr(rng.normal(size=(40, 8)))
    delta = (U * np.array([5, 4, 3, 2, 1, 0.5, 0.2, 0.1])) @ V.T
    start = time.perf_counter()
    B, A = L.lora_fit(delta, r=3)
    assert time.perf_counter() - start < 60
    assert B.shape == (60, 3) and A.shape == (3, 40)
    assert np.linalg.norm(B @ A - delta) <= 1.01 * L.rank_k_error(delta, 3)


def test_lora_init_is_zero_update():
    B, A = L.lora_fit(np.ones((5, 4)), r=2, steps=0)
    assert np.all(B == 0) and np.abs(A).max() > 0
    assert abs(A.std() - 0.5) < 0.4


def test_lora_param_fraction():
    assert L.lora_param_fraction(4096, 4096, 8) == pytest.approx(65536 / 16777216)
    assert L.lora_param_fraction(10, 20, 2) == pytest.approx(60 / 200)


# --- Part 3 --------------------------------------------------------------------


@pytest.mark.parametrize(("a", "b"), [((3, 4), (5, 2)), ((1, 1), (3, 3)), ((4, 4), (4, 4)), ((2, 7), (6, 1))])
def test_kron_matvec(a, b):
    A, B = RNG.normal(size=a), RNG.normal(size=b)
    x = RNG.normal(size=a[1] * b[1])
    np.testing.assert_allclose(L.kron_matvec(A, B, x), np.kron(A, B) @ x, atol=1e-10)


def test_kron_solve():
    A = RNG.normal(size=(5, 5)) + 5 * np.eye(5)
    B = RNG.normal(size=(7, 7)) + 5 * np.eye(7)
    y = RNG.normal(size=35)
    np.testing.assert_allclose(np.kron(A, B) @ L.kron_solve(A, B, y), y, atol=1e-9)


def test_no_kron():
    for fn in (L.kron_matvec, L.kron_solve):
        assert "kron" not in calls(fn) and "inv" not in calls(fn)


def test_kron_matvec_is_fast():
    A, B = RNG.normal(size=(300, 300)), RNG.normal(size=(300, 300))
    x = RNG.normal(size=90_000)
    start = time.perf_counter()
    L.kron_matvec(A, B, x)
    # The Kronecker product itself would have 8.1 billion entries (65 GB).
    assert time.perf_counter() - start < 1.0
