"""Lab 01.01: low-rank structure.

Part 1: power iteration, best rank-k approximations (Eckart-Young), and a randomized SVD.
Part 2: LoRA - fit a low-rank update B @ A by gradient descent and compare with the optimum.
Part 3: Kronecker products used without ever forming them (the trick behind K-FAC and Shampoo).

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.01-lowrank
"""

from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: the SVD and low-rank approximation
# ---------------------------------------------------------------------------


def top_singular(A: np.ndarray, iters: int = 500, seed: int = 0) -> tuple[float, np.ndarray, np.ndarray]:
    """The largest singular value of A and its unit singular vectors (sigma, u, v), by power iteration.

    Start from a random unit vector v (np.random.default_rng(seed)), then repeat: u = A v normalized,
    v = A^T u normalized. Return sigma = u^T A v. Do not call np.linalg.svd or eig.
    """
    raise NotImplementedError  # TODO


def best_rank_k(A: np.ndarray, k: int) -> np.ndarray:
    """The best rank-k approximation of A (in Frobenius and spectral norm): the truncated SVD."""
    raise NotImplementedError  # TODO


def rank_k_error(A: np.ndarray, k: int) -> float:
    """||A - best_rank_k(A, k)||_F, computed from the singular values alone (no reconstruction)."""
    raise NotImplementedError  # TODO


def energy_rank(A: np.ndarray, fraction: float) -> int:
    """The smallest k such that the best rank-k approximation keeps at least `fraction` of A's
    "energy" ||A||_F^2, that is, sum of the top k squared singular values >= fraction * sum of all."""
    raise NotImplementedError  # TODO


def randomized_svd(A: np.ndarray, k: int, oversample: int = 10, power_iters: int = 2, seed: int = 0):
    """Approximate top-k SVD (U: m x k, s: k, Vt: k x n) by the method of Halko, Martinsson, and Tropp.

    1. Sketch: Y = A @ Omega with Omega a Gaussian n x (k + oversample) matrix; Q = orthonormal basis of Y (QR).
    2. Power iterations (sharpen the subspace): repeat Q = qr(A^T Q), Q = qr(A Q).
    3. Project: B = Q^T A (small). Take the exact SVD of B, and map its left vectors back with Q.
    Truncate to k. Use np.random.default_rng(seed). np.linalg.svd is allowed only on the small matrix B.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: LoRA
# ---------------------------------------------------------------------------


def lora_fit(delta: np.ndarray, r: int, steps: int = 3000, lr: float = 0.05, seed: int = 0):
    """Fit delta (d x k) with a rank-r product B @ A by minimizing ||B A - delta||_F^2 with Adam.

    Initialize as LoRA does: B = zeros (d x r), and A Gaussian with standard deviation 1/sqrt(k),
    using torch.Generator().manual_seed(seed). Work in float64. Return (B, A) as NumPy arrays.
    """
    raise NotImplementedError  # TODO


def lora_param_fraction(d: int, k: int, r: int) -> float:
    """Trainable parameters of a rank-r LoRA update, as a fraction of the d x k matrix it adapts."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: Kronecker products without forming them
# ---------------------------------------------------------------------------


def vec(X: np.ndarray) -> np.ndarray:
    """Stack the COLUMNS of X into one vector (the math convention, column-major). (Given.)"""
    return X.reshape(-1, order="F")


def unvec(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Inverse of vec. (Given.)"""
    return x.reshape(shape, order="F")


def kron_matvec(A: np.ndarray, B: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(A kron B) @ x, without forming the Kronecker product.

    Use the identity (A kron B) vec(X) = vec(B X A^T). If A is p x q and B is m x n, then
    A kron B is (pm) x (qn), x has length qn, and X = unvec(x) has shape (n, q).
    Do not call np.kron.
    """
    raise NotImplementedError  # TODO


def kron_solve(A: np.ndarray, B: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve (A kron B) x = y for square invertible A, B, without forming the Kronecker product.

    (A kron B)^{-1} = A^{-1} kron B^{-1}. Use np.linalg.solve rather than inverting explicitly.
    Do not call np.kron.
    """
    raise NotImplementedError  # TODO
