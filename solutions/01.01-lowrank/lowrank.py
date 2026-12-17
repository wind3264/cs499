"""Reference solution for lab 01.01."""

from __future__ import annotations

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: the SVD and low-rank approximation
# ---------------------------------------------------------------------------


def top_singular(A: np.ndarray, iters: int = 500, seed: int = 0) -> tuple[float, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=A.shape[1])
    v /= np.linalg.norm(v)
    for _ in range(iters):
        u = A @ v
        u /= np.linalg.norm(u)
        v = A.T @ u
        v /= np.linalg.norm(v)
    sigma = float(u @ A @ v)
    return sigma, u, v


def best_rank_k(A: np.ndarray, k: int) -> np.ndarray:
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    return (U[:, :k] * s[:k]) @ Vt[:k]


def rank_k_error(A: np.ndarray, k: int) -> float:
    s = np.linalg.svd(A, compute_uv=False)
    return float(np.sqrt(np.sum(s[k:] ** 2)))


def energy_rank(A: np.ndarray, fraction: float) -> int:
    s = np.linalg.svd(A, compute_uv=False)
    energy = np.cumsum(s**2) / np.sum(s**2)
    return int(np.searchsorted(energy, fraction - 1e-12) + 1)


def randomized_svd(A: np.ndarray, k: int, oversample: int = 10, power_iters: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    omega = rng.normal(size=(A.shape[1], k + oversample))
    Q, _ = np.linalg.qr(A @ omega)
    for _ in range(power_iters):
        Q, _ = np.linalg.qr(A.T @ Q)
        Q, _ = np.linalg.qr(A @ Q)
    B = Q.T @ A  # small: (k + oversample) x n
    Ub, s, Vt = np.linalg.svd(B, full_matrices=False)
    U = Q @ Ub
    return U[:, :k], s[:k], Vt[:k]


# ---------------------------------------------------------------------------
# Part 2: LoRA
# ---------------------------------------------------------------------------


def lora_fit(delta: np.ndarray, r: int, steps: int = 3000, lr: float = 0.05, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    target = torch.tensor(delta, dtype=torch.float64)
    d, k = target.shape
    B = torch.zeros(d, r, dtype=torch.float64, requires_grad=True)
    A = (torch.randn(r, k, generator=g, dtype=torch.float64) / np.sqrt(k)).requires_grad_()
    opt = torch.optim.Adam([A, B], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = ((B @ A - target) ** 2).sum()
        loss.backward()
        opt.step()
    return B.detach().numpy(), A.detach().numpy()


def lora_param_fraction(d: int, k: int, r: int) -> float:
    return r * (d + k) / (d * k)


# ---------------------------------------------------------------------------
# Part 3: Kronecker products without forming them
# ---------------------------------------------------------------------------


def vec(X: np.ndarray) -> np.ndarray:
    return X.reshape(-1, order="F")


def unvec(x: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return x.reshape(shape, order="F")


def kron_matvec(A: np.ndarray, B: np.ndarray, x: np.ndarray) -> np.ndarray:
    # (A kron B) vec(X) = vec(B X A^T), with X of shape (B.shape[1], A.shape[1]).
    X = unvec(x, (B.shape[1], A.shape[1]))
    return vec(B @ X @ A.T)


def kron_solve(A: np.ndarray, B: np.ndarray, y: np.ndarray) -> np.ndarray:
    # (A kron B)^{-1} = A^{-1} kron B^{-1}, so x = vec(B^{-1} Y A^{-T}).
    Y = unvec(y, (B.shape[0], A.shape[0]))
    return vec(np.linalg.solve(B, np.linalg.solve(A, Y.T).T))
