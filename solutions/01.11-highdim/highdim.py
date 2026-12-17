"""Reference solution for lab 01.11."""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: concentration of measure
# ---------------------------------------------------------------------------


def random_unit_vectors(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    z = rng.standard_normal((n, d))
    return z / np.linalg.norm(z, axis=1, keepdims=True)


def pairwise_cosines(V: np.ndarray) -> np.ndarray:
    U = V / np.linalg.norm(V, axis=1, keepdims=True)
    G = U @ U.T
    return G[np.triu_indices(len(V), k=1)]


def shell_volume_fraction(d: int, eps: float) -> float:
    return 1 - (1 - eps) ** d


def equator_fraction(d: int, t: float, n: int, rng: np.random.Generator) -> float:
    return float(np.mean(np.abs(random_unit_vectors(n, d, rng)[:, 0]) < t))


# ---------------------------------------------------------------------------
# Part 2: Johnson-Lindenstrauss
# ---------------------------------------------------------------------------


def jl_dimension(n: int, eps: float) -> int:
    return math.ceil(4 * math.log(n) / (eps**2 / 2 - eps**3 / 3))


def gaussian_projection(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.standard_normal((d, k)) / math.sqrt(k)


def sign_projection(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    return rng.choice([-1.0, 1.0], size=(d, k)) / math.sqrt(k)


def pairwise_sq_dists(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X**2, axis=1)
    D = sq[:, None] + sq[None, :] - 2 * X @ X.T
    return np.maximum(D[np.triu_indices(len(X), k=1)], 0)


def max_distortion(X: np.ndarray, Y: np.ndarray) -> float:
    return float(np.max(np.abs(pairwise_sq_dists(Y) / pairwise_sq_dists(X) - 1)))


# ---------------------------------------------------------------------------
# Part 3: nearest neighbors
# ---------------------------------------------------------------------------


def relative_contrast(d: int, n: int, rng: np.random.Generator) -> float:
    X = rng.random((n, d))
    q = rng.random(d)
    dist = np.linalg.norm(X - q, axis=1)
    return float((dist.max() - dist.min()) / dist.min())


def knn(Q: np.ndarray, X: np.ndarray, k: int) -> np.ndarray:
    D = np.sum(Q**2, 1)[:, None] + np.sum(X**2, 1)[None, :] - 2 * Q @ X.T
    idx = np.argpartition(D, k - 1, axis=1)[:, :k]
    order = np.argsort(np.take_along_axis(D, idx, axis=1), axis=1)
    return np.take_along_axis(idx, order, axis=1)


def hyperplane_hash(X: np.ndarray, planes: np.ndarray) -> np.ndarray:
    bits = (X @ planes > 0).astype(np.int64)
    return bits @ (1 << np.arange(planes.shape[1]))


def lsh_search(Q: np.ndarray, X: np.ndarray, n_tables: int, n_bits: int, rng: np.random.Generator):
    tables = []
    for _ in range(n_tables):
        planes = rng.standard_normal((X.shape[1], n_bits))
        buckets: dict[int, list[int]] = {}
        for i, h in enumerate(hyperplane_hash(X, planes)):
            buckets.setdefault(int(h), []).append(i)
        tables.append((planes, buckets))
    best, scanned = np.full(len(Q), -1), 0
    for j, q in enumerate(Q):
        cand = set()
        for planes, buckets in tables:
            cand.update(buckets.get(int(hyperplane_hash(q[None], planes)[0]), []))
        if cand:
            c = np.fromiter(cand, dtype=np.int64)
            best[j] = c[np.argmax(X[c] @ q / np.linalg.norm(X[c], axis=1))]
            scanned += len(c)
    return best, scanned / (len(Q) * len(X))


# ---------------------------------------------------------------------------
# Part 4: superposition
# ---------------------------------------------------------------------------


def greedy_nearly_orthogonal(d: int, eps: float, candidates: int, rng: np.random.Generator) -> int:
    kept = np.empty((0, d))
    for v in random_unit_vectors(candidates, d, rng):
        if len(kept) == 0 or np.max(np.abs(kept @ v)) < eps:
            kept = np.vstack([kept, v])
    return len(kept)


def toy_forward(W: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x @ W.T @ W + b)


def train_toy_superposition(n_features: int, m: int, sparsity: float, steps: int = 3000, seed: int = 0):
    """Elhage et al.'s toy model with importance 0.9^i, trained with Adam. Returns (W, b). (Given.)"""
    g = torch.Generator().manual_seed(seed)
    W = (torch.randn(m, n_features, generator=g) * 0.1).requires_grad_()
    b = torch.zeros(n_features, requires_grad=True)
    importance = 0.9 ** torch.arange(n_features, dtype=torch.float32)
    opt = torch.optim.Adam([W, b], lr=1e-2)
    for _ in range(steps):
        x = torch.rand(1024, n_features, generator=g) * (torch.rand(1024, n_features, generator=g) > sparsity)
        loss = (importance * (x - toy_forward(W, b, x)) ** 2).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return W.detach(), b.detach()


def features_represented(W: torch.Tensor, threshold: float = 0.5) -> int:
    return int((torch.linalg.norm(W, dim=0) > threshold).sum())


def feature_cosines(W: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    cols = W[:, torch.linalg.norm(W, dim=0) > threshold]
    U = cols / torch.linalg.norm(cols, dim=0)
    return U.T @ U
