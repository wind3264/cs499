"""Lab 01.11: high-dimensional geometry.

Part 1: concentration of measure - norms, angles, shells, and equators of high-dimensional spheres.
Part 2: Johnson-Lindenstrauss - random projections that preserve all pairwise distances.
Part 3: nearest neighbors - distance concentration, and locality-sensitive hashing with random hyperplanes.
Part 4: superposition - how many nearly orthogonal directions fit in d dimensions, and a toy model that
        stores more features than it has dimensions.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.11-highdim
"""

from __future__ import annotations

import math

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Part 1: concentration of measure
# ---------------------------------------------------------------------------


def random_unit_vectors(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """n independent uniform random unit vectors in R^d, shape (n, d): normalize standard Gaussian vectors
    (rng.standard_normal((n, d))).
    """
    raise NotImplementedError  # TODO


def pairwise_cosines(V: np.ndarray) -> np.ndarray:
    """Cosine similarities of all pairs i < j of rows of V (rows need not be unit length), as a flat array
    of length n (n - 1) / 2, in the order of np.triu_indices(n, k=1).
    """
    raise NotImplementedError  # TODO


def shell_volume_fraction(d: int, eps: float) -> float:
    """Fraction of the volume of the unit ball in R^d that lies within eps of its surface."""
    raise NotImplementedError  # TODO


def equator_fraction(d: int, t: float, n: int, rng: np.random.Generator) -> float:
    """Monte Carlo estimate, from n uniform random unit vectors, of the fraction of the sphere in R^d
    with |x_1| < t.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: Johnson-Lindenstrauss
# ---------------------------------------------------------------------------


def jl_dimension(n: int, eps: float) -> int:
    """Target dimension from the Johnson-Lindenstrauss lemma in Dasgupta and Gupta's form, which
    guarantees that a good projection of n points (all squared distances within a factor 1 +- eps)
    exists: ceil(4 ln n / (eps^2 / 2 - eps^3 / 3)). In practice a single random projection usually works.
    """
    raise NotImplementedError  # TODO


def gaussian_projection(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """A d x k matrix of independent N(0, 1) entries divided by sqrt(k), so that ||x P||^2 is ||x||^2 in
    expectation.
    """
    raise NotImplementedError  # TODO


def sign_projection(d: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Like gaussian_projection, with independent random +-1 entries (Achlioptas) divided by sqrt(k)."""
    raise NotImplementedError  # TODO


def pairwise_sq_dists(X: np.ndarray) -> np.ndarray:
    """Squared Euclidean distances of all pairs i < j of rows of X (np.triu_indices order), computed with the
    Gram-matrix identity ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a . b and clipped at 0.
    """
    raise NotImplementedError  # TODO


def max_distortion(X: np.ndarray, Y: np.ndarray) -> float:
    """Largest relative change of a pairwise squared distance between X and its image Y:
    max |d_Y / d_X - 1| over pairs.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: nearest neighbors
# ---------------------------------------------------------------------------


def relative_contrast(d: int, n: int, rng: np.random.Generator) -> float:
    """Draw n points and one query uniformly from the cube [0, 1]^d (rng.random) and return
    (max distance - min distance) / min distance from the query to the points.
    """
    raise NotImplementedError  # TODO


def knn(Q: np.ndarray, X: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k nearest rows of X (Euclidean) for each row of Q, nearest first, shape (len(Q), k).
    Use the Gram-matrix identity and np.argpartition, then sort the k candidates.
    """
    raise NotImplementedError  # TODO


def hyperplane_hash(X: np.ndarray, planes: np.ndarray) -> np.ndarray:
    """Random-hyperplane locality-sensitive hash: bit j of row i is 1 if X[i] . planes[:, j] > 0. Pack the
    bits of each row into one integer (bit j has value 2^j).
    """
    raise NotImplementedError  # TODO


def lsh_search(Q: np.ndarray, X: np.ndarray, n_tables: int, n_bits: int, rng: np.random.Generator):
    """Approximate maximum-cosine-similarity search with n_tables independent hash tables of n_bits random
    hyperplanes each (planes drawn with rng.standard_normal((d, n_bits)), one table at a time). For each
    query, the candidates are all points that share its bucket in at least one table; return the best
    candidate by cosine similarity (or -1 if there are none) for every query, and the fraction of
    (query, point) pairs scanned: total candidates / (len(Q) * len(X)).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: superposition
# ---------------------------------------------------------------------------


def greedy_nearly_orthogonal(d: int, eps: float, candidates: int, rng: np.random.Generator) -> int:
    """Draw `candidates` random unit vectors in R^d one at a time (random_unit_vectors) and keep each one
    whose |cosine| with every vector kept so far is below eps. Return how many were kept.
    """
    raise NotImplementedError  # TODO


def toy_forward(W: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The toy model's reconstruction ReLU(W^T W x + b), for a batch x of shape (batch, n_features) and
    W of shape (m, n_features).
    """
    raise NotImplementedError  # TODO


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
    """Number of features (columns of W) with norm above threshold."""
    raise NotImplementedError  # TODO


def feature_cosines(W: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
    """Cosine-similarity matrix of the represented features (columns of W with norm above threshold)."""
    raise NotImplementedError  # TODO

