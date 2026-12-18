import math

import pytest
import reps as M
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(1)  # these models are tiny; extra threads only add overhead


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# --- Part 1: word embeddings ------------------------------------------------------------------


def test_skipgram_pairs():
    sents = [["a", "b", "c", "d"], ["c", "a"]]
    vocab = {"a": 0, "b": 1, "c": 2, "d": 3}
    pairs = M.skipgram_pairs(sents, vocab, 1).tolist()
    assert pairs == [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2], [2, 0], [0, 2]]
    assert len(M.skipgram_pairs(sents, vocab, 2)) == 2 + 3 + 3 + 2 + 2  # windows are cut at sentence ends


def test_noise_distribution():
    p = M.noise_distribution(torch.tensor([1.0, 16.0, 81.0]))
    assert torch.allclose(p, torch.tensor([1.0, 8.0, 27.0]) / 36)
    assert torch.isclose(M.noise_distribution(torch.tensor([3.0, 1.0]), power=1.0)[0], torch.tensor(0.75))


def test_sgns_loss():
    W_in = torch.randn(10, 4, generator=gen(0))
    W_out = torch.randn(10, 4, generator=gen(1))
    centers, contexts = torch.tensor([0, 3]), torch.tensor([5, 7])
    negs = torch.tensor([[1, 2, 9], [4, 4, 8]])
    expected = 0.0
    for b in range(2):
        u = W_in[centers[b]]
        expected -= math.log(torch.sigmoid(u @ W_out[contexts[b]]))
        for k in negs[b]:
            expected -= math.log(torch.sigmoid(-u @ W_out[k]))
    assert math.isclose(M.sgns_loss(W_in, W_out, centers, contexts, negs).item(), expected / 2, rel_tol=1e-5)
    big = M.sgns_loss(W_in * 100, W_out * 100, centers, contexts, negs)  # no overflow to inf or nan
    assert torch.isfinite(big)


def test_cooccurrence_and_ppmi():
    pairs = torch.tensor([[0, 1], [0, 1], [1, 0], [1, 2], [2, 2]])
    C = M.cooccurrence(pairs, 3)
    assert torch.equal(C, torch.tensor([[0.0, 2, 0], [1, 0, 1], [0, 0, 1]]))
    P = M.ppmi(C)
    # P(0, 1) = 2/5, P(row 0) = 2/5, P(column 1) = 2/5, so PMI = log(2.5)
    assert torch.isclose(P[0, 1], torch.tensor(math.log(2.5)))
    assert P[0, 0] == 0 and (P >= 0).all() and torch.isfinite(P).all()


def test_most_similar_and_analogy():
    E = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.1], [10.0, 9.0]])
    assert M.most_similar(E, torch.tensor([1.0, 1.0]), k=2) == [2, 4]  # cosine, not dot product
    assert M.most_similar(E, torch.tensor([1.0, 1.0]), exclude=(2,), k=1) == [4]
    # 0 : 1 :: 2 : ?  The target is u1 - u0 + u2 = (1, 0) - (0, 1) + (0.71, 0.71), and words 0, 1, 2 are excluded.
    # Without normalizing, b - a + c = (6, 4) would be the target, and word 5 would win.
    E2 = torch.tensor([[0.0, 1.0], [1.0, 0.0], [5.0, 5.0], [1.0, -0.2], [-1.0, 0.0], [1.0, 0.6]])
    assert M.analogy(E2, 0, 1, 2) == 3


@pytest.fixture(scope="module")
def corpus():
    sents = M.make_corpus(20000, gen(0))
    vocab, counts = M.build_vocab(sents)
    return sents, vocab, counts


def test_embeddings_capture_the_structure(corpus):
    sents, vocab, counts = corpus
    pairs = M.skipgram_pairs(sents, vocab, 5)
    E = M.svd_embeddings(M.ppmi(M.cooccurrence(pairs, len(vocab))), 16)
    assert M.analogy_accuracy(E, vocab) > 0.9
    E = M.train_sgns(pairs, counts, dim=16)
    assert M.analogy_accuracy(E, vocab) > 0.8  # 0.95 to 1.0 across seeds
    inv = {i: w for w, i in vocab.items()}
    near = [inv[i] for i in M.most_similar(E, E[vocab["paris"]], exclude=(vocab["paris"],), k=3)]
    assert set(near) <= {k for _, k, *_ in M.COUNTRIES}  # the nearest words to a capital are capitals


# --- Part 2: autoencoders ---------------------------------------------------------------------


def test_pca_basis_and_subspace_distance():
    X = M.low_rank_data(500, 10, 3, gen(0), noise=0.01)
    B = M.pca_basis(X, 3)
    assert B.shape == (10, 3) and torch.allclose(B.T @ B, torch.eye(3), atol=1e-5)
    R = torch.randn(3, 3, generator=gen(1))
    assert M.subspace_distance(B, B @ R) < 1e-4  # same span, different basis
    e = torch.eye(4)
    assert abs(M.subspace_distance(e[:, :2], e[:, 1:3]) - 1.0) < 1e-5
    c, s = math.cos(0.3), math.sin(0.3)
    A, B2 = torch.tensor([[1.0], [0.0]]), torch.tensor([[c], [s]])
    assert abs(M.subspace_distance(A, B2) - s) < 1e-5  # the sine of the angle between two lines


def test_linear_autoencoder_learns_the_principal_subspace():
    X = M.low_rank_data(2000, 20, 4, gen(1))
    ae = M.train_autoencoder(M.LinearAE(20, 4), X, epochs=100)
    assert M.subspace_distance(ae.dec.weight.detach(), M.pca_basis(X, 4)) < 0.05


def test_mask_noise():
    x = torch.ones(1000, 10)
    y = M.mask_noise(x, 0.3, gen(0))
    assert set(y.unique().tolist()) <= {0.0, 1.0}
    assert abs((y == 0).float().mean().item() - 0.3) < 0.02
    assert torch.equal(y, x * (torch.rand(x.shape, generator=gen(0)) >= 0.3))


def test_denoising_autoencoder_fills_in_missing_values():
    D = M.low_rank_data(4000, 20, 4, gen(1))
    X, Xte = D[:3000], D[3000:]

    def mlp():
        torch.manual_seed(0)
        return nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 20))

    ae = M.train_autoencoder(mlp(), X, epochs=60, lr=3e-3)
    dae = M.train_autoencoder(mlp(), X, epochs=60, lr=3e-3, corrupt_p=0.2)
    masked = M.mask_noise(Xte, 0.2, gen(5))
    with torch.no_grad():
        assert F.mse_loss(ae(Xte), Xte) < 0.01  # wider than its input: it learns (nearly) the identity
        assert F.mse_loss(dae(masked), Xte) < 0.3 * F.mse_loss(ae(masked), Xte)


# --- Part 3: contrastive learning -------------------------------------------------------------


def test_augment():
    x, _ = M.shapes(8, gen(0), noise=0.0)
    a = M.augment(x, gen(1))
    assert a.shape == x.shape
    g = gen(1)
    shifts = torch.randint(-4, 5, (8, 2), generator=g)
    factors = 0.5 + torch.rand(8, generator=g)
    noise = 0.2 * torch.randn(x.shape, generator=g)
    for i in range(8):
        expected = torch.roll(x[i], (int(shifts[i, 0]), int(shifts[i, 1])), dims=(-2, -1)) * factors[i] + noise[i]
        assert torch.allclose(a[i], expected, atol=1e-6)


def _nt_xent_reference(z1, z2, T):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    n = len(z)
    total = 0.0
    for a in range(n):
        p = (a + n // 2) % n
        denom = sum(math.exp(z[a] @ z[b] / T) for b in range(n) if b != a)
        total -= math.log(math.exp(z[a] @ z[p] / T) / denom)
    return total / n


def test_nt_xent():
    z1, z2 = torch.randn(5, 3, generator=gen(0)), torch.randn(5, 3, generator=gen(1))
    for T in (0.5, 1.0):
        assert math.isclose(M.nt_xent(z1, z2, T).item(), _nt_xent_reference(z1, z2, T), rel_tol=1e-5)
    assert torch.isclose(M.nt_xent(z1 * 7, z2 * 3, 0.5), M.nt_xent(z1, z2, 0.5))  # only directions matter
    z = torch.eye(4)
    assert M.nt_xent(z, z, 0.05) < 1e-6  # identical views, orthogonal images: the loss is ~0


def test_alignment_uniformity():
    z = torch.randn(64, 8, generator=gen(0))
    a, u = M.alignment_uniformity(z, z * 2)
    assert abs(a) < 1e-6 and u < -1.0
    a, u = M.alignment_uniformity(torch.ones(10, 3), -torch.ones(10, 3))
    assert math.isclose(a, 4.0, rel_tol=1e-5) and abs(u) < 1e-6  # collapsed: all embeddings equal


def test_contrastive_learning_without_labels():
    X, y = M.shapes(3000, gen(0))
    Xte, yte = M.shapes(1000, gen(1))
    random_acc = M.probe_accuracy(M.Encoder(), X[:600], y[:600], Xte, yte)
    enc = M.train_contrastive(M.Encoder(), X, steps=100)
    acc = M.probe_accuracy(enc, X[:600], y[:600], Xte, yte)
    assert acc > 0.85 and acc > random_acc + 0.15
