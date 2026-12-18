"""Reference solution for lab 04.08."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# Part 1: word embeddings
# ---------------------------------------------------------------------------

COUNTRIES = [  # (country, capital, language, dish, landmark)
    ("france", "paris", "french", "croissant", "louvre"),
    ("germany", "berlin", "german", "pretzel", "reichstag"),
    ("italy", "rome", "italian", "pizza", "colosseum"),
    ("spain", "madrid", "spanish", "paella", "alhambra"),
    ("japan", "tokyo", "japanese", "sushi", "fuji"),
    ("china", "beijing", "chinese", "dumplings", "greatwall"),
    ("russia", "moscow", "russian", "borscht", "kremlin"),
    ("greece", "athens", "greek", "souvlaki", "parthenon"),
]
_FILLER_NOUNS = ["weather", "train", "market", "museum", "river", "festival", "bakery", "park"]
_FILLER_ADJ = ["busy", "quiet", "old", "new", "famous", "small", "large", "beautiful"]
_TEMPLATES = [
    "the capital of {c} is {k}",
    "{k} is the largest city in {c}",
    "people in {c} speak {l}",
    "in {k} most people speak {l}",
    "{l} is the language of {c}",
    "{k} is famous for its {f}",
    "in {c} you can eat {f}",
    "{l} cooks make {f}",
    "tourists visit the {m} in {k}",
    "the {m} is a symbol of {c}",
    "{l} guides explain the {m}",
    "the {n} in {k} is {a}",
    "the {n} in {c} is {a}",
    "trains run from {k} to {k2}",
    "{c} and {c2} signed a treaty",
    "she speaks {l} and {l2}",
    "the {n} is {a} today",
]


def make_corpus(n_sentences: int, gen: torch.Generator) -> list[list[str]]:
    """Sentences generated from templates about eight countries, their capitals, languages, dishes, and landmarks,
    plus filler sentences. Returns a list of sentences, each a list of words. (Given.)"""
    def pick(seq):
        return seq[torch.randint(0, len(seq), (1,), generator=gen).item()]

    out = []
    for _ in range(n_sentences):
        (c, k, l, f, m), (c2, k2, l2, _, _) = pick(COUNTRIES), pick(COUNTRIES)
        s = pick(_TEMPLATES).format(c=c, k=k, l=l, f=f, m=m, c2=c2, k2=k2, l2=l2, n=pick(_FILLER_NOUNS), a=pick(_FILLER_ADJ))
        out.append(s.split())
    return out


def build_vocab(sentences) -> tuple[dict[str, int], torch.Tensor]:
    """Map each word to an id, in order of first appearance, and count occurrences. (Given.)"""
    vocab: dict[str, int] = {}
    for s in sentences:
        for w in s:
            vocab.setdefault(w, len(vocab))
    counts = torch.zeros(len(vocab))
    for s in sentences:
        for w in s:
            counts[vocab[w]] += 1
    return vocab, counts


def skipgram_pairs(sentences, vocab: dict[str, int], window: int) -> torch.Tensor:
    """All (center, context) id pairs where context is within `window` positions of center in the same sentence
    (not the center itself), in order of sentence, then center position, then context position. Shape (P, 2)."""
    pairs = []
    for s in sentences:
        ids = [vocab[w] for w in s]
        for i, c in enumerate(ids):
            for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                if j != i:
                    pairs.append((c, ids[j]))
    return torch.tensor(pairs)


def noise_distribution(counts: torch.Tensor, power: float = 0.75) -> torch.Tensor:
    """The negative-sampling distribution: unigram counts raised to `power`, normalized to sum to 1."""
    p = counts.float() ** power
    return p / p.sum()


def sgns_loss(W_in: torch.Tensor, W_out: torch.Tensor, centers, contexts, negatives) -> torch.Tensor:
    """Skip-gram with negative sampling. W_in (V, d) holds the center ("input") vectors and W_out (V, d) the
    context ("output") vectors. centers, contexts: (B,) ids; negatives: (B, K) ids. For each pair, with
    u = W_in[center], the loss is -log sigmoid(u . W_out[context]) - sum_k log sigmoid(-u . W_out[negative_k]).
    Return the mean over the batch. Use F.logsigmoid for numerical stability."""
    u = W_in[centers]  # (B, d)
    pos = (u * W_out[contexts]).sum(-1)
    neg = torch.einsum("bd,bkd->bk", u, W_out[negatives])
    return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()


def train_sgns(pairs, counts, dim: int = 24, k: int = 5, epochs: int = 2, batch: int = 512, lr: float = 0.01,
               seed: int = 0) -> torch.Tensor:
    """Train skip-gram with negative sampling with Adam, drawing k negatives per pair from the noise
    distribution. Returns the input vectors W_in. (Given.)"""
    gen = torch.Generator().manual_seed(seed)
    V = len(counts)
    W_in = (torch.randn(V, dim, generator=gen) / dim).requires_grad_()
    W_out = torch.zeros(V, dim, requires_grad=True)
    noise = noise_distribution(counts)
    opt = torch.optim.Adam([W_in, W_out], lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(pairs), generator=gen)
        for i in range(0, len(pairs), batch):
            b = pairs[perm[i : i + batch]]
            neg = torch.multinomial(noise, len(b) * k, replacement=True, generator=gen).view(len(b), k)
            loss = sgns_loss(W_in, W_out, b[:, 0], b[:, 1], neg)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return W_in.detach()


def cooccurrence(pairs: torch.Tensor, V: int) -> torch.Tensor:
    """The V x V matrix of counts: entry (i, j) is how many pairs have center i and context j."""
    C = torch.zeros(V, V)
    C.index_put_((pairs[:, 0], pairs[:, 1]), torch.ones(len(pairs)), accumulate=True)
    return C


def ppmi(C: torch.Tensor) -> torch.Tensor:
    """Positive pointwise mutual information: PMI(i, j) = log(P(i, j) / (P(i) P(j))) with P(i, j) = C_ij / sum(C),
    P(i) the row sums and P(j) the column sums of C divided by sum(C). Replace negative values, and the -inf of
    zero counts, by 0."""
    total = C.sum()
    pij = C / total
    pi, pj = C.sum(1, keepdim=True) / total, C.sum(0, keepdim=True) / total
    with torch.no_grad():
        pmi = torch.log(pij / (pi * pj))
    return torch.nan_to_num(pmi, nan=0.0, neginf=0.0).clamp(min=0.0)


def svd_embeddings(M: torch.Tensor, dim: int) -> torch.Tensor:
    """Word vectors from a truncated SVD M ~ U S V^T: the first `dim` columns of U scaled by sqrt(S). (Given.)"""
    U, S, _ = torch.linalg.svd(M)
    return U[:, :dim] * S[:dim].sqrt()


def most_similar(E: torch.Tensor, query: torch.Tensor, exclude=(), k: int = 5) -> list[int]:
    """The ids of the k rows of E with the highest cosine similarity to the vector `query`, best first,
    skipping the ids in `exclude`."""
    sims = F.normalize(E, dim=1) @ F.normalize(query, dim=0)
    sims[list(exclude)] = -math.inf
    return sims.topk(k).indices.tolist()


def analogy(E: torch.Tensor, a: int, b: int, c: int) -> int:
    """Solve a : b :: c : ? by the vector offset method: the word (other than a, b, c) whose vector is most
    cosine-similar to unit(b) - unit(a) + unit(c), where unit() scales a row of E to length 1."""
    U = F.normalize(E, dim=1)
    return most_similar(E, U[b] - U[a] + U[c], exclude=(a, b, c), k=1)[0]


def analogy_accuracy(E: torch.Tensor, vocab: dict[str, int]) -> float:
    """Fraction of the 3 * 8 * 7 analogies of the form country : capital :: country' : capital' (and likewise
    for country : language and capital : language) solved correctly. (Given.)"""
    right = total = 0
    for x, y in ((0, 1), (0, 2), (1, 2)):
        for p in COUNTRIES:
            for q in COUNTRIES:
                if p != q:
                    right += analogy(E, vocab[p[x]], vocab[p[y]], vocab[q[x]]) == vocab[q[y]]
                    total += 1
    return right / total


# ---------------------------------------------------------------------------
# Part 2: autoencoders
# ---------------------------------------------------------------------------


def pca_basis(X: torch.Tensor, k: int) -> torch.Tensor:
    """An orthonormal basis of the top-k principal subspace of X (n, d): the first k right singular vectors of
    the centered data, as the columns of a (d, k) matrix."""
    _, _, Vh = torch.linalg.svd(X - X.mean(0), full_matrices=False)
    return Vh[:k].T


def subspace_distance(A: torch.Tensor, B: torch.Tensor) -> float:
    """How different the column spaces of A and B (both d x k, full column rank) are: the spectral norm of
    P_A - P_B, where P_A = Q_A Q_A^T is the orthogonal projection onto the span of A (Q_A from a QR
    decomposition). 0 means the same subspace; 1 means some direction of one is orthogonal to the other."""
    Qa, _ = torch.linalg.qr(A)
    Qb, _ = torch.linalg.qr(B)
    return torch.linalg.matrix_norm(Qa @ Qa.T - Qb @ Qb.T, ord=2).item()


class LinearAE(nn.Module):
    """A linear autoencoder: encoder d -> k and decoder k -> d, both nn.Linear with bias. (Given.)"""

    def __init__(self, d: int, k: int, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.enc, self.dec = nn.Linear(d, k), nn.Linear(k, d)

    def forward(self, x):
        return self.dec(self.enc(x))


def low_rank_data(n: int, d: int, k: int, gen: torch.Generator, noise: float = 0.1):
    """n points near a random k-dimensional subspace of R^d, with decreasing variance along its directions and
    isotropic noise. (Given.)"""
    basis, _ = torch.linalg.qr(torch.randn(d, k, generator=gen))
    scales = torch.linspace(3.0, 1.0, k)
    return (torch.randn(n, k, generator=gen) * scales) @ basis.T + 1.0 + noise * torch.randn(n, d, generator=gen)


def train_autoencoder(model: nn.Module, X, epochs: int = 200, lr: float = 1e-2, batch: int = 128, corrupt_p: float = 0.0,
                      seed: int = 0):
    """Train to reconstruct X with mean squared error and Adam. With corrupt_p > 0, each input is corrupted with
    mask_noise(x, corrupt_p) and the target is the clean x (a denoising autoencoder). (Given.)"""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), batch):
            x = X[perm[i : i + batch]]
            inp = mask_noise(x, corrupt_p, gen) if corrupt_p > 0 else x
            loss = F.mse_loss(model(inp), x)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def mask_noise(x: torch.Tensor, p: float, gen: torch.Generator) -> torch.Tensor:
    """Masking noise: set each entry of x to 0 independently with probability p (draw torch.rand(x.shape,
    generator=gen) and zero the entries where it is below p). Do not rescale the survivors."""
    return x * (torch.rand(x.shape, generator=gen) >= p)


# ---------------------------------------------------------------------------
# Part 3: contrastive learning
# ---------------------------------------------------------------------------

SIZE = 20


def _templates() -> torch.Tensor:
    t = torch.zeros(6, 7, 7)
    r = torch.arange(7)
    t[0, 3, :] = 1
    t[0, :, 3] = 1  # plus
    t[1, r, r] = 1
    t[1, r, 6 - r] = 1  # cross
    t[2, [0, 6], :] = 1
    t[2, :, [0, 6]] = 1  # square
    d2 = (r[:, None] - 3) ** 2 + (r[None, :] - 3) ** 2
    t[3] = ((d2 >= 5) & (d2 <= 10)).float()  # ring
    t[4] = ((r[None, :] - 3).abs() * 2 <= r[:, None]).float()  # triangle
    t[5, :, 0] = 1
    t[5, 6, :] = 1  # L
    return t


def shapes(n: int, gen: torch.Generator, noise: float = 0.2):
    """n images of one of six shapes at a random position and brightness, with Gaussian noise; shape
    (n, 1, 20, 20). Labels are returned for evaluation only. (Given.)"""
    T = _templates()
    y = torch.randint(0, len(T), (n,), generator=gen)
    rows, cols = torch.randint(0, SIZE - 6, (n,), generator=gen), torch.randint(0, SIZE - 6, (n,), generator=gen)
    bright = 0.5 + torch.rand(n, generator=gen)
    X = noise * torch.randn(n, 1, SIZE, SIZE, generator=gen)
    for i in range(n):
        X[i, 0, rows[i] : rows[i] + 7, cols[i] : cols[i] + 7] += bright[i] * T[y[i]]
    return X, y


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """A random view of each image in the batch x (N, 1, 20, 20), which keeps its shape but changes everything
    else: circularly shift each image by its own random (dy, dx) with each in -4..4 (torch.roll), multiply it by
    its own random brightness factor in [0.5, 1.5), and add Gaussian noise of standard deviation 0.2. Draw, in
    this order: the shifts as torch.randint(-4, 5, (N, 2)), the factors as 0.5 + torch.rand(N), then the noise,
    all with generator=gen."""
    N = x.shape[0]
    shifts = torch.randint(-4, 5, (N, 2), generator=gen)
    factors = 0.5 + torch.rand(N, generator=gen)
    out = torch.stack([torch.roll(x[i], (int(shifts[i, 0]), int(shifts[i, 1])), dims=(-2, -1)) for i in range(N)])
    return out * factors[:, None, None, None] + 0.2 * torch.randn(x.shape, generator=gen)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """The SimCLR form of InfoNCE (normalized temperature-scaled cross-entropy). z1[i] and z2[i] (N, d) embed two
    views of image i. Normalize all 2N embeddings to unit length and stack them as z = [z1; z2]. For each of the
    2N embeddings, its positive is the other view of the same image, and the other 2N - 2 embeddings are its
    negatives: the loss for embedding a is -log(exp(s_ap / T) / sum_{b != a} exp(s_ab / T)), where s is cosine
    similarity and p the positive. Return the mean over all 2N embeddings. (Mask out b = a by setting its
    logit to -inf, then use F.cross_entropy.)"""
    N = z1.shape[0]
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    logits = z @ z.T / temperature
    logits.fill_diagonal_(-math.inf)
    targets = torch.cat([torch.arange(N, 2 * N), torch.arange(N)])
    return F.cross_entropy(logits, targets)


def alignment_uniformity(z1: torch.Tensor, z2: torch.Tensor, t: float = 2.0) -> tuple[float, float]:
    """Wang and Isola's (2020) two properties of normalized embeddings. Normalize z1 and z2 to unit length.
    Alignment: the mean over i of ||z1_i - z2_i||^2 (small when views of the same input agree). Uniformity:
    log of the mean over all pairs i < j of the rows of z1 of exp(-t ||z1_i - z1_j||^2) (very negative when the
    embeddings spread out over the sphere). Return (alignment, uniformity) as floats."""
    a, b = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    align = (a - b).pow(2).sum(1).mean().item()
    uniform = torch.pdist(a).pow(2).mul(-t).exp().mean().log().item()
    return align, uniform


class Encoder(nn.Module):
    """A small CNN mapping a (1, 20, 20) image to a 64-dimensional representation, with a two-layer projection
    head to 32 dimensions used only by the contrastive loss. (Given.)"""

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))

    def forward(self, x):
        return self.body(x)


def train_contrastive(enc: Encoder, X, steps: int = 200, batch: int = 128, lr: float = 3e-3, temperature: float = 0.2,
                      seed: int = 0) -> Encoder:
    """SimCLR without labels: two random views of each image in a batch, NT-Xent on the projection head's
    outputs. (Given.)"""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(enc.parameters(), lr=lr)
    enc.train()
    for _ in range(steps):
        x = X[torch.randint(0, len(X), (batch,), generator=gen)]
        z1, z2 = enc.head(enc(augment(x, gen))), enc.head(enc(augment(x, gen)))
        loss = nt_xent(z1, z2, temperature)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return enc


def probe_accuracy(enc: Encoder, Xtr, ytr, Xte, yte, epochs: int = 300) -> float:
    """Linear probe: train a logistic-regression classifier on the frozen, standardized representations and
    return its test accuracy. (Given.)"""
    enc.eval()
    with torch.no_grad():
        Ztr, Zte = enc(Xtr), enc(Xte)
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    Ztr, Zte = (Ztr - mu) / sd, (Zte - mu) / sd
    torch.manual_seed(0)
    clf = nn.Linear(Ztr.shape[1], int(ytr.max()) + 1)
    opt = torch.optim.Adam(clf.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        loss = F.cross_entropy(clf(Ztr), ytr)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return (clf(Zte).argmax(1) == yte).float().mean().item()
