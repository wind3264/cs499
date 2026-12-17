import numpy as np

import dimred as M


def six_clusters(n_per, rng):
    centers = 3 * rng.standard_normal((6, 50))
    labels = np.repeat(np.arange(6), n_per)
    return centers[labels] + rng.standard_normal((6 * n_per, 50)), labels


# --- Part 1 --------------------------------------------------------------------


def test_pca_matches_eigendecomposition():
    X = M.low_rank_data(300, 20, 3, 0.3, np.random.default_rng(0))
    mean, C, var, Z = M.pca(X, 5)
    lam = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    assert np.allclose(mean, X.mean(0)) and np.allclose(var, lam[:5])
    assert np.allclose(C @ C.T, np.eye(5))
    assert np.allclose(Z, (X - mean) @ C.T)
    evr = M.explained_variance_ratio(X)
    assert len(evr) == 20 and np.isclose(evr.sum(), 1) and np.all(np.diff(evr) <= 1e-12)


def test_reconstruction_error_and_optimality():
    rng = np.random.default_rng(1)
    X = M.low_rank_data(300, 20, 3, 0.3, rng)
    n = len(X)
    lam = np.linalg.eigvalsh(np.cov(X.T))[::-1]
    for k in (1, 3, 8):
        mean, C, var, Z = M.pca(X, k)
        err = ((X - M.reconstruct(mean, C, Z)) ** 2).sum()
        assert np.isclose(err, (n - 1) * lam[k:].sum())  # the discarded variance
        Q = np.linalg.qr(rng.standard_normal((20, k)))[0].T  # any other k-dimensional subspace does worse
        assert ((X - mean - (X - mean) @ Q.T @ Q) ** 2).sum() > err


# --- Part 2 --------------------------------------------------------------------


def test_ppca_mle():
    X = M.low_rank_data(400, 15, 3, 0.3, np.random.default_rng(2))
    mu, W, s2 = M.ppca_mle(X, 3)
    lam = np.linalg.eigvalsh(np.cov(X.T, bias=True))[::-1]
    assert np.isclose(s2, lam[3:].mean()) and W.shape == (15, 3)
    assert np.allclose(np.linalg.eigvalsh(W.T @ W)[::-1], lam[:3] - s2)
    C = W @ W.T + s2 * np.eye(15)
    direct = sum(-0.5 * (x - mu) @ np.linalg.solve(C, x - mu) for x in X) - 0.5 * len(X) * np.linalg.slogdet(2 * np.pi * C)[1]
    best = M.ppca_loglik(X, mu, W, s2)
    assert np.isclose(best, direct)
    R = np.linalg.qr(np.random.default_rng(3).standard_normal((3, 3)))[0]
    assert np.isclose(M.ppca_loglik(X, mu, W @ R, s2), best)  # W is identified only up to rotation
    for W2, s22 in ((1.1 * W, s2), (W, 1.2 * s2), (0.9 * W, 0.9 * s2)):
        assert M.ppca_loglik(X, mu, W2, s22) < best


def test_ppca_heldout_selects_dimension():
    X = M.low_rank_data(1000, 50, 5, 0.3, np.random.default_rng(1))
    tr, te = X[:500], X[500:]
    scores = [M.ppca_loglik(te, *M.ppca_mle(tr, k)) for k in range(11)]
    assert int(np.argmax(scores)) == 5
    train = [M.ppca_loglik(tr, *M.ppca_mle(tr, k)) for k in range(11)]
    assert np.all(np.diff(train) > 0)  # training likelihood always prefers more components


# --- Part 3 --------------------------------------------------------------------


def test_conditional_p_and_joint_p():
    rng = np.random.default_rng(4)
    X = rng.standard_normal((60, 5))
    d2 = M.sq_dists(X[:1], X[1:]).ravel()
    for perp in (5.0, 20.0):
        p, beta = M.conditional_p(d2, perp)
        assert np.isclose(p.sum(), 1) and np.isclose(-np.sum(p * np.log(p)), np.log(perp), atol=1e-4)
    P = M.joint_p(X, 10.0)
    assert np.allclose(P, P.T) and np.isclose(P.sum(), 1) and np.all(np.diag(P) == 0)


def test_tsne_grad_finite_differences():
    rng = np.random.default_rng(5)
    P = M.joint_p(rng.standard_normal((12, 4)), 4.0)
    Y = rng.standard_normal((12, 2))
    kl, g = M.tsne_grad(P, Y)
    assert kl > 0
    num = np.zeros_like(Y)
    for idx in np.ndindex(*Y.shape):
        E = np.zeros_like(Y)
        E[idx] = 1e-6
        num[idx] = (M.tsne_grad(P, Y + E)[0] - M.tsne_grad(P, Y - E)[0]) / 2e-6
    assert np.allclose(g, num, atol=1e-6)


def test_tsne_embeds_clusters():
    X, labels = six_clusters(30, np.random.default_rng(2))
    Y, kl = M.tsne(X, np.random.default_rng(3), perplexity=15.0, n_iter=400)
    _, _, _, Z = M.pca(X, 2)
    assert M.knn_preservation(X, Y) > M.knn_preservation(X, Z) + 0.1
    centroids = np.array([Y[labels == k].mean(0) for k in range(6)])
    assert np.mean(M.sq_dists(Y, centroids).argmin(1) == labels) == 1.0
    assert M.knn_preservation(X, X) == 1.0


# --- Part 4 --------------------------------------------------------------------


def test_kde():
    rng = np.random.default_rng(6)
    Xtr = rng.standard_normal((50, 1))
    grid = np.linspace(-8, 8, 4001)[:, None]
    dens = np.exp(M.kde_logpdf(Xtr, grid, 0.4))
    assert np.isclose(np.trapezoid(dens, grid.ravel()), 1, atol=1e-6)
    X2 = rng.standard_normal((30, 2))
    q = rng.standard_normal((4, 2))
    direct = np.log(np.mean(np.exp(-M.sq_dists(q, X2) / (2 * 0.5**2)), axis=1) / (2 * np.pi * 0.5**2))
    assert np.allclose(M.kde_logpdf(X2, q, 0.5), direct)
    far = np.array([[1e3, 1e3]])
    assert np.isfinite(M.kde_logpdf(X2, far, 0.1)).all()
    assert np.isclose(M.kde_loo_loglik(X2, 0.5), sum(M.kde_logpdf(np.delete(X2, i, 0), X2[i:i + 1], 0.5)[0] for i in range(30)))


def test_bandwidth_and_anomalies():
    Xr, lr = M.ring_with_anomalies(500, 25, np.random.default_rng(6))
    normal = Xr[lr == 0]
    hs = [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
    h_loo = hs[int(np.argmax([M.kde_loo_loglik(normal, h) for h in hs]))]
    h_silver = M.silverman_bandwidth(normal)
    assert h_loo == 0.2 and 0.7 < h_silver < 0.8  # Silverman assumes one Gaussian bump and oversmooths a ring
    Xt, lt = M.ring_with_anomalies(500, 50, np.random.default_rng(7))
    assert M.auc(-M.kde_logpdf(normal, Xt, h_loo), lt) > 0.99
    assert M.auc(M.mahalanobis_scores(normal, Xt), lt) < 0.05  # the anomalies sit at the mean
