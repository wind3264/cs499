import math

import numpy as np
import pytest
import torch

import optim2 as O


def steps_to(xs, tol=1e-6):
    hit = np.linalg.norm(xs, axis=1) < tol
    return int(np.argmax(hit)) if hit.any() else len(xs)


# --- Part 1 --------------------------------------------------------------------


def test_momentum_first_steps():
    g = lambda x: 2 * x  # noqa: E731
    hb = O.heavy_ball(g, np.array([1.0]), 0.1, 0.5, 2)
    np.testing.assert_allclose(hb[:, 0], [1.0, 0.8, 0.8 - 0.1 * 1.6 + 0.5 * (0.8 - 1.0)])
    nag = O.nesterov(g, np.array([1.0]), 0.1, 0.5, 2)
    y = 0.8 + 0.5 * (0.8 - 1.0)
    np.testing.assert_allclose(nag[:, 0], [1.0, 0.8, y - 0.1 * 2 * y])


def test_optimal_params():
    lr, beta = O.optimal_heavy_ball_params(100.0, 1.0)
    assert lr == pytest.approx(4 / 121)
    assert beta == pytest.approx((9 / 11) ** 2)


def test_momentum_speedup():
    H = np.diag([1.0, 100.0])
    grad = lambda x: H @ x  # noqa: E731
    x0 = np.array([1.0, 1.0])
    gd = steps_to(O.heavy_ball(grad, x0, 2 / 101, 0.0, 3000))  # beta = 0 is plain gradient descent
    hb = steps_to(O.heavy_ball(grad, x0, *O.optimal_heavy_ball_params(100, 1), 3000))
    nag = steps_to(O.nesterov(grad, x0, 1 / 100, 9 / 11, 3000))
    assert 650 < gd < 760
    assert hb < 110 and nag < 200


# --- Part 2 --------------------------------------------------------------------


@pytest.mark.parametrize("decoupled", [True, False])
def test_adamw_matches_torch(decoupled):
    g = torch.Generator().manual_seed(0)
    shapes = [(5, 3), (3,), (2, 2, 2)]
    ours = [torch.randn(*s, generator=g, dtype=torch.float64) for s in shapes]
    theirs = [p.clone().requires_grad_() for p in ours]
    cls = torch.optim.AdamW if decoupled else torch.optim.Adam
    ref = cls(theirs, lr=0.01, betas=(0.8, 0.99), eps=1e-6, weight_decay=0.1)
    opt = O.AdamW(ours, lr=0.01, betas=(0.8, 0.99), eps=1e-6, weight_decay=0.1, decoupled=decoupled)
    for _ in range(30):
        grads = [torch.randn(*s, generator=g, dtype=torch.float64) for s in shapes]
        for p, gr in zip(theirs, grads):
            p.grad = gr.clone()
        ref.step()
        opt.step(grads)
    for a, b in zip(ours, theirs):
        torch.testing.assert_close(a, b.detach(), rtol=1e-12, atol=1e-12)


def test_adam_first_step_is_sign_descent_and_scale_invariant():
    p = torch.zeros(4, dtype=torch.float64)
    opt = O.AdamW([p], lr=0.1, eps=1e-12)
    opt.step([torch.tensor([3.0, -0.001, 1000.0, -7.0], dtype=torch.float64)])
    torch.testing.assert_close(p, torch.tensor([-0.1, 0.1, -0.1, 0.1], dtype=torch.float64))
    # Rescaling one coordinate's gradients by a constant does not change Adam's path.
    g = torch.Generator().manual_seed(1)
    grads = [torch.randn(3, generator=g, dtype=torch.float64) for _ in range(20)]
    a, b = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64)
    oa, ob = O.AdamW([a], lr=0.1, eps=1e-15), O.AdamW([b], lr=0.1, eps=1e-15)
    scale = torch.tensor([1.0, 1e3, 1e-3], dtype=torch.float64)
    for gr in grads:
        oa.step([gr])
        ob.step([gr * scale])
    torch.testing.assert_close(a, b)


# --- Part 3 --------------------------------------------------------------------


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)


@pytest.mark.parametrize("shape", [(6, 6), (10, 4), (4, 10)])
def test_polar_factor(shape):
    G = rand(*shape)
    Q = O.polar_factor(G)
    k = min(shape)
    assert Q.shape == G.shape
    torch.testing.assert_close(Q.T @ Q if shape[0] >= shape[1] else Q @ Q.T, torch.eye(k, dtype=torch.float64))
    P = Q.T @ G if shape[0] >= shape[1] else G @ Q.T  # the symmetric PSD factor of the polar decomposition
    torch.testing.assert_close(P, P.T)
    assert torch.linalg.eigvalsh(P).min() > -1e-10


@pytest.mark.parametrize("shape", [(32, 32), (64, 16), (16, 64)])
def test_newton_schulz(shape):
    G = rand(*shape, seed=1)
    U, S, Vh = torch.linalg.svd(G, full_matrices=False)
    X = O.newton_schulz(G)
    assert X.shape == G.shape
    D = U.T @ X @ Vh.T  # NS keeps the singular vectors: this is diagonal
    off = D - torch.diag(torch.diag(D))
    assert off.abs().max() < 1e-10
    s = torch.diag(D)[S / S.norm() > 0.01]
    # Five steps of the quintic move every singular value that is not tiny to near 1 (not exactly 1).
    # Tiny ones (a square Gaussian matrix usually has one) need more steps; Muon accepts that.
    assert s.min() > 0.6 and s.max() < 1.25
    exact = O.newton_schulz(G, 40, (1.5, -0.5, 0.0))  # the classical cubic iteration converges exactly
    torch.testing.assert_close(exact, O.polar_factor(G), rtol=0, atol=1e-10)


@pytest.mark.parametrize("shape", [(8, 8), (12, 5)])
def test_shampoo_one_step_is_orthogonalization(shape):
    G = rand(*shape, seed=2)
    torch.testing.assert_close(O.shampoo_direction(G), O.polar_factor(G), rtol=0, atol=1e-8)


def test_muon_matches_torch():
    shapes = [(48, 16), (16, 32)]
    ours = [rand(*s, seed=3 + i) for i, s in enumerate(shapes)]
    theirs = [p.clone().float().requires_grad_() for p in ours]
    ref = torch.optim.Muon(theirs, lr=0.02, weight_decay=0.1, momentum=0.9)
    opt = O.Muon(ours, lr=0.02, weight_decay=0.1, momentum=0.9)
    for k in range(5):
        grads = [rand(*s, seed=100 + 10 * k + i) for i, s in enumerate(shapes)]
        for p, gr in zip(theirs, grads):
            p.grad = gr.float()
        ref.step()
        opt.step(grads)
    for a, b in zip(ours, theirs):
        # torch runs Newton-Schulz in bfloat16, so agreement is only to a few parts in a thousand of a step.
        torch.testing.assert_close(a, b.detach().double(), rtol=0, atol=0.02 * 5 * 0.03)


def test_training_race():
    sgdm = O.train_student(lambda ps: [O.SGDMomentum(ps, 0.1)])
    adamw = O.train_student(lambda ps: [O.AdamW(ps, 1e-2)])
    muon = O.train_student(lambda ps: [O.Muon(ps[:2], 0.02), O.AdamW(ps[2:], 1e-2)])
    assert len(muon) == 15
    assert max(sgdm[-1], adamw[-1], muon[-1]) < 0.08  # all learn the teacher (target variance 0.86)
    assert muon[-1] < 0.9 * adamw[-1] and adamw[-1] < sgdm[-1]


# --- Part 4 --------------------------------------------------------------------


def test_es_gradient_unbiased():
    f = lambda x: float(np.sum((x - np.arange(5)) ** 2))  # noqa: E731
    est = O.es_gradient(f, np.zeros(5), 0.1, 20_000, np.random.default_rng(0))
    np.testing.assert_allclose(est, -2 * np.arange(5), atol=0.25)
    small = [np.linalg.norm(O.es_gradient(f, np.zeros(5), 0.1, 10, np.random.default_rng(s)) + 2 * np.arange(5)) for s in range(50)]
    big = [np.linalg.norm(O.es_gradient(f, np.zeros(5), 0.1, 1000, np.random.default_rng(s)) + 2 * np.arange(5)) for s in range(50)]
    assert np.mean(big) < np.mean(small) / 5  # error falls like 1 / sqrt(n)


def test_es_minimizes_piecewise_constant_function():
    # Its gradient is zero almost everywhere, so gradient descent cannot move; ES optimizes the smoothed version.
    f = lambda x: float(np.sum(np.floor(10 * (x - 1) ** 2)) / 10)  # noqa: E731
    x, values = O.es_minimize(f, np.zeros(10), 0.05, 0.3, 50, 300, np.random.default_rng(0))
    assert values.shape == (300,)
    assert values[-1] == 0.0
    np.testing.assert_allclose(x, np.ones(10), atol=0.32)
