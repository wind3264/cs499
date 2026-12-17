import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

import init as M


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# --- Part 1 --------------------------------------------------------------------


def test_activations():
    x = torch.linspace(-8, 8, 2001, dtype=torch.float64)
    assert torch.allclose(M.gelu(x), F.gelu(x))
    assert torch.allclose(M.gelu_tanh(x), F.gelu(x, approximate="tanh"))
    assert (M.gelu(x) - M.gelu_tanh(x)).abs().max() < 1e-3
    assert torch.allclose(M.silu(x), F.silu(x))
    blk = M.SwiGLU(16, 40)
    v = torch.randn(3, 16, generator=gen())
    manual = (F.silu(v @ blk.w1.weight.T) * (v @ blk.w3.weight.T)) @ blk.w2.weight.T
    assert torch.allclose(blk(v), manual, atol=1e-6)


# --- Part 2 --------------------------------------------------------------------


def test_initializer_statistics():
    w = torch.empty(512, 1024)
    assert torch.allclose(M.lecun_normal_(w, gen()).var(), torch.tensor(1 / 1024), rtol=0.03)
    assert torch.allclose(M.he_normal_(w, gen()).var(), torch.tensor(2 / 1024), rtol=0.03)
    M.xavier_uniform_(w, gen())
    assert torch.allclose(w.var(), torch.tensor(2 / 1536), rtol=0.03) and w.abs().max() <= math.sqrt(6 / 1536)
    a, b = torch.empty(64, 64), torch.empty(64, 64)
    assert torch.equal(M.he_normal_(a, gen(3)), M.he_normal_(b, gen(3)))  # all randomness from the generator


def test_orthogonal():
    for shape in ((64, 32), (32, 64), (50, 50)):
        w = M.orthogonal_(torch.empty(*shape), gen(), gain=2.0)
        small = min(shape)
        G = w.T @ w if shape[0] >= shape[1] else w @ w.T
        assert torch.allclose(G, 4 * torch.eye(small), atol=1e-4)
    first = torch.stack([M.orthogonal_(torch.empty(3, 3), gen(s))[0, 0] for s in range(2000)])
    assert abs(first.mean()) < 0.05 and abs((first**2).mean() - 1 / 3) < 0.03  # Haar: E q11 = 0, E q11^2 = 1/3


# --- Part 3 --------------------------------------------------------------------


def test_activation_scale_through_depth():
    x = torch.randn(256, 256, generator=gen(1))
    he = M.make_mlp(40, 256, nn.ReLU(), M.he_normal_, gen())
    stds = M.activation_stds(he, x)
    assert len(stds) == 41 and 0.3 < stds[39] < 3
    assert all(len(m._forward_hooks) == 0 for m in he)  # hooks removed
    lecun = M.make_mlp(40, 256, nn.ReLU(), M.lecun_normal_, gen())
    assert M.activation_stds(lecun, x)[39] < 1e-4  # each ReLU layer halves the variance
    big = M.make_mlp(40, 256, nn.ReLU(), M.he_normal_, gen(), scale=1.1)
    assert M.activation_stds(big, x)[39] > 10 * stds[39]


def test_grad_norms_and_dead_units():
    net = M.make_mlp(3, 32, nn.ReLU(), M.he_normal_, gen(), d_in=8)
    x, y = torch.randn(64, 8, generator=gen(1)), torch.randn(64, 1, generator=gen(2))
    norms = M.weight_grad_norms(net, x, y)
    clone = M.make_mlp(3, 32, nn.ReLU(), M.he_normal_, gen(), d_in=8)
    ((clone(x) - y) ** 2).mean().backward()
    assert np.allclose(norms, [m.weight.grad.norm().item() for m in clone if isinstance(m, nn.Linear)])
    assert M.weight_grad_norms(net, x, y) == pytest.approx(norms)  # gradients were zeroed, not accumulated
    assert M.dead_fraction(net, x) < 0.2
    with torch.no_grad():
        net[2].bias.fill_(-100.0)  # kills every unit of the second hidden layer
    assert M.dead_fraction(net, x) >= 1 / 3


# --- Part 4 --------------------------------------------------------------------


def test_gaussian_expectations():
    assert np.isclose(M.gauss_expect(lambda z: z**2, 2.5), 2.5)
    assert np.isclose(M.gauss_expect(lambda z: np.maximum(z, 0) ** 2, 3.0), 1.5, rtol=1e-3)
    relu = lambda z: np.maximum(z, 0)
    assert np.isclose(M.variance_map(relu, 2.0, 0.0, 0.7), 0.7, rtol=1e-3)  # He: variance preserved
    q = M.fixed_point(np.tanh, 2.0, 0.05)
    assert np.isclose(M.variance_map(np.tanh, 2.0, 0.05, q), q)
    assert np.isclose(M.fixed_point(np.tanh, 0.5, 0.0), 0.0, atol=1e-6)  # ordered phase: signals die


def test_chi_predicts_gradient_growth():
    dtanh = lambda z: 1 / np.cosh(z) ** 2
    assert abs(M.chi(dtanh, 1.76, M.fixed_point(np.tanh, 1.76, 0.05)) - 1) < 0.01  # the edge of chaos

    def keep(outs):
        def hook(mod, inp, out):
            out.retain_grad()
            outs.append(out)
        return hook

    for sw2 in (1.5, 2.0):
        q = M.fixed_point(np.tanh, sw2, 0.05)
        c = M.chi(dtanh, sw2, q)
        net = M.make_mlp(30, 512, nn.Tanh(), M.lecun_normal_, gen(), scale=math.sqrt(sw2))
        with torch.no_grad():
            for m in net:
                if isinstance(m, nn.Linear):
                    m.bias.normal_(0, math.sqrt(0.05), generator=gen(1))
        outs = []
        for m in net:
            if isinstance(m, nn.Linear):
                m.register_forward_hook(keep(outs))
        net(torch.randn(128, 512, generator=gen(2)) * math.sqrt(q)).sum().backward()
        ratio = outs[1].grad.pow(2).sum() / outs[29].grad.pow(2).sum()
        assert 0.5 < ratio.item() / c**28 < 2


def test_initialization_decides_trainability():
    teacher = M.make_mlp(2, 64, nn.Tanh(), M.lecun_normal_, gen(99), d_in=32)
    X = torch.randn(4096, 32, generator=gen(7))
    with torch.no_grad():
        Y = teacher(X)
        Y = (Y - Y.mean()) / Y.std()
    final = {}
    for scale in (0.5, 1.0, 2.0):
        net = M.make_mlp(20, 128, nn.ReLU(), M.he_normal_, gen(), d_in=32, scale=scale)
        opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9)
        for step in range(400):
            idx = torch.randint(0, 4096, (128,), generator=gen(step))
            loss = ((net(X[idx]) - Y[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            final[scale] = ((net(X) - Y) ** 2).mean().item()
    assert final[1.0] < 0.1 and final[0.5] > 0.8
    assert not math.isfinite(final[2.0]) or final[2.0] > 10
