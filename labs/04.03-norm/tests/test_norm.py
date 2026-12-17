import math

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import norm as M

torch.set_flush_denormal(True)  # tiny activations in unnormalized deep nets are otherwise very slow on CPU


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# --- Part 1 --------------------------------------------------------------------


def test_batchnorm_forward_and_backward():
    x = torch.randn(32, 6, generator=gen(), dtype=torch.float64) * 3 + 1
    gamma = torch.randn(6, generator=gen(1), dtype=torch.float64)
    beta = torch.randn(6, generator=gen(2), dtype=torch.float64)
    out, cache = M.batchnorm_forward(x, gamma, beta)
    assert torch.allclose(out, F.batch_norm(x, None, None, gamma, beta, training=True))
    xr, gr, br = (t.clone().requires_grad_(True) for t in (x, gamma, beta))
    dout = torch.randn(32, 6, generator=gen(3), dtype=torch.float64)
    (F.batch_norm(xr, None, None, gr, br, training=True) * dout).sum().backward()
    dx, dgamma, dbeta = M.batchnorm_backward(dout, cache)
    assert torch.allclose(dx, xr.grad) and torch.allclose(dgamma, gr.grad) and torch.allclose(dbeta, br.grad)
    assert torch.allclose(dx.sum(0), torch.zeros(6, dtype=torch.float64), atol=1e-10)  # shifting x changes nothing


def test_batchnorm_module_matches_pytorch():
    ours, ref = M.BatchNorm(5, momentum=0.2), nn.BatchNorm1d(5, momentum=0.2)
    for s in range(4):
        x = torch.randn(16, 5, generator=gen(s)) * 2 + s
        assert torch.allclose(ours(x), ref(x), atol=1e-5)
    assert torch.allclose(ours.running_mean, ref.running_mean, atol=1e-5)
    assert torch.allclose(ours.running_var, ref.running_var, atol=1e-5)
    ours.eval(), ref.eval()
    x = torch.randn(3, 5, generator=gen(9))
    assert torch.allclose(ours(x), ref(x), atol=1e-5)
    assert torch.allclose(ours(x[:1]), ours(x)[:1])  # eval mode: no dependence on the rest of the batch


def test_layernorm_and_rmsnorm():
    x = torch.randn(4, 7, 10, generator=gen())
    ln = M.LayerNorm(10)
    with torch.no_grad():
        ln.gamma.normal_(generator=gen(1)), ln.beta.normal_(generator=gen(2))
    assert torch.allclose(ln(x), F.layer_norm(x, (10,), ln.gamma, ln.beta), atol=1e-5)
    rms = M.RMSNorm(10)
    out = rms(x)
    assert torch.allclose(out.pow(2).mean(-1), torch.ones(4, 7), atol=1e-4)
    assert torch.allclose(rms(5 * x), out, atol=1e-5)  # invariant to rescaling the input
    assert not torch.allclose(rms(x + 1), out + 0, atol=1e-2)  # but not to shifting it


def test_batch_dependence():
    a = torch.randn(8, 4, generator=gen())
    b = torch.cat([a[:1], 3 * torch.randn(7, 4, generator=gen(1))])
    bn, ln = M.BatchNorm(4), M.LayerNorm(4)
    assert not torch.allclose(bn(a)[0], bn(b)[0], atol=1e-2)  # train-mode BN: an example's output depends on its batch
    assert torch.allclose(ln(a)[0], ln(b)[0])
    out = M.BatchNorm(4)(torch.randn(2, 4, generator=gen(2)))
    assert torch.allclose(out.abs(), torch.ones(2, 4), atol=1e-2)  # batch of two: every output is +-1


def test_scale_invariance_of_normalized_weights():
    torch.manual_seed(0)
    bn = M.BatchNorm(8)
    x, t = torch.randn(64, 16), torch.randn(64, 8)
    W = torch.randn(8, 16)
    grads = []
    for c in (1.0, 10.0):
        Wc = (c * W).requires_grad_(True)
        loss = ((bn(x @ Wc.T) - t) ** 2).mean()
        loss.backward()
        grads.append((loss.item(), Wc.grad))
    assert math.isclose(grads[0][0], grads[1][0], rel_tol=1e-4)
    assert torch.allclose(grads[0][1], 10 * grads[1][1], rtol=1e-3, atol=1e-6)  # gradient scales like 1/|W|
    assert abs((grads[0][1] * W).sum()) < 1e-4 * grads[0][1].norm() * W.norm()  # and is orthogonal to W


# --- Part 2 --------------------------------------------------------------------


def test_block_arrangements():
    x = torch.randn(5, 12, generator=gen())
    for norm in ("ln", "rms"):
        torch.manual_seed(0)
        pre, post, plain = M.Block(12, norm, True, True), M.Block(12, norm, True, False), M.Block(12, norm, False, True)
        for blk in (post, plain):
            blk.load_state_dict(pre.state_dict())
        assert torch.allclose(pre(x), x + pre.branch(pre.norm(x)))
        assert torch.allclose(post(x), pre.norm(x + pre.branch(x)))
        assert torch.allclose(plain(x), pre.norm(pre.branch(x)))
    zero = M.Block(12, "ln", True, True, zero_init=True)
    assert torch.allclose(zero(x), x)  # a zero-initialized residual block starts as the identity


def test_stream_and_gradients():
    x, y = M.teacher_data(256, 32, gen())
    post = M.stream_stds(M.make_net(32, 32, 64, "ln", residual=True, prenorm=False), x)
    assert len(post) == 32 and all(abs(s - 1) < 0.05 for s in post)
    pre = M.stream_stds(M.make_net(32, 32, 64, "ln", residual=True, prenorm=True), x)
    assert pre[-1] > 2 * pre[0]  # the pre-norm residual stream grows with depth
    plain = M.block_grad_norms(M.make_net(16, 32, 64, None, residual=False), x, y)
    assert plain[0] < 1e-6 * plain[-1]  # default init, no normalization: gradients vanish
    prenorm = M.block_grad_norms(M.make_net(16, 32, 64, "ln", residual=True, final_norm=True), x, y)
    assert max(prenorm) < 3 * min(prenorm)


def test_batch_of_two_blocks_gradients():
    x = torch.randn(2, 5, generator=gen(4), dtype=torch.float64)
    out, cache = M.batchnorm_forward(x, torch.ones(5, dtype=torch.float64), torch.zeros(5, dtype=torch.float64), eps=1e-12)
    dx, _, _ = M.batchnorm_backward(torch.randn(2, 5, generator=gen(5), dtype=torch.float64), cache)
    assert dx.abs().max() < 1e-6  # the output is locally constant, so nothing flows back


# --- Part 3 --------------------------------------------------------------------


def test_what_trains():
    X, y = M.teacher_data(2048, 32, gen())
    results = {}
    for name, kw in {"plain": dict(norm=None, residual=False),
                     "prenorm": dict(norm="ln", residual=True, final_norm=True),
                     "residual": dict(norm=None, residual=True)}.items():
        results[name] = M.train(M.make_net(16, 32, 32, **kw), X, y, 300, 1e-3)
    assert results["plain"] > 0.9
    assert results["prenorm"] < 0.1 and results["residual"] < 0.1
