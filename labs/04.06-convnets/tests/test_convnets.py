import convnets as M
import pytest
import torch
import torch.nn.functional as F
from torch import nn


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def rand(*shape, seed=0):
    return torch.randn(*shape, generator=gen(seed), dtype=torch.float64)


CASES = [(1, 0), (1, 1), (2, 1), (3, 2), (2, 0)]  # (stride, padding)


# --- Part 1: computing a convolution ---------------------------------------------------------


def test_out_size():
    for n, k, s, p, d in [(20, 3, 1, 1, 1), (20, 3, 2, 1, 1), (11, 5, 3, 2, 1), (32, 3, 1, 2, 2), (7, 7, 1, 0, 1), (9, 2, 2, 0, 1)]:
        conv = nn.Conv2d(1, 1, k, s, p, d)
        assert M.out_size(n, k, s, p, d) == conv(torch.zeros(1, 1, n, n)).shape[-1]


def test_conv2d_loops_matches_pytorch():
    x, w, b = rand(2, 3, 9, 11), rand(4, 3, 3, 3, seed=1), rand(4, seed=2)
    for s, p in CASES:
        assert torch.allclose(M.conv2d_loops(x, w, b, s, p), F.conv2d(x, w, b, s, p))
    w2 = rand(2, 3, 2, 4, seed=3)  # non-square kernel, no bias
    assert torch.allclose(M.conv2d_loops(x, w2, None, 1, 1), F.conv2d(x, w2, None, 1, 1))


def test_conv_matrix():
    x, w = rand(3, 6, 7), rand(2, 3, 3, 3, seed=1)
    for p in (0, 1):
        A = M.conv_matrix(w, 6, 7, p)
        out = F.conv2d(x[None], w, padding=p)
        assert A.shape == (out.numel(), x.numel())
        assert torch.allclose(A @ x.flatten(), out.flatten())
    A = M.conv_matrix(w, 6, 7, 0)
    # every output unit sees exactly C * kh * kw inputs, with the same weights
    assert (A != 0).sum().item() == 2 * 4 * 5 * 27
    assert torch.equal(A[0][A[0] != 0], A[1][A[1] != 0])


def test_im2col_matches_unfold():
    x = rand(2, 3, 9, 11)
    for s, p in CASES:
        for k in ((3, 3), (2, 4)):
            assert torch.equal(M.im2col(x, *k, s, p), F.unfold(x, k, padding=p, stride=s))


def test_col2im_matches_fold_and_is_the_adjoint():
    x = rand(2, 3, 9, 11)
    for s, p in CASES:
        cols = M.im2col(x, 3, 3, s, p)
        c = rand(*cols.shape, seed=4)
        back = M.col2im(c, x.shape, 3, 3, s, p)
        assert torch.allclose(back, F.fold(c, (9, 11), 3, padding=p, stride=s))
        assert torch.isclose((cols * c).sum(), (x * back).sum())  # <im2col x, c> = <x, col2im c>


def test_conv2d_im2col_matches_pytorch():
    x, w, b = rand(2, 3, 9, 11), rand(4, 3, 3, 3, seed=1), rand(4, seed=2)
    for s, p in CASES:
        assert torch.allclose(M.conv2d_im2col(x, w, b, s, p), F.conv2d(x, w, b, s, p))
        assert torch.allclose(M.conv2d_im2col(x, w, None, s, p), F.conv2d(x, w, None, s, p))


def test_conv2d_backward_matches_autograd():
    for s, p in CASES:
        x = rand(2, 3, 9, 11).requires_grad_()
        w = rand(4, 3, 3, 3, seed=1).requires_grad_()
        out = F.conv2d(x, w, None, s, p)
        g = rand(*out.shape, seed=5)
        out.backward(g)
        gx, gw = M.conv2d_backward(x.detach(), w.detach(), g, s, p)
        assert torch.allclose(gx, x.grad) and torch.allclose(gw, w.grad)


# --- Part 2: receptive fields and equivariance ------------------------------------------------


def _stack(layers):
    mods = []
    for k, s, d, kind in layers:
        if kind == "conv":
            c = nn.Conv2d(1, 1, k, s, dilation=d, bias=False)
            nn.init.constant_(c.weight, 1.0)
            mods.append(c)
        else:
            mods.append(nn.AvgPool2d(k, s))
    return nn.Sequential(*mods)


def test_receptive_field_formula():
    assert M.receptive_field([(3, 1, 1)] * 3) == 7
    assert M.receptive_field([(3, 1, 1), (3, 1, 2), (3, 1, 4)]) == 15
    assert M.receptive_field([(3, 1, 1), (3, 1, 1), (2, 2, 1)] * 2) == 16
    assert M.receptive_field([(7, 2, 1), (3, 2, 1)]) == 11


def test_receptive_field_matches_autograd():
    stacks = [
        [(3, 1, 1, "conv")] * 3,
        [(3, 1, 1, "conv"), (3, 1, 2, "conv"), (3, 1, 4, "conv")],
        [(3, 1, 1, "conv"), (2, 2, 1, "pool"), (3, 1, 1, "conv"), (2, 2, 1, "pool"), (3, 1, 1, "conv")],
        [(5, 2, 1, "conv"), (3, 2, 1, "conv"), (3, 1, 1, "conv")],
    ]
    for layers in stacks:
        expected = M.receptive_field([(k, s, d) for k, s, d, _ in layers])
        assert M.empirical_receptive_field(_stack(layers), 64) == expected


def test_invariance_gap():
    X, _ = M.shapes(64, gen(0))
    torch.manual_seed(0)
    s1 = nn.Conv2d(1, 8, 3, 1, 1, padding_mode="circular")
    s2 = nn.Conv2d(1, 8, 3, 2, 1, padding_mode="circular")
    pooled = lambda conv: lambda x: conv(x).mean((2, 3))
    shifts = [(0, 1), (1, 1), (3, 0)]
    # circular convolution followed by global pooling is exactly shift invariant
    assert M.invariance_gap(pooled(s1), X, shifts) < 1e-5
    # a stride-2 convolution is invariant only to shifts by multiples of 2
    assert M.invariance_gap(pooled(s2), X, [(0, 2), (2, 2)]) < 1e-5
    assert M.invariance_gap(pooled(s2), X, [(0, 1)]) > 0.05
    # the gap is a mean of relative changes
    f = lambda x: x.sum((1, 2, 3)) + x[:, 0, 0, 0]
    base = f(X)
    one = ((f(torch.roll(X, (0, 1), dims=(-2, -1))) - base).norm() / base.norm()).item()
    assert abs(M.invariance_gap(f, X, [(0, 1), (0, 0)]) - one / 2) < 1e-6


# --- Part 3: building blocks ------------------------------------------------------------------


def test_conv_macs():
    convs = [
        nn.Conv2d(3, 16, 3, padding=1),
        nn.Conv2d(16, 32, 3, stride=2, padding=1),
        nn.Conv2d(32, 32, 5, padding=4, dilation=2),
        nn.Conv2d(32, 32, 3, padding=1, groups=32),
        nn.Conv2d(32, 64, 1),
        nn.Conv2d(8, 8, (1, 7), padding=(0, 3), groups=4),
    ]
    for conv in convs:
        out = conv(torch.zeros(1, conv.in_channels, 23, 17))
        per_output = conv.in_channels // conv.groups * conv.kernel_size[0] * conv.kernel_size[1]
        assert M.conv_macs(conv, 23, 17) == out.numel() * per_output


def test_depthwise_separable():
    block = M.depthwise_separable(32, 64, 3)
    n = sum(p.numel() for p in block.parameters())
    assert n == 32 * 9 + 32 * 64  # against 32 * 64 * 9 for a full 3x3 convolution
    assert block(torch.zeros(2, 32, 10, 10)).shape == (2, 64, 10, 10)
    convs = [m for m in block.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 2 and convs[0].groups == 32 and convs[1].kernel_size == (1, 1)


def test_residual_block():
    x = torch.randn(4, 8, 10, 10, generator=gen())
    same = M.ResidualBlock(8, 8, 1)
    down = M.ResidualBlock(8, 16, 2)
    assert isinstance(same.shortcut, nn.Identity)
    assert same(x).shape == (4, 8, 10, 10) and down(x).shape == (4, 16, 5, 5)
    n = lambda m: sum(p.numel() for p in m.parameters())
    assert n(same) == 2 * 8 * 8 * 9 + 2 * 16
    assert n(down) == 8 * 16 * 9 + 16 * 16 * 9 + 2 * 32 + 8 * 16 + 32
    assert all(c.bias is None for c in down.modules() if isinstance(c, nn.Conv2d))
    # with the last BN's scale at zero, the block passes its input through the shortcut (the ResNet "zero-init")
    nn.init.zeros_(same.bn2.weight)
    assert torch.allclose(same(x), F.relu(x))


@pytest.fixture(scope="module")
def left_right():
    return M.shapes(1500, gen(0), cols=(0, 6)), M.shapes(1000, gen(1), cols=(7, 13))


def test_cnn_generalizes_across_positions_and_mlp_does_not(left_right):
    (Xl, yl), (Xr, yr) = left_right
    cnn = M.train(M.make_cnn(10), Xl, yl, epochs=8)
    mlp = M.train(M.make_mlp(10), Xl, yl, epochs=20)
    assert M.accuracy(cnn, Xr, yr) > 0.55  # 0.69 to 0.85 across seeds
    assert M.accuracy(mlp, Xr, yr) < 0.2  # chance is 0.1


# --- Part 4: transfer learning ----------------------------------------------------------------


@pytest.fixture(scope="module")
def source():
    X, y = M.shapes(2000, gen(10), classes=range(5))
    return M.train(M.make_cnn(5), X, y, epochs=6)


@pytest.fixture(scope="module")
def target():
    return M.shapes(100, gen(11), classes=range(5, 10)), M.shapes(1000, gen(12), classes=range(5, 10))


def test_features(source):
    X, _ = M.shapes(10, gen(3))
    source.train()
    Z = M.features(source, X)
    assert Z.shape == (10, 32) and not Z.requires_grad and not source.training


def test_linear_probe_trains_only_a_head(source, target):
    (X, y), _ = target
    before = {k: v.clone() for k, v in source.state_dict().items()}
    probe = M.linear_probe(source, X, y, 5)
    after = source.state_dict()
    assert all(torch.equal(before[k], after[k]) for k in before)  # the source model is untouched
    assert not probe.training and isinstance(probe[-1], nn.Linear) and probe[-1].out_features == 5
    assert torch.equal(probe[:-1](X[:3]), source[:-1](X[:3]))


def test_fine_tune_setup(source):
    model, opt = M.fine_tune_setup(source, 5, lr=1e-2, backbone_lr=1e-3)
    assert model is not source and model[-1] is not source[-1] and model[-1].out_features == 5
    assert torch.equal(model[0].weight, source[0].weight)
    groups = {g["lr"]: {id(p) for p in g["params"]} for g in opt.param_groups}
    assert set(groups) == {1e-2, 1e-3}
    assert groups[1e-2] == {id(p) for p in model[-1].parameters()}
    assert groups[1e-3] | groups[1e-2] == {id(p) for p in model.parameters()}
    assert all(g["weight_decay"] == 1e-4 for g in opt.param_groups)


def test_transfer_beats_training_from_scratch(source, target):
    (X, y), (Xt, yt) = target
    scratch = M.train(M.make_cnn(5), X, y, epochs=30)
    probe = M.linear_probe(source, X, y, 5)
    model, opt = M.fine_tune_setup(source, 5, lr=3e-3, backbone_lr=3e-4)
    M.train(model, X, y, epochs=30, opt=opt)
    a_scratch, a_probe, a_ft = (M.accuracy(m, Xt, yt) for m in (scratch, probe, model))
    # across seeds: scratch 0.40 to 0.57, probe 0.65 to 0.77, fine-tuning 0.71 to 0.85
    assert a_probe > a_scratch + 0.05
    assert a_ft > a_scratch + 0.15
