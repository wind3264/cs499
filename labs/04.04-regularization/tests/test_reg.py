import pytest
import torch
import torch.nn.functional as F

import reg as M

torch.set_flush_denormal(True)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


# --- Part 1 --------------------------------------------------------------------


def test_dropout():
    x = torch.ones(1000, 100)
    assert torch.equal(M.dropout(x, 0.3, training=False), x)
    out = M.dropout(x, 0.3, training=True, gen=gen())
    assert abs((out == 0).float().mean().item() - 0.3) < 0.01
    assert torch.allclose(out[out != 0], torch.full_like(out[out != 0], 1 / 0.7))
    assert abs(out.mean().item() - 1) < 0.01  # expectation preserved
    assert torch.equal(out, M.dropout(x, 0.3, training=True, gen=gen()))
    layer = M.Dropout(0.5)
    layer.eval()
    assert torch.equal(layer(x), x)


def test_dropout_is_adaptive_ridge():
    # For a linear model with dropout on its inputs, the expected squared error equals the plain squared error
    # plus a ridge penalty weighted by each feature's squared norm: p / (1 - p) * sum_j w_j^2 ||x_j||^2.
    X = torch.randn(20, 5, generator=gen(1), dtype=torch.float64)
    w = torch.randn(5, generator=gen(2), dtype=torch.float64)
    y = torch.randn(20, generator=gen(3), dtype=torch.float64)
    p = 0.4
    g = gen(4)
    mc = torch.stack([((y - M.dropout(X, p, True, g) @ w) ** 2).sum() for _ in range(20000)]).mean()
    exact = ((y - X @ w) ** 2).sum() + p / (1 - p) * (w**2 * (X**2).sum(0)).sum()
    assert abs(mc.item() - exact.item()) < 0.02 * exact.item()


def test_drop_path():
    x = torch.ones(4000, 3, 5)
    out = M.drop_path(x, 0.25, training=True, gen=gen())
    per_example = out.flatten(1)
    assert torch.all((per_example == 0).all(1) | (per_example == 1 / 0.75).all(1))  # all or nothing per example
    assert abs((per_example[:, 0] == 0).float().mean().item() - 0.25) < 0.03
    assert torch.equal(M.drop_path(x, 0.25, training=False), x)


def test_smoothed_cross_entropy():
    logits = torch.randn(16, 8, generator=gen())
    y = torch.randint(0, 8, (16,), generator=gen(1))
    assert torch.allclose(M.smoothed_cross_entropy(logits, y, 0.0), F.cross_entropy(logits, y))
    assert torch.allclose(M.smoothed_cross_entropy(logits, y, 0.1), F.cross_entropy(logits, y, label_smoothing=0.1))
    # with smoothing, the loss of a perfectly confident correct prediction grows without bound
    big = torch.zeros(1, 8)
    big[0, 3] = 1e3
    assert M.smoothed_cross_entropy(big, torch.tensor([3]), 0.1) > 50


def test_random_shift():
    X = torch.randn(50, 64, generator=gen())
    out = M.random_shift(X, gen(1))
    assert torch.equal(out, M.random_shift(X, gen(1)))
    shifts = set()
    for i in range(50):
        matches = [s for s in range(64) if torch.equal(out[i], torch.roll(X[i], s))]
        assert len(matches) == 1
        shifts.add(matches[0])
    assert len(shifts) > 20


def test_mixup():
    torch.manual_seed(0)
    X = torch.randn(32, 64, generator=gen())
    Y = F.one_hot(torch.randint(0, 8, (32,), generator=gen(1)), 8).float()
    Xm, Ym, lam = M.mixup(X, Y, 0.4, gen(2))
    perm = torch.randperm(32, generator=gen(2))
    assert 0 <= lam <= 1
    assert torch.allclose(Xm, lam * X + (1 - lam) * X[perm]) and torch.allclose(Ym, lam * Y + (1 - lam) * Y[perm])
    assert torch.allclose(Ym.sum(1), torch.ones(32))


# --- Part 2 --------------------------------------------------------------------


@pytest.fixture(scope="module")
def data():
    X, y = M.make_signals(500, gen(0))
    Xv, yv = M.make_signals(1000, gen(1))
    return X, y, Xv, yv


def test_memorizes_random_labels(data):
    X, y, Xv, yv = data
    random_labels = torch.randint(0, M.N_CLASSES, (len(X),), generator=gen(5))
    hist = M.train(M.make_mlp(), X, random_labels, Xv, yv, 60)
    assert hist[-1][0] == 1.0 and hist[-1][1] < 0.2  # perfect training accuracy, chance on new data


def test_augmentation_beats_overfitting(data):
    X, y, Xv, yv = data
    base = M.train(M.make_mlp(), X, y, Xv, yv, 60)
    aug = M.train(M.make_mlp(), X, y, Xv, yv, 60, shift_aug=True)
    assert base[-1][0] == 1.0 and base[-1][1] < 0.5
    assert aug[-1][1] > base[-1][1] + 0.2  # the right invariance is worth more than any generic regularizer


def test_label_smoothing_lowers_confidence(data):
    X, y, Xv, yv = data
    plain, smooth = M.make_mlp(), M.make_mlp()
    M.train(plain, X, y, Xv, yv, 40)
    M.train(smooth, X, y, Xv, yv, 40, label_smoothing=0.2)
    c_plain, _ = M.confidence_and_accuracy(plain, Xv, yv)
    c_smooth, _ = M.confidence_and_accuracy(smooth, Xv, yv)
    assert c_smooth < c_plain - 0.1
