import ast
import copy
import inspect
import math
import textwrap
import time

import pytest
import torch
import torch.nn.functional as F
from torch import nn

import basics as B

# --- Part 1 --------------------------------------------------------------------


def test_numerical_grad_matches_known_gradient():
    x = torch.tensor([[1.0, -2.0], [0.5, 3.0]])
    g = B.numerical_grad(lambda t: (t**3).sum() + t[0, 1] * t[1, 0], x)
    expected = 3 * x.double() ** 2
    expected[0, 1] += x[1, 0]
    expected[1, 0] += x[0, 1]
    assert g.dtype == torch.float64 and g.shape == x.shape
    torch.testing.assert_close(g, expected, rtol=1e-6, atol=1e-6)


def test_numerical_grad_does_not_modify_input():
    x = torch.tensor([1.0, 2.0, 3.0])
    before = x.clone()
    B.numerical_grad(lambda t: (t * t).sum(), x)
    assert torch.equal(x, before)


def test_logsumexp_forward():
    x = torch.tensor([[1000.0, 1000.0], [-1000.0, 0.0], [1.0, 2.0]])
    torch.testing.assert_close(B.logsumexp(x), torch.logsumexp(x, dim=-1))
    out = B.logsumexp(torch.full((2, 3), -math.inf))
    assert torch.isneginf(out).all()


def test_logsumexp_backward_gradcheck():
    x = torch.randn(4, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(B.logsumexp, (x,))


def test_logsumexp_backward_large_values():
    x = torch.tensor([[1000.0, 1001.0, 999.0]], requires_grad=True)
    B.logsumexp(x).sum().backward()
    torch.testing.assert_close(x.grad, torch.softmax(x.detach(), dim=-1))


def test_logsumexp_does_not_cheat():
    tree = ast.parse(textwrap.dedent(inspect.getsource(B.LogSumExp)))
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    for name in ("logsumexp", "softmax", "log_softmax"):
        assert name not in names, f"LogSumExp must not use {name}"


def test_round_ste():
    x = torch.tensor([0.2, 1.7, -2.6], requires_grad=True)
    y = B.round_ste(x)
    torch.testing.assert_close(y, torch.tensor([0.0, 2.0, -3.0]))
    (y * torch.tensor([1.0, 2.0, 3.0])).sum().backward()
    torch.testing.assert_close(x.grad, torch.tensor([1.0, 2.0, 3.0]))


# --- Part 2 --------------------------------------------------------------------


def test_linear():
    torch.manual_seed(0)
    layer = B.Linear(5, 3)
    assert not any(isinstance(m, nn.Linear) for m in layer.modules()), "write the layer yourself"
    names = dict(layer.named_parameters())
    assert names["weight"].shape == (3, 5) and names["bias"].shape == (3,)
    bound = 1 / math.sqrt(5)
    assert all(p.abs().max() <= bound for p in layer.parameters())
    x = torch.randn(7, 5)
    torch.testing.assert_close(layer(x), F.linear(x, names["weight"], names["bias"]))


def test_linear_init_spread():
    torch.manual_seed(0)
    w = B.Linear(400, 300).weight.detach()
    # Uniform on [-a, a] has standard deviation a / sqrt(3).
    assert abs(w.std().item() - (1 / 20) / math.sqrt(3)) < 1e-3


def test_mlp_registers_everything():
    model = B.MLP([4, 8, 8, 2])
    assert B.count_parameters(model) == (4 * 8 + 8) + (8 * 8 + 8) + (8 * 2 + 2)
    assert len(model.state_dict()) == 6
    x = torch.randn(3, 4)
    assert model(x).shape == (3, 2)


def test_mlp_count_parameters_ignores_frozen():
    model = B.MLP([4, 8, 2])
    first = next(model.parameters())
    first.requires_grad_(False)
    assert B.count_parameters(model) == (4 * 8 + 8) + (8 * 2 + 2) - first.numel()


def test_mlp_dropout_modes():
    torch.manual_seed(0)
    model = B.MLP([10, 256, 256, 3], dropout=0.5)
    x = torch.randn(8, 10)
    model.train()
    assert not torch.equal(model(x), model(x)), "dropout should make training-mode outputs random"
    model.eval()
    assert torch.equal(model(x), model(x)), "eval mode must be deterministic"


def test_mlp_last_layer_is_linear():
    model = B.MLP([3, 5, 2])
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(-1.0)
    # With all weights -1, a ReLU on the output would clamp the logits to 0.
    assert (model(torch.ones(1, 3)) < 0).all()


# --- Part 3 --------------------------------------------------------------------


def batches(loader):
    return [torch.cat([xb.flatten(), yb.float()]) for xb, yb in loader]


def test_make_loader_reproducible_shuffle():
    X, y = torch.arange(20.0).reshape(10, 2), torch.arange(10)
    a = B.make_loader(X, y, 4, shuffle=True, seed=1)
    b = B.make_loader(X, y, 4, shuffle=True, seed=1)
    epoch1_a, epoch2_a = batches(a), batches(a)
    assert all(torch.equal(u, v) for u, v in zip(epoch1_a, batches(b)))
    assert not all(torch.equal(u, v) for u, v in zip(epoch1_a, epoch2_a)), "each epoch should use a new order"
    assert [len(yb) for _, yb in a] == [4, 4, 2]


def test_make_loader_no_shuffle():
    X, y = torch.arange(20.0).reshape(10, 2), torch.arange(10)
    ys = torch.cat([yb for _, yb in B.make_loader(X, y, 3, shuffle=False)])
    assert torch.equal(ys, y)


def test_train_epoch_returns_mean_loss_per_example():
    torch.manual_seed(0)
    model = B.MLP([2, 16, 3])
    X, y = B.make_spirals(17)  # 51 examples: batches of 20, 20, 11
    loader = B.make_loader(X, y, 20, shuffle=False)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.0)  # lr 0: parameters never change
    loss = B.train_epoch(model, loader, optimizer)
    assert isinstance(loss, float)
    with torch.no_grad():
        expected = F.cross_entropy(model(X), y).item()
    assert abs(loss - expected) < 1e-5


def test_train_epoch_zeroes_gradients():
    torch.manual_seed(0)
    model = B.MLP([2, 16, 3])
    X, y = B.make_spirals(10)
    reference = copy.deepcopy(model)
    for p in model.parameters():
        p.grad = torch.full_like(p, 1e3)  # stale gradients from "somewhere else"
    lr = 0.1
    B.train_epoch(model, B.make_loader(X, y, 1000, shuffle=False), torch.optim.SGD(model.parameters(), lr=lr))
    F.cross_entropy(reference(X), y).backward()
    for p, q in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(p.detach(), (q - lr * q.grad).detach())


def test_train_epoch_sets_train_mode():
    model = B.MLP([2, 4, 3], dropout=0.5)
    model.eval()
    X, y = B.make_spirals(4)
    B.train_epoch(model, B.make_loader(X, y, 4, shuffle=False), torch.optim.SGD(model.parameters(), lr=0.01))
    assert model.training


class Spy(nn.Module):
    """Wraps a model and records the mode and grad state on every forward call."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.calls = []

    def forward(self, x):
        self.calls.append((self.training, torch.is_grad_enabled()))
        return self.inner(x)


@pytest.mark.parametrize("start_in_train", [True, False])
def test_evaluate(start_in_train):
    torch.manual_seed(0)
    spy = Spy(B.MLP([2, 16, 3], dropout=0.5))
    spy.train(start_in_train)
    X, y = B.make_spirals(20)
    loader = B.make_loader(X, y, 16, shuffle=False)
    loss, acc = B.evaluate(spy, loader)
    assert isinstance(loss, float) and isinstance(acc, float)
    assert spy.calls and all(mode is False and grad is False for mode, grad in spy.calls)
    assert spy.training == start_in_train, "evaluate must restore the previous mode"
    spy.eval()
    with torch.no_grad():
        logits = spy(X)
    assert abs(loss - F.cross_entropy(logits, y).item()) < 1e-5
    assert abs(acc - (logits.argmax(1) == y).double().mean().item()) < 1e-9


def test_fit_reaches_accuracy_quickly_and_reproducibly():
    start = time.perf_counter()
    model, history = B.fit(seed=0)
    elapsed = time.perf_counter() - start
    assert elapsed < 120, f"fit took {elapsed:.0f} s"
    assert {"train_loss", "val_loss", "val_acc"} <= set(history[-1])
    assert history[-1]["val_acc"] >= 0.95, f"final validation accuracy {history[-1]['val_acc']:.3f}"
    X, y = B.make_spirals(300, seed=123)
    _, acc = B.evaluate(model, B.make_loader(X, y, 512, shuffle=False))
    assert acc >= 0.93, f"accuracy on fresh data {acc:.3f}"
    _, history2 = B.fit(seed=0)
    assert history2[:3] == history[:3], "fit is not reproducible for a fixed seed"


def test_no_nn_linear_anywhere():
    tree = ast.parse(inspect.getsource(B))
    uses = [n for n in ast.walk(tree) if isinstance(n, ast.Attribute) and n.attr == "Linear" and getattr(n.value, "id", None) == "nn"]
    assert not uses, "use your own Linear, not nn.Linear"
