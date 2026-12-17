import ast
import inspect
import math
import textwrap
import time

import numpy as np
import pytest
import torch

import autodiff as ad
from autodiff import Dual, Tensor

RNG = np.random.default_rng(0)


def numerical_grad(f, x, eps=1e-6):
    """Central differences of a scalar function of a float64 array."""
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + eps
        hi = f(x)
        x[i] = old - eps
        lo = f(x)
        x[i] = old
        g[i] = (hi - lo) / (2 * eps)
    return g


def called_names(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            names.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", None))
    return names


# --- Part 1: forward mode ------------------------------------------------------


def test_dual_arithmetic():
    x = Dual(3.0, 1.0)
    y = x * x + 2 * x - 1  # derivative 2x + 2 = 8
    assert (y.val, y.dot) == pytest.approx((14.0, 8.0))
    z = 1 / x  # derivative -1/x^2
    assert (z.val, z.dot) == pytest.approx((1 / 3, -1 / 9))
    w = (x - 1) / (x + 1)  # derivative 2 / (x+1)^2 = 1/8
    assert w.dot == pytest.approx(0.125)


def test_dual_functions():
    x = Dual(0.7, 1.0)
    assert ad.d_sin(x).dot == pytest.approx(math.cos(0.7))
    assert ad.d_exp(x).dot == pytest.approx(math.exp(0.7))
    assert ad.d_log(x).dot == pytest.approx(1 / 0.7)
    y = ad.d_exp(ad.d_sin(x * x))  # chain rule
    assert y.dot == pytest.approx(math.exp(math.sin(0.49)) * math.cos(0.49) * 1.4)


def f_multi(v):
    x, y, z = v
    return ad.d_sin(x * y) + ad.d_exp(z) * x / y


def f_multi_torch(t):
    x, y, z = t
    return torch.sin(x * y) + torch.exp(z) * x / y


def test_jvp_matches_torch():
    xs, vs = [0.3, 1.7, -0.4], [1.0, -2.0, 0.5]
    val, dot = ad.jvp(f_multi, xs, vs)
    t = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
    out = f_multi_torch(t)
    (g,) = torch.autograd.grad(out, t)
    assert val == pytest.approx(out.item())
    assert dot == pytest.approx(float(g @ torch.tensor(vs, dtype=torch.float64)))


def test_forward_gradient():
    xs = [0.3, 1.7, -0.4]
    t = torch.tensor(xs, dtype=torch.float64, requires_grad=True)
    (g,) = torch.autograd.grad(f_multi_torch(t), t)
    np.testing.assert_allclose(ad.forward_gradient(f_multi, xs), g.numpy(), rtol=1e-10)


def test_jvp_of_constant():
    assert ad.jvp(lambda v: 5.0, [1.0], [1.0]) == (5.0, 0.0)


# --- Part 2: reverse mode ------------------------------------------------------


@pytest.mark.parametrize(
    ("grad_shape", "shape"),
    [((4, 3), (3,)), ((4, 3), (1, 3)), ((4, 3), (4, 1)), ((2, 4, 3), (4, 1)), ((4, 3), (4, 3)), ((4, 3), ()), ((5,), (1,))],
)
def test_unbroadcast(grad_shape, shape):
    g = RNG.normal(size=grad_shape)
    x = np.zeros(shape)
    # Reference: the gradient of sum(g * broadcast(x)) with respect to x.
    t = torch.tensor(x, requires_grad=True)
    (torch.tensor(g) * t).sum().backward()
    out = ad.unbroadcast(g, shape)
    assert out.shape == shape
    np.testing.assert_allclose(out, t.grad.numpy())


def check_against_numerical(build, *arrays):
    """build(*Tensors) -> scalar Tensor. Compares every input's .grad with central differences."""
    ts = [Tensor(a.copy()) for a in arrays]
    build(*ts).backward()
    for k, a in enumerate(arrays):

        def f(x, k=k):
            args = [Tensor(b) for b in arrays]
            args[k] = Tensor(x)
            return float(build(*args).data)

        np.testing.assert_allclose(ts[k].grad, numerical_grad(f, a.copy()), rtol=1e-5, atol=1e-7)


def test_add_mul_broadcast_grads():
    a, b, c = RNG.normal(size=(4, 3)), RNG.normal(size=(3,)), RNG.normal(size=(4, 1))
    check_against_numerical(lambda a, b, c: ((a + b) * c * a).sum(), a, b, c)


def test_matmul_grads():
    A, B = RNG.normal(size=(5, 3)), RNG.normal(size=(3, 4))
    check_against_numerical(lambda A, B: ((A @ B) * (A @ B)).sum(), A, B)


def test_relu_exp_log_grads():
    x = RNG.normal(size=(3, 4))
    x[np.abs(x) < 0.05] = 0.5  # keep away from the kink
    check_against_numerical(lambda x: (x.relu() * 2.0 + x.exp() + (x * x + 1.0).log()).sum(), x)


def test_reused_tensor_accumulates():
    x = Tensor(np.array([2.0, -1.0]))
    y = x * x + x * 3.0 + x  # 2x + 4
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [8.0, 2.0])


def test_diamond_graph_visits_each_node_once():
    x = Tensor(np.array([1.5]))
    a = x.exp()
    y = (a * a + a).sum()  # d/dx = 2 e^{2x} + e^x
    y.backward()
    np.testing.assert_allclose(x.grad, [2 * math.exp(3.0) + math.exp(1.5)])
    np.testing.assert_allclose(a.grad, [2 * math.exp(1.5) + 1])


def test_backward_twice_does_not_double():
    x = Tensor(np.array([3.0]))
    y = (x * x).sum()
    y.backward()
    y.backward()
    np.testing.assert_allclose(x.grad, [6.0])


def test_deep_chain_no_recursion_trouble():
    x = Tensor(np.array([0.5]))
    y = x
    for _ in range(500):
        y = y * 1.001
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [1.001**500])


# --- Part 3: fused operations --------------------------------------------------


def test_softmax_cross_entropy_value_and_grad():
    logits = RNG.normal(size=(6, 4)) * 3
    labels = np.array([0, 3, 1, 1, 2, 0])
    t = Tensor(logits.copy())
    loss = ad.softmax_cross_entropy(t, labels)
    ref = torch.nn.functional.cross_entropy(torch.tensor(logits, requires_grad=True), torch.tensor(labels))
    assert float(loss.data) == pytest.approx(ref.item())
    loss.backward()
    tl = torch.tensor(logits, requires_grad=True)
    torch.nn.functional.cross_entropy(tl, torch.tensor(labels)).backward()
    np.testing.assert_allclose(t.grad, tl.grad.numpy(), atol=1e-12)
    assert len(loss.parents) == 1  # one fused node


def test_softmax_cross_entropy_stable():
    t = Tensor(np.array([[1000.0, 0.0], [-1000.0, 0.0]]))
    loss = ad.softmax_cross_entropy(t, np.array([0, 0]))
    assert np.isfinite(loss.data) and float(loss.data) == pytest.approx(500.0)
    loss.backward()
    assert np.all(np.isfinite(t.grad))


def test_softmax_cross_entropy_scaled_upstream():
    logits = RNG.normal(size=(3, 3))
    t = Tensor(logits)
    (ad.softmax_cross_entropy(t, np.array([0, 1, 2])) * 3.0).backward()
    tl = torch.tensor(logits, requires_grad=True)
    (3 * torch.nn.functional.cross_entropy(tl, torch.tensor([0, 1, 2]))).backward()
    np.testing.assert_allclose(t.grad, tl.grad.numpy(), atol=1e-12)


def test_layer_norm_forward_and_backward():
    x = RNG.normal(size=(5, 8)) * 2 + 1
    w = RNG.normal(size=(5, 8))
    t = Tensor(x.copy())
    y = ad.layer_norm(t)
    tx = torch.tensor(x, requires_grad=True)
    ty = torch.nn.functional.layer_norm(tx, (8,), eps=1e-5)
    np.testing.assert_allclose(y.data, ty.detach().numpy(), atol=1e-10)
    (y * w).sum().backward()
    (ty * torch.tensor(w)).sum().backward()
    np.testing.assert_allclose(t.grad, tx.grad.numpy(), atol=1e-10)
    assert len(y.parents) == 1


def test_layer_norm_grad_is_orthogonal_to_shifts_and_scalings():
    # Adding a constant to a row, or scaling it, leaves the (eps -> 0) output unchanged, so the
    # input gradient must be orthogonal to the all-ones vector and (nearly) to x itself.
    x = RNG.normal(size=(1, 16))
    t = Tensor(x)
    (ad.layer_norm(t, eps=1e-12) * Tensor(RNG.normal(size=(1, 16)))).sum().backward()
    assert abs(t.grad.sum()) < 1e-9
    assert abs((t.grad * x).sum()) < 1e-6


def test_layer_norm_backward_is_hand_derived():
    src = inspect.getsource(ad.layer_norm)
    assert "Tensor(" in src and ".backward(" not in src


def test_train_spirals():
    start = time.perf_counter()
    params, acc = ad.train_spirals()
    assert time.perf_counter() - start < 90
    assert acc >= 0.95
    assert all(isinstance(p, Tensor) for p in params)


def test_train_spirals_uses_only_numpy_engine():
    names = called_names(ad.train_spirals)
    assert not any(n and n.startswith("torch") for n in names)
    assert "torch" not in inspect.getsource(ad.train_spirals)


# --- Part 4: second derivatives ------------------------------------------------


def quartic(x):
    return (x**4).sum() + (x[:-1] * x[1:]).sum() + torch.sin(x).sum() * x.sum()


def test_hvp_matches_hessian():
    x = torch.tensor(RNG.normal(size=6))
    v = torch.tensor(RNG.normal(size=6))
    H = torch.autograd.functional.hessian(quartic, x)
    np.testing.assert_allclose(ad.hvp(quartic, x, v).numpy(), (H @ v).numpy(), atol=1e-10)


def test_hvp_does_not_form_hessian():
    names = called_names(ad.hvp)
    assert "hessian" not in names and "jacobian" not in names


def test_hvp_large():
    n = 200_000
    x = torch.linspace(-1, 1, n, dtype=torch.float64)
    v = torch.ones(n, dtype=torch.float64)
    # f = sum x^4 / 4 has diagonal Hessian 3 x^2.
    out = ad.hvp(lambda x: (x**4).sum() / 4, x, v)
    np.testing.assert_allclose(out.numpy(), 3 * x.numpy() ** 2, atol=1e-12)


def test_hutchinson_trace():
    x = torch.tensor(RNG.normal(size=10))
    exact = float(torch.trace(torch.autograd.functional.hessian(quartic, x)))
    est = ad.hutchinson_trace(quartic, x, n_samples=2000, seed=1)
    assert est == pytest.approx(exact, rel=0.05, abs=0.5)
    # A diagonal Hessian is estimated exactly by +-1 probes, whatever the sample.
    diag = lambda x: (x**4).sum()  # noqa: E731
    assert ad.hutchinson_trace(diag, x, n_samples=1, seed=3) == pytest.approx(float((12 * x**2).sum()))
