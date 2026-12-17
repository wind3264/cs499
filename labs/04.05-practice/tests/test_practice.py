import math

import torch
import torch.nn.functional as F

import practice as M

torch.set_flush_denormal(True)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


X, Y = M.blobs(2000, gen())


# --- Part 1 --------------------------------------------------------------------


def test_accumulated_grads_match_full_batch():
    model = M.make_mlp()
    x, y = X[:250], Y[:250]
    model.zero_grad()
    F.cross_entropy(model(x), y).backward()
    full = [p.grad.clone() for p in model.parameters()]
    for micro in (250, 64, 7):  # 7 and 64 leave a smaller last micro-batch
        acc = M.accumulated_grads(model, x, y, micro)
        assert all(torch.allclose(a, f, atol=1e-6) for a, f in zip(acc, full))


def test_clip_grad_norm():
    for max_norm in (0.01, 100.0):
        a, b = M.make_mlp(), M.make_mlp()
        for m in (a, b):
            F.cross_entropy(m(X[:100]), Y[:100]).backward()
        norm = M.clip_grad_norm(list(a.parameters()), max_norm)
        ref = torch.nn.utils.clip_grad_norm_(b.parameters(), max_norm).item()
        assert math.isclose(norm, ref, rel_tol=1e-5)
        assert all(torch.allclose(p.grad, q.grad, atol=1e-7) for p, q in zip(a.parameters(), b.parameters()))
    after = torch.sqrt(sum((p.grad**2).sum() for p in a.parameters())).item()
    assert math.isclose(after, min(norm, 100.0), rel_tol=1e-4)


# --- Part 2 --------------------------------------------------------------------


def test_spacing_matches_the_formats():
    for dtype, bits in ((torch.float16, 10), (torch.bfloat16, 7), (torch.float32, 23)):
        for x in (1.0, 3.0, 0.1, 1000.0):
            t = torch.tensor(x, dtype=dtype)
            gap = (torch.nextafter(t, torch.tensor(math.inf, dtype=dtype)) - t).item()
            assert gap == M.spacing(t.item(), bits)


def test_master_weights_prevent_stagnation():
    w0, grad = torch.ones(4), -torch.ones(4)
    fp32 = M.low_precision_sgd(w0, grad, 1e-3, 1000, torch.float32, master=False)
    assert torch.allclose(fp32, torch.full((4,), 2.0), atol=1e-3)
    stuck = M.low_precision_sgd(w0, grad, 1e-3, 1000, torch.bfloat16, master=False)
    assert torch.equal(stuck, w0)  # every update is below half the spacing at 1.0, so it rounds away
    saved = M.low_precision_sgd(w0, grad, 1e-3, 1000, torch.bfloat16, master=True)
    assert torch.allclose(saved, torch.full((4,), 2.0), atol=0.01)


def test_loss_scaler_logic():
    s = M.LossScaler(init_scale=1024.0, growth_interval=3)
    assert s.scale_loss(torch.tensor(2.0)).item() == 2048.0
    s.update(True)
    assert s.scale == 512.0
    for _ in range(2):
        s.update(False)
    assert s.scale == 512.0
    s.update(True)
    s.update(False), s.update(False)
    assert s.scale == 256.0  # the overflow reset the count
    s.update(False)
    assert s.scale == 512.0


def test_float16_needs_loss_scaling():
    tiny = 1e-6  # imitate the small gradients of a large model: gradients x 1e-6, learning rate x 1e6
    runs = {}
    for name, dtype, scaler in (("fp32", torch.float32, None), ("fp16", torch.float16, None),
                                ("fp16+scaling", torch.float16, M.LossScaler()), ("bf16", torch.bfloat16, None)):
        model = M.make_mlp()
        before = [p.detach().clone() for p in model.parameters()]
        losses = M.mixed_precision_train(model, X, Y, 150, 0.1, dtype, scaler, loss_multiplier=tiny)
        runs[name] = sum(losses[-20:]) / 20
        if name == "fp16":
            assert all(torch.equal(p, q) for p, q in zip(model.parameters(), before))  # every gradient underflowed
    assert runs["fp16"] > 2.0
    assert runs["fp32"] < 0.3 and runs["fp16+scaling"] < 0.3 and runs["bf16"] < 0.3


def test_loss_scaler_backs_off_from_overflow():
    scaler = M.LossScaler(init_scale=2.0**24, growth_interval=1000)
    losses = M.mixed_precision_train(M.make_mlp(), X, Y, 300, 0.1, torch.float16, scaler)
    assert scaler.scale < 2.0**24 and sum(losses[-20:]) / 20 < 0.3


# --- Part 3 --------------------------------------------------------------------


def test_update_ratios():
    model = M.make_mlp()
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    ratios = M.update_ratios(model, torch.optim.SGD(model.parameters(), lr=0.01), X[:200], Y[:200])
    assert set(ratios) == {"0.weight", "2.weight", "4.weight", "6.weight"}
    probe = M.make_mlp()
    F.cross_entropy(probe(X[:200]), Y[:200]).backward()
    for name, p in probe.named_parameters():
        if name in ratios:
            assert math.isclose(ratios[name], (0.01 * p.grad.norm() / before[name].norm()).item(), rel_tol=1e-4)


def test_lr_finder():
    lrs, losses = M.lr_finder(M.make_mlp(), X, Y)
    assert len(lrs) == len(losses) < 100  # stopped early when the loss blew up
    assert math.isclose(lrs[0], 1e-6) and math.isclose(lrs[1] / lrs[0], (1e7) ** (1 / 99), rel_tol=1e-9)
    best = lrs[min(range(len(losses)), key=losses.__getitem__)]
    assert 1e-3 < best < 0.3
    assert losses[-1] > 4 * min(losses)


def test_random_search_beats_grid():
    space = {"lr": (1e-5, 1e-1, "log"), "dropout": (0.0, 0.5, "linear")}
    c = M.sample_config(space, gen(3))
    u = torch.rand(2, generator=gen(3))
    assert math.isclose(c["lr"], 10 ** (-5 + 4 * u[0].item()), rel_tol=1e-5)
    assert math.isclose(c["dropout"], 0.5 * u[1].item(), rel_tol=1e-5)

    def objective(cfg):  # only the learning rate matters, which the search does not know
        return (math.log10(cfg["lr"]) + 2.6) ** 2

    grid = min(objective({"lr": lr}) for lr in (1e-5, 1e-3, 1e-1) for _ in range(3))
    random_best = [min(objective(M.sample_config(space, g)) for _ in range(9)) for g in map(gen, range(30))]
    assert sum(random_best) / 30 < grid / 2


def test_successive_halving():
    configs = [{"id": i, "final": 1 + ((i * 7) % 27) / 27, "speed": 1 + (i % 5)} for i in range(27)]

    def train_fn(cfg, budget):  # learning curves that start far apart and converge to cfg["final"]
        return cfg["final"] + 2 / (1 + budget / cfg["speed"])

    best, spent = M.successive_halving(configs, train_fn, 1)
    assert spent == 27 + 9 * 3 + 3 * 9
    assert best["final"] <= sorted(c["final"] for c in configs)[2]  # among the best few, at a ninth of the cost
