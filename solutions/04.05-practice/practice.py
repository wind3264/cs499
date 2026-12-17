"""Reference solution for lab 04.05."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# Data and model (given)
# ---------------------------------------------------------------------------


def blobs(n: int, gen: torch.Generator, d: int = 20, k: int = 10, spread: float = 1.5):
    """k Gaussian clusters in d dimensions with random centers of norm about 2 * spread. (Given.)"""
    centers = torch.randn(k, d, generator=torch.Generator().manual_seed(7)) * spread * 2 / math.sqrt(d)
    y = torch.randint(0, k, (n,), generator=gen)
    return centers[y] + torch.randn(n, d, generator=gen) / math.sqrt(d) * spread, y


def make_mlp(d_in: int = 20, width: int = 64, d_out: int = 10, depth: int = 3, seed: int = 0) -> nn.Sequential:
    """depth hidden layers of the given width with ReLU, PyTorch default initialization. (Given.)"""
    torch.manual_seed(seed)
    layers, d = [], d_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.ReLU()]
        d = width
    return nn.Sequential(*layers, nn.Linear(d, d_out))


# ---------------------------------------------------------------------------
# Part 1: gradient accumulation and clipping
# ---------------------------------------------------------------------------


def accumulated_grads(model: nn.Module, X, y, micro_batch: int) -> list[torch.Tensor]:
    """Compute the gradient of the mean cross-entropy over all of (X, y) by splitting it into consecutive
    micro-batches of at most micro_batch examples, so that no more than one micro-batch is in memory at a time.
    Weight each micro-batch's mean loss by its share of the examples so that the result equals the full-batch
    gradient. Zero the gradients first; return clones of p.grad for every parameter, in model.parameters() order."""
    model.zero_grad()
    n = len(X)
    for start in range(0, n, micro_batch):
        xb, yb = X[start:start + micro_batch], y[start:start + micro_batch]
        (F.cross_entropy(model(xb), yb) * len(xb) / n).backward()
    return [p.grad.clone() for p in model.parameters()]


def clip_grad_norm(params, max_norm: float) -> float:
    """Clip by global norm: compute the 2-norm of all gradients together; if it exceeds max_norm, multiply every
    gradient in place by max_norm / (norm + 1e-6). Return the norm before clipping, as a float."""
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g.detach() ** 2).sum() for g in grads)).item()
    if total > max_norm:
        for g in grads:
            g.mul_(max_norm / (total + 1e-6))
    return total


# ---------------------------------------------------------------------------
# Part 2: low precision
# ---------------------------------------------------------------------------


def spacing(x: float, mantissa_bits: int) -> float:
    """The gap between x > 0 and the next larger number in a binary floating-point format with the given
    number of stored mantissa bits (10 for float16, 7 for bfloat16, 23 for float32), assuming x is a normal
    number of that format: 2 ** (floor(log2 x) - mantissa_bits)."""
    return 2.0 ** (math.floor(math.log2(x)) - mantissa_bits)


def low_precision_sgd(w0: torch.Tensor, grad: torch.Tensor, lr: float, steps: int, dtype, master: bool):
    """Run `steps` SGD steps w <- w - lr * grad with a constant gradient. Without a master copy, the weights are
    stored in dtype and each update is computed and applied in dtype. With a master copy, the weights live in
    float32, the update is applied there, and a dtype copy (w.to(dtype)) is what the model would use.
    Return the final weights the model would use, converted to float32."""
    if master:
        w = w0.float().clone()
        for _ in range(steps):
            w -= lr * grad.float()
        return w.to(dtype).float()
    w = w0.to(dtype).clone()
    g = grad.to(dtype)
    for _ in range(steps):
        w -= lr * g
    return w.float()


class LossScaler:
    """Dynamic loss scaling for float16 training."""

    def __init__(self, init_scale: float = 2.0**16, growth_factor: float = 2.0, backoff_factor: float = 0.5,
                 growth_interval: int = 2000):
        self.scale = init_scale
        self.growth_factor, self.backoff_factor, self.growth_interval = growth_factor, backoff_factor, growth_interval
        self.good_steps = 0

    def scale_loss(self, loss: torch.Tensor) -> torch.Tensor:
        """Return the loss multiplied by the current scale (backpropagate this instead of the loss)."""
        return loss * self.scale

    def update(self, found_inf: bool) -> None:
        """After a step: if the gradients overflowed, multiply the scale by backoff_factor and reset the count of
        good steps. Otherwise count a good step, and after growth_interval consecutive good steps multiply the
        scale by growth_factor and reset the count."""
        if found_inf:
            self.scale *= self.backoff_factor
            self.good_steps = 0
            return
        self.good_steps += 1
        if self.good_steps == self.growth_interval:
            self.scale *= self.growth_factor
            self.good_steps = 0


def mixed_precision_train(model: nn.Module, X, y, steps: int, lr: float, dtype, scaler: LossScaler | None = None,
                          loss_multiplier: float = 1.0, batch: int = 64, seed: int = 0) -> list[float]:
    """Mixed-precision SGD. `model` holds the float32 master weights and is trained in place; a copy
    half = copy.deepcopy(model).to(dtype) does the forward and backward passes. Use
    torch.optim.SGD(model.parameters(), lr=lr / loss_multiplier) and minibatches from torch.randint with a
    generator seeded with seed. Each step:
      1. copy the master weights into half (hp.data.copy_(mp.data) casts them);
      2. loss = F.cross_entropy(half(X[idx].to(dtype)).float(), y[idx]); record loss.item();
      3. backpropagate scaler.scale_loss(loss * loss_multiplier) (just loss * loss_multiplier without a scaler);
         let s be scaler.scale (1 without a scaler);
      4. form float32 gradients hp.grad.float() / s; found_inf is True if any is inf or NaN;
      5. call scaler.update(found_inf) if there is a scaler; unless found_inf, set each master p.grad to its
         float32 gradient and take an optimizer step.
    (loss_multiplier lets a small model imitate the tiny gradients of a large one: it scales the gradients
    down and the learning rate up by the same factor, so in exact arithmetic training is unchanged.)
    Return the list of recorded losses."""
    gen = torch.Generator().manual_seed(seed)
    half = copy.deepcopy(model).to(dtype)
    opt = torch.optim.SGD(model.parameters(), lr=lr / loss_multiplier)
    losses = []
    for _ in range(steps):
        for hp, mp in zip(half.parameters(), model.parameters()):
            hp.data.copy_(mp.data)
        idx = torch.randint(0, len(X), (batch,), generator=gen)
        loss = F.cross_entropy(half(X[idx].to(dtype)).float(), y[idx])
        losses.append(loss.item())
        s = scaler.scale if scaler is not None else 1.0
        half.zero_grad()
        scaled = scaler.scale_loss(loss * loss_multiplier) if scaler is not None else loss * loss_multiplier
        scaled.backward()
        grads = [hp.grad.float() / s for hp in half.parameters()]
        found_inf = not all(torch.isfinite(g).all() for g in grads)
        if scaler is not None:
            scaler.update(found_inf)
        if not found_inf:
            for mp, g in zip(model.parameters(), grads):
                mp.grad = g
            opt.step()
    return losses


# ---------------------------------------------------------------------------
# Part 3: diagnostics and hyperparameter search
# ---------------------------------------------------------------------------


def update_ratios(model: nn.Module, optimizer: torch.optim.Optimizer, X, y) -> dict[str, float]:
    """Take one optimizer step on the mean cross-entropy of (X, y) and return, for every parameter name with
    at least two dimensions (the weight matrices), ||w_after - w_before|| / ||w_before||."""
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    optimizer.zero_grad()
    F.cross_entropy(model(X), y).backward()
    optimizer.step()
    return {name: ((p.detach() - before[name]).norm() / before[name].norm()).item()
            for name, p in model.named_parameters() if p.dim() >= 2}


def lr_finder(model: nn.Module, X, y, lr_min: float = 1e-6, lr_max: float = 10.0, steps: int = 100,
              batch: int = 64, seed: int = 0, beta: float = 0.9):
    """The learning-rate range test. Train with Adam on minibatches (indices from torch.randint with a generator
    seeded with seed), multiplying the learning rate geometrically from lr_min at step 0 to lr_max at step
    steps - 1. Track an exponentially smoothed loss avg = beta * avg + (1 - beta) * loss (avg starts at 0) and
    record its bias-corrected value avg / (1 - beta ** (t + 1)) with the step's learning rate. Stop early, after
    recording, once the smoothed loss exceeds 4 times the smallest smoothed loss so far or is not finite.
    Return the lists (lrs, smoothed_losses)."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr_min)
    lrs, losses, avg = [], [], 0.0
    for t in range(steps):
        lr = lr_min * (lr_max / lr_min) ** (t / (steps - 1))
        for group in opt.param_groups:
            group["lr"] = lr
        idx = torch.randint(0, len(X), (batch,), generator=gen)
        loss = F.cross_entropy(model(X[idx]), y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
        avg = beta * avg + (1 - beta) * loss.item()
        lrs.append(lr)
        losses.append(avg / (1 - beta ** (t + 1)))
        if not math.isfinite(losses[-1]) or losses[-1] > 4 * min(losses):
            break
    return lrs, losses


def sample_config(space: dict, gen: torch.Generator) -> dict:
    """Draw one configuration. space maps a name to (low, high, scale) with scale "log" (uniform in
    log(value)) or "linear" (uniform in value). Draw one torch.rand(1, generator=gen) per name, in the order of
    space's keys."""
    config = {}
    for name, (low, high, scale) in space.items():
        u = torch.rand(1, generator=gen).item()
        if scale == "log":
            config[name] = math.exp(math.log(low) + u * (math.log(high) - math.log(low)))
        else:
            config[name] = low + u * (high - low)
    return config


def successive_halving(configs: list[dict], train_fn, min_budget: int, eta: int = 3):
    """Successive halving. Evaluate every configuration with train_fn(config, budget) -> loss at budget
    min_budget; keep the best ceil(len / eta) (lowest loss; ties broken by original order), multiply the budget
    by eta, and repeat until one configuration is left. Return (best config, total budget spent), where the
    total is the sum of the budgets of all train_fn calls."""
    survivors, budget, spent = list(configs), min_budget, 0
    while len(survivors) > 1:
        losses = [train_fn(c, budget) for c in survivors]
        spent += budget * len(survivors)
        order = sorted(range(len(survivors)), key=lambda i: losses[i])
        survivors = [survivors[i] for i in order[:math.ceil(len(survivors) / eta)]]
        budget *= eta
    return survivors[0], spent
