"""Lab 04.06: convolutional networks.

Part 1: computing a convolution - direct loops, the convolution as a matrix, im2col and col2im, the convolution
        as one matrix multiplication, and its backward pass.
Part 2: receptive fields and shift equivariance.
Part 3: building blocks - counting multiply-adds, depthwise-separable convolutions, and the ResNet block.
Part 4: transfer learning - features, linear probes, and fine-tuning.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/04.06-convnets
"""

from __future__ import annotations

import copy

import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# Data (given)
# ---------------------------------------------------------------------------

SIZE = 20
SHAPE_NAMES = ["horizontal bar", "vertical bar", "plus", "cross", "square", "disk", "ring", "triangle", "L", "T"]


def _templates() -> torch.Tensor:
    """Ten 7x7 binary shapes, one per class."""
    t = torch.zeros(10, 7, 7)
    r = torch.arange(7)
    t[0, 3, :] = 1  # horizontal bar
    t[1, :, 3] = 1  # vertical bar
    t[2, 3, :] = 1  # plus
    t[2, :, 3] = 1
    t[3, r, r] = 1  # cross
    t[3, r, 6 - r] = 1
    t[4, [0, 6], :] = 1  # square outline
    t[4, :, [0, 6]] = 1
    d2 = (r[:, None] - 3) ** 2 + (r[None, :] - 3) ** 2
    t[5] = (d2 <= 9).float()  # disk
    t[6] = ((d2 >= 5) & (d2 <= 10)).float()  # ring
    t[7] = ((r[None, :] - 3).abs() * 2 <= r[:, None]).float()  # triangle
    t[8, :, 0] = 1  # L
    t[8, 6, :] = 1
    t[9, 0, :] = 1  # T
    t[9, :, 3] = 1
    return t


def shapes(n: int, gen: torch.Generator, classes=range(10), cols=None, noise: float = 0.3):
    """n grayscale SIZE x SIZE images, each one shape from `classes` at a random position, with a random
    brightness between 0.5 and 1.5 and Gaussian pixel noise. cols = (lo, hi) restricts the column of the shape's
    left edge to lo..hi inclusive (the default allows every position, 0..13). Labels are positions in
    `classes`. Returns (X of shape (n, 1, SIZE, SIZE), y). (Given.)"""
    classes = list(classes)
    lo, hi = cols if cols is not None else (0, SIZE - 7)
    T = _templates()[classes]
    y = torch.randint(0, len(classes), (n,), generator=gen)
    rows = torch.randint(0, SIZE - 6, (n,), generator=gen)
    cs = torch.randint(lo, hi + 1, (n,), generator=gen)
    bright = 0.5 + torch.rand(n, generator=gen)
    X = noise * torch.randn(n, 1, SIZE, SIZE, generator=gen)
    for i in range(n):
        X[i, 0, rows[i] : rows[i] + 7, cs[i] : cs[i] + 7] += bright[i] * T[y[i]]
    return X, y


# ---------------------------------------------------------------------------
# Part 1: computing a convolution
# ---------------------------------------------------------------------------


def out_size(n: int, k: int, stride: int = 1, padding: int = 0, dilation: int = 1) -> int:
    """Output length of a convolution along one dimension of input length n."""
    raise NotImplementedError  # TODO


def conv2d_loops(x, w, b=None, stride: int = 1, padding: int = 0):
    """Direct convolution (really cross-correlation, as in every deep learning library) with explicit loops over
    output positions. x: (N, C, H, W); w: (O, C, kh, kw); b: (O,) or None. Zero padding on all four sides.
    """
    raise NotImplementedError  # TODO


def conv_matrix(w, H: int, W: int, padding: int = 0):
    """The convolution (stride 1) as a dense matrix M with conv(x).flatten() == M @ x.flatten() for a single
    input x of shape (C, H, W). Rows are indexed by (o, i, j) and columns by (c, h, w), both in row-major order.
    """
    raise NotImplementedError  # TODO


def im2col(x, kh: int, kw: int, stride: int = 1, padding: int = 0):
    """Unfold every kh x kw patch of x (N, C, H, W) into a column: returns (N, C * kh * kw, L), where L = Ho * Wo
    patches are in row-major order and each column lists its entries in (c, di, dj) order, as F.unfold does.
    Loop over the kh * kw kernel offsets (not over output positions), taking one strided slice for each.
    """
    raise NotImplementedError  # TODO


def col2im(cols, shape, kh: int, kw: int, stride: int = 1, padding: int = 0):
    """The adjoint of im2col: add every column's entries back to the pixels they came from (pixels covered by
    several patches receive the sum). shape = (N, C, H, W) of the original input. Matches F.fold.
    """
    raise NotImplementedError  # TODO


def conv2d_im2col(x, w, b=None, stride: int = 1, padding: int = 0):
    """Convolution as one matrix multiplication: im2col, then (O, C*kh*kw) @ (N, C*kh*kw, L)."""
    raise NotImplementedError  # TODO


def conv2d_backward(x, w, grad_out, stride: int = 1, padding: int = 0):
    """Gradients of a (bias-free) convolution with respect to its input and its weights, given the gradient of
    the loss with respect to the output. Use im2col for the weight gradient and col2im for the input gradient.
    Returns (grad_x, grad_w).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: receptive fields and equivariance
# ---------------------------------------------------------------------------


def receptive_field(layers) -> int:
    """Receptive field (in input pixels, along one dimension) of one output unit of a stack of convolution or
    pooling layers, given as (kernel, stride, dilation) tuples from input to output.
    """
    raise NotImplementedError  # TODO


def empirical_receptive_field(model: nn.Module, size: int) -> int:
    """Measure the receptive field with autograd: feed a (1, 1, size, size) input of ones, take the output unit
    at the center of channel 0 (index (H_out // 2, W_out // 2)), backpropagate it, and return the number of
    input rows from the first to the last row with any nonzero gradient.
    """
    raise NotImplementedError  # TODO


def invariance_gap(f, x, shifts) -> float:
    """How much f's output changes when the input is shifted. For each (dy, dx) in shifts, circularly shift x
    with torch.roll over the last two dimensions, and compute ||f(shifted) - f(x)|| / ||f(x)|| (Frobenius
    norms over the whole batch). Return the mean over shifts. Evaluate f without gradients.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: building blocks
# ---------------------------------------------------------------------------


def conv_macs(conv: nn.Conv2d, H: int, W: int) -> int:
    """Multiply-accumulate operations of one forward pass of conv on a single (C_in, H, W) input, ignoring the
    bias. Account for stride, padding, dilation, and groups (each output channel sees C_in / groups inputs).
    """
    raise NotImplementedError  # TODO


def depthwise_separable(c_in: int, c_out: int, k: int) -> nn.Sequential:
    """A depthwise-separable convolution: a k x k depthwise convolution (one filter per input channel,
    padding k // 2) followed by a 1 x 1 pointwise convolution from c_in to c_out channels. No biases.
    """
    raise NotImplementedError  # TODO


class ResidualBlock(nn.Module):
    """The ResNet basic block: conv3x3(stride) -> BN -> ReLU -> conv3x3 -> BN, added to a shortcut, then ReLU.
    The shortcut is the identity when the shape is unchanged, and otherwise a 1x1 convolution with the same
    stride followed by BN. Convolutions have no bias (BN follows each). Name the layers conv1, bn1, conv2, bn2,
    and the shortcut `shortcut` (nn.Identity() or nn.Sequential(conv, bn))."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        """Create the layers described in the class docstring."""
        raise NotImplementedError  # TODO

    def forward(self, x):
        """relu(bn2(conv2(relu(bn1(conv1(x))))) + shortcut(x))."""
        raise NotImplementedError  # TODO


def make_cnn(n_classes: int, widths=(8, 16, 32), seed: int = 0) -> nn.Sequential:
    """A small ResNet: a 3x3 stem convolution, one ResidualBlock per width (stride 2 from the second on), global
    average pooling, and a linear classifier as the last module. (Given.)"""
    torch.manual_seed(seed)
    layers = [nn.Conv2d(1, widths[0], 3, padding=1, bias=False), nn.BatchNorm2d(widths[0]), nn.ReLU()]
    c = widths[0]
    for i, w in enumerate(widths):
        layers.append(ResidualBlock(c, w, 1 if i == 0 else 2))
        c = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, n_classes))


def make_mlp(n_classes: int, width: int = 256, seed: int = 0) -> nn.Sequential:
    """A two-hidden-layer MLP on the flattened image. (Given.)"""
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Flatten(), nn.Linear(SIZE * SIZE, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU(), nn.Linear(width, n_classes)
    )


def train(model: nn.Module, X, y, epochs: int = 10, lr: float = 3e-3, batch: int = 64, seed: int = 0, opt=None):
    """Train with AdamW (weight decay 1e-4) on shuffled minibatches, or with `opt` if given. (Given.)"""
    gen = torch.Generator().manual_seed(seed)
    opt = opt or torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    model.train()
    for _ in range(epochs):
        perm = torch.randperm(len(X), generator=gen)
        for i in range(0, len(X), batch):
            idx = perm[i : i + batch]
            loss = F.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def accuracy(model: nn.Module, X, y) -> float:
    """Classification accuracy in evaluation mode. (Given.)"""
    model.eval()
    with torch.no_grad():
        return (model(X).argmax(1) == y).float().mean().item()


# ---------------------------------------------------------------------------
# Part 4: transfer learning
# ---------------------------------------------------------------------------


def features(model: nn.Sequential, X):
    """The penultimate representation: run every module of model except the last (the classifier) in
    evaluation mode and without gradients.
    """
    raise NotImplementedError  # TODO


def linear_probe(model: nn.Sequential, X, y, n_classes: int, epochs: int = 100, lr: float = 1e-2, seed: int = 0):
    """Train a new linear classifier (torch.manual_seed(seed) before creating it) on the frozen features of
    model, using train() with the full batch (batch=len(X)). Return a classifier for images:
    nn.Sequential(*model[:-1], new_linear), in evaluation mode, so that accuracy() can score it.
    """
    raise NotImplementedError  # TODO


def fine_tune_setup(model: nn.Sequential, n_classes: int, lr: float, backbone_lr: float, seed: int = 0):
    """Prepare full fine-tuning: deep-copy model, replace its last module with a new nn.Linear for n_classes
    (torch.manual_seed(seed) before creating it), and build AdamW (weight decay 1e-4) with two parameter groups:
    the new head at lr and every other parameter at backbone_lr. Return (new_model, optimizer).
    """
    raise NotImplementedError  # TODO

