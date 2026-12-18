"""Reference solution for lab 04.06."""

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
    return (n + 2 * padding - dilation * (k - 1) - 1) // stride + 1


def conv2d_loops(x, w, b=None, stride: int = 1, padding: int = 0):
    """Direct convolution (really cross-correlation, as in every deep learning library) with explicit loops over
    output positions. x: (N, C, H, W); w: (O, C, kh, kw); b: (O,) or None. Zero padding on all four sides."""
    N, _, H, W = x.shape
    O, _, kh, kw = w.shape
    xp = F.pad(x, (padding, padding, padding, padding))
    Ho, Wo = out_size(H, kh, stride, padding), out_size(W, kw, stride, padding)
    out = torch.zeros(N, O, Ho, Wo, dtype=x.dtype)
    for i in range(Ho):
        for j in range(Wo):
            patch = xp[:, :, i * stride : i * stride + kh, j * stride : j * stride + kw]  # (N, C, kh, kw)
            out[:, :, i, j] = torch.einsum("nchw,ochw->no", patch, w)
    if b is not None:
        out += b[None, :, None, None]
    return out


def conv_matrix(w, H: int, W: int, padding: int = 0):
    """The convolution (stride 1) as a dense matrix M with conv(x).flatten() == M @ x.flatten() for a single
    input x of shape (C, H, W). Rows are indexed by (o, i, j) and columns by (c, h, w), both in row-major order."""
    O, C, kh, kw = w.shape
    Ho, Wo = out_size(H, kh, 1, padding), out_size(W, kw, 1, padding)
    M = torch.zeros(O, Ho, Wo, C, H, W, dtype=w.dtype)
    for i in range(Ho):
        for j in range(Wo):
            for di in range(kh):
                for dj in range(kw):
                    h, v = i + di - padding, j + dj - padding
                    if 0 <= h < H and 0 <= v < W:
                        M[:, i, j, :, h, v] = w[:, :, di, dj]
    return M.reshape(O * Ho * Wo, C * H * W)


def im2col(x, kh: int, kw: int, stride: int = 1, padding: int = 0):
    """Unfold every kh x kw patch of x (N, C, H, W) into a column: returns (N, C * kh * kw, L), where L = Ho * Wo
    patches are in row-major order and each column lists its entries in (c, di, dj) order, as F.unfold does.
    Loop over the kh * kw kernel offsets (not over output positions), taking one strided slice for each."""
    N, C, H, W = x.shape
    xp = F.pad(x, (padding, padding, padding, padding))
    Ho, Wo = out_size(H, kh, stride, padding), out_size(W, kw, stride, padding)
    cols = torch.empty(N, C, kh, kw, Ho, Wo, dtype=x.dtype)
    for di in range(kh):
        for dj in range(kw):
            cols[:, :, di, dj] = xp[:, :, di : di + stride * (Ho - 1) + 1 : stride, dj : dj + stride * (Wo - 1) + 1 : stride]
    return cols.reshape(N, C * kh * kw, Ho * Wo)


def col2im(cols, shape, kh: int, kw: int, stride: int = 1, padding: int = 0):
    """The adjoint of im2col: add every column's entries back to the pixels they came from (pixels covered by
    several patches receive the sum). shape = (N, C, H, W) of the original input. Matches F.fold."""
    N, C, H, W = shape
    Ho, Wo = out_size(H, kh, stride, padding), out_size(W, kw, stride, padding)
    cols = cols.reshape(N, C, kh, kw, Ho, Wo)
    xp = torch.zeros(N, C, H + 2 * padding, W + 2 * padding, dtype=cols.dtype)
    for di in range(kh):
        for dj in range(kw):
            xp[:, :, di : di + stride * (Ho - 1) + 1 : stride, dj : dj + stride * (Wo - 1) + 1 : stride] += cols[:, :, di, dj]
    return xp[:, :, padding : padding + H, padding : padding + W]


def conv2d_im2col(x, w, b=None, stride: int = 1, padding: int = 0):
    """Convolution as one matrix multiplication: im2col, then (O, C*kh*kw) @ (N, C*kh*kw, L)."""
    N, _, H, W = x.shape
    O, _, kh, kw = w.shape
    Ho, Wo = out_size(H, kh, stride, padding), out_size(W, kw, stride, padding)
    out = w.reshape(O, -1) @ im2col(x, kh, kw, stride, padding)
    if b is not None:
        out = out + b[None, :, None]
    return out.reshape(N, O, Ho, Wo)


def conv2d_backward(x, w, grad_out, stride: int = 1, padding: int = 0):
    """Gradients of a (bias-free) convolution with respect to its input and its weights, given the gradient of
    the loss with respect to the output. Use im2col for the weight gradient and col2im for the input gradient.
    Returns (grad_x, grad_w)."""
    N = x.shape[0]
    O, _, kh, kw = w.shape
    g = grad_out.reshape(N, O, -1)  # (N, O, L)
    cols = im2col(x, kh, kw, stride, padding)  # (N, C*kh*kw, L)
    grad_w = torch.einsum("nol,nkl->ok", g, cols).reshape(w.shape)
    grad_cols = w.reshape(O, -1).T @ g  # (N, C*kh*kw, L)
    grad_x = col2im(grad_cols, x.shape, kh, kw, stride, padding)
    return grad_x, grad_w


# ---------------------------------------------------------------------------
# Part 2: receptive fields and equivariance
# ---------------------------------------------------------------------------


def receptive_field(layers) -> int:
    """Receptive field (in input pixels, along one dimension) of one output unit of a stack of convolution or
    pooling layers, given as (kernel, stride, dilation) tuples from input to output."""
    r, jump = 1, 1
    for k, s, d in layers:
        r += (k - 1) * d * jump
        jump *= s
    return r


def empirical_receptive_field(model: nn.Module, size: int) -> int:
    """Measure the receptive field with autograd: feed a (1, 1, size, size) input of ones, take the output unit
    at the center of channel 0 (index (H_out // 2, W_out // 2)), backpropagate it, and return the number of
    input rows from the first to the last row with any nonzero gradient."""
    x = torch.ones(1, 1, size, size, requires_grad=True)
    out = model(x)
    out[0, 0, out.shape[2] // 2, out.shape[3] // 2].backward()
    rows = torch.nonzero(x.grad[0, 0].abs().sum(1) > 0).flatten()
    return int(rows.max() - rows.min() + 1)


def invariance_gap(f, x, shifts) -> float:
    """How much f's output changes when the input is shifted. For each (dy, dx) in shifts, circularly shift x
    with torch.roll over the last two dimensions, and compute ||f(shifted) - f(x)|| / ||f(x)|| (Frobenius
    norms over the whole batch). Return the mean over shifts. Evaluate f without gradients."""
    with torch.no_grad():
        base = f(x)
        gaps = [((f(torch.roll(x, s, dims=(-2, -1))) - base).norm() / base.norm()).item() for s in shifts]
    return sum(gaps) / len(gaps)


# ---------------------------------------------------------------------------
# Part 3: building blocks
# ---------------------------------------------------------------------------


def conv_macs(conv: nn.Conv2d, H: int, W: int) -> int:
    """Multiply-accumulate operations of one forward pass of conv on a single (C_in, H, W) input, ignoring the
    bias. Account for stride, padding, dilation, and groups (each output channel sees C_in / groups inputs)."""
    Ho = out_size(H, conv.kernel_size[0], conv.stride[0], conv.padding[0], conv.dilation[0])
    Wo = out_size(W, conv.kernel_size[1], conv.stride[1], conv.padding[1], conv.dilation[1])
    k = conv.kernel_size[0] * conv.kernel_size[1]
    return conv.out_channels * Ho * Wo * (conv.in_channels // conv.groups) * k


def depthwise_separable(c_in: int, c_out: int, k: int) -> nn.Sequential:
    """A depthwise-separable convolution: a k x k depthwise convolution (one filter per input channel,
    padding k // 2) followed by a 1 x 1 pointwise convolution from c_in to c_out channels. No biases."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_in, k, padding=k // 2, groups=c_in, bias=False),
        nn.Conv2d(c_in, c_out, 1, bias=False),
    )


class ResidualBlock(nn.Module):
    """The ResNet basic block: conv3x3(stride) -> BN -> ReLU -> conv3x3 -> BN, added to a shortcut, then ReLU.
    The shortcut is the identity when the shape is unchanged, and otherwise a 1x1 convolution with the same
    stride followed by BN. Convolutions have no bias (BN follows each). Name the layers conv1, bn1, conv2, bn2,
    and the shortcut `shortcut` (nn.Identity() or nn.Sequential(conv, bn))."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        if stride == 1 and c_in == c_out:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False), nn.BatchNorm2d(c_out))

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        return F.relu(self.bn2(self.conv2(h)) + self.shortcut(x))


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
    evaluation mode and without gradients."""
    model.eval()
    with torch.no_grad():
        return model[:-1](X)


def linear_probe(model: nn.Sequential, X, y, n_classes: int, epochs: int = 100, lr: float = 1e-2, seed: int = 0):
    """Train a new linear classifier (torch.manual_seed(seed) before creating it) on the frozen features of
    model, using train() with the full batch (batch=len(X)). Return a classifier for images:
    nn.Sequential(*model[:-1], new_linear), in evaluation mode, so that accuracy() can score it."""
    Z = features(model, X)
    torch.manual_seed(seed)
    head = nn.Linear(Z.shape[1], n_classes)
    train(head, Z, y, epochs=epochs, lr=lr, batch=len(X), seed=seed)
    return nn.Sequential(*model[:-1], head).eval()


def fine_tune_setup(model: nn.Sequential, n_classes: int, lr: float, backbone_lr: float, seed: int = 0):
    """Prepare full fine-tuning: deep-copy model, replace its last module with a new nn.Linear for n_classes
    (torch.manual_seed(seed) before creating it), and build AdamW (weight decay 1e-4) with two parameter groups:
    the new head at lr and every other parameter at backbone_lr. Return (new_model, optimizer)."""
    new = copy.deepcopy(model)
    torch.manual_seed(seed)
    new[-1] = nn.Linear(new[-1].in_features, n_classes)
    head = list(new[-1].parameters())
    ids = {id(p) for p in head}
    body = [p for p in new.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": body, "lr": backbone_lr}, {"params": head, "lr": lr}], weight_decay=1e-4)
    return new, opt
