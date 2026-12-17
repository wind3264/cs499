"""Reference solution for lab 01.06."""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: entropy, cross-entropy, divergences
# ---------------------------------------------------------------------------


def entropy(p: np.ndarray, base: float = 2.0) -> float:
    p = np.asarray(p, dtype=float)
    nz = p > 0
    return float(-np.sum(p[nz] * np.log(p[nz])) / math.log(base))


def cross_entropy(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    nz = p > 0
    if np.any(q[nz] == 0):
        return math.inf
    return float(-np.sum(p[nz] * np.log(q[nz])) / math.log(base))


def kl(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    return cross_entropy(p, q, base) - entropy(p, base)


def js(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    m = 0.5 * (np.asarray(p, dtype=float) + np.asarray(q, dtype=float))
    return 0.5 * kl(p, m, base) + 0.5 * kl(q, m, base)


def mutual_information(joint: np.ndarray, base: float = 2.0) -> float:
    joint = np.asarray(joint, dtype=float)
    px, py = joint.sum(axis=1), joint.sum(axis=0)
    return entropy(px, base) + entropy(py, base) - entropy(joint.ravel(), base)


def kl_estimators(log_p: np.ndarray, log_q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Samples x ~ q; estimate KL(q || p). log_r = log p(x) - log q(x).
    log_r = log_p - log_q
    k1 = -log_r
    k2 = 0.5 * log_r**2
    k3 = np.expm1(log_r) - log_r
    return k1, k2, k3


def wasserstein_1d(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.abs(np.sort(x) - np.sort(y))))


# ---------------------------------------------------------------------------
# Part 2: language models as compressors
# ---------------------------------------------------------------------------


class BackoffModel:
    """Adaptive byte predictor that blends contexts of length 0..max_order, longest last."""

    def __init__(self, max_order: int, beta: float):
        self.max_order = max_order
        self.beta = beta
        self.counts: list[dict[bytes, np.ndarray]] = [{} for _ in range(max_order + 1)]

    def probs(self, history: bytes) -> np.ndarray:
        p = np.full(256, 1 / 256)
        for k in range(self.max_order + 1):
            if len(history) < k:
                break
            c = self.counts[k].get(history[len(history) - k :])
            if c is None:
                break
            p = (c + self.beta * p) / (c.sum() + self.beta)
        return p

    def update(self, history: bytes, symbol: int) -> None:
        for k in range(self.max_order + 1):
            if len(history) < k:
                break
            key = history[len(history) - k :]
            if key not in self.counts[k]:
                self.counts[k][key] = np.zeros(256)
            self.counts[k][key][symbol] += 1


def ideal_code_length(data: bytes, max_order: int, beta: float = 8.0) -> float:
    model = BackoffModel(max_order, beta)
    bits = 0.0
    for i, b in enumerate(data):
        hist = data[max(0, i - max_order) : i]
        bits -= math.log2(model.probs(hist)[b])
        model.update(hist, b)
    return bits


PRECISION = 32
FULL = (1 << PRECISION) - 1
HALF = 1 << (PRECISION - 1)
QUARTER = 1 << (PRECISION - 2)
TOTAL = 1 << 16  # frequencies are quantized to sum to TOTAL


def quantize(p: np.ndarray) -> np.ndarray:
    """Cumulative integer frequencies (length 257): byte b owns [cum[b], cum[b + 1]) out of TOTAL.

    Every byte gets frequency at least 1, so nothing is ever impossible to encode. (Given.)
    """
    f = np.maximum(1, np.floor(p * (TOTAL - 256)).astype(np.int64))
    f[int(np.argmax(f))] += TOTAL - int(f.sum())
    return np.concatenate([[0], np.cumsum(f)])


def arithmetic_encode(data: bytes, max_order: int, beta: float = 8.0) -> bytes:
    model = BackoffModel(max_order, beta)
    low, high, pending = 0, FULL, 0
    bits: list[int] = []

    def emit(bit):
        nonlocal pending
        bits.append(bit)
        bits.extend([1 - bit] * pending)
        pending = 0

    for i, b in enumerate(data):
        ctx = data[max(0, i - max_order) : i]
        cum = quantize(model.probs(ctx))
        span = high - low + 1
        high = low + span * int(cum[b + 1]) // TOTAL - 1
        low = low + span * int(cum[b]) // TOTAL
        while True:
            if high < HALF:
                emit(0)
            elif low >= HALF:
                emit(1)
                low -= HALF
                high -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                pending += 1
                low -= QUARTER
                high -= QUARTER
            else:
                break
            low, high = 2 * low, 2 * high + 1
        model.update(ctx, b)
    pending += 1
    emit(0 if low < QUARTER else 1)
    bits.extend([0] * ((-len(bits)) % 8))
    return bytes(int("".join(map(str, bits[i : i + 8])), 2) for i in range(0, len(bits), 8))


def arithmetic_decode(code: bytes, n: int, max_order: int, beta: float = 8.0) -> bytes:
    model = BackoffModel(max_order, beta)
    bitstream = "".join(f"{byte:08b}" for byte in code)
    pos = 0

    def next_bit():
        nonlocal pos
        bit = int(bitstream[pos]) if pos < len(bitstream) else 0
        pos += 1
        return bit

    low, high, value = 0, FULL, 0
    for _ in range(PRECISION):
        value = 2 * value + next_bit()
    out = bytearray()
    for i in range(n):
        ctx = bytes(out[max(0, i - max_order) : i])
        cum = quantize(model.probs(ctx))
        span = high - low + 1
        target = ((value - low + 1) * TOTAL - 1) // span
        b = int(np.searchsorted(cum, target, side="right")) - 1
        high = low + span * int(cum[b + 1]) // TOTAL - 1
        low = low + span * int(cum[b]) // TOTAL
        while True:
            if high < HALF:
                pass
            elif low >= HALF:
                low -= HALF
                high -= HALF
                value -= HALF
            elif low >= QUARTER and high < HALF + QUARTER:
                low -= QUARTER
                high -= QUARTER
                value -= QUARTER
            else:
                break
            low, high, value = 2 * low, 2 * high + 1, 2 * value + next_bit()
        out.append(b)
        model.update(ctx, b)
    return bytes(out)


def bits_per_byte(nats_per_token: float, tokens: int, n_bytes: int) -> float:
    return nats_per_token * tokens / (n_bytes * math.log(2))


def perplexity(nats_per_token: float) -> float:
    return math.exp(nats_per_token)
