"""Lab 01.06: information theory.

Part 1: entropy, cross-entropy, KL and Jensen-Shannon divergences, mutual information, the KL estimators
        used for RLHF penalties, and the 1-D Wasserstein distance.
Part 2: compression is prediction - an adaptive context model, its ideal code length, and a working
        arithmetic coder that turns its predictions into a compressed file.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/01.06-information
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: entropy, cross-entropy, divergences
# ---------------------------------------------------------------------------


def entropy(p: np.ndarray, base: float = 2.0) -> float:
    """Entropy of a probability vector in the given base (bits by default). Treat 0 log 0 as 0."""
    raise NotImplementedError  # TODO


def cross_entropy(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    """Cross-entropy H(p, q) = -sum p log q. Terms with p = 0 contribute 0; return math.inf if q = 0
    where p > 0.
    """
    raise NotImplementedError  # TODO


def kl(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    """KL(p || q) = H(p, q) - H(p)."""
    raise NotImplementedError  # TODO


def js(p: np.ndarray, q: np.ndarray, base: float = 2.0) -> float:
    """Jensen-Shannon divergence: the average KL from p and from q to their mixture m = (p + q) / 2."""
    raise NotImplementedError  # TODO


def mutual_information(joint: np.ndarray, base: float = 2.0) -> float:
    """I(X; Y) for a joint probability table joint[x, y], via H(X) + H(Y) - H(X, Y)."""
    raise NotImplementedError  # TODO


def kl_estimators(log_p: np.ndarray, log_q: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-sample estimators of KL(q || p) from samples x ~ q, given log p(x) and log q(x).

    With log_r = log p - log q, return (k1, k2, k3) = (-log_r, log_r^2 / 2, (r - 1) - log_r).
    Compute r - 1 with np.expm1 for accuracy.
    """
    raise NotImplementedError  # TODO


def wasserstein_1d(x: np.ndarray, y: np.ndarray) -> float:
    """W1 distance between two equal-size 1-D samples: match them in sorted order."""
    raise NotImplementedError  # TODO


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
        """Predicted distribution (length 256) of the next byte given the bytes seen so far.

        Start from the uniform distribution. Then for k = 0, 1, ..., max_order: if the last k bytes of history
        have been seen as a context before (counts[k] has that key), set p = (counts + beta * p) / (n + beta),
        where n is that context's total count; otherwise stop. Longer contexts are applied last.
        """
        raise NotImplementedError  # TODO

    def update(self, history: bytes, symbol: int) -> None:
        """After seeing `symbol`, add 1 to its count in every context of length 0..max_order that the
        history is long enough to have (create zero count arrays for new contexts).
        """
        raise NotImplementedError  # TODO

def ideal_code_length(data: bytes, max_order: int, beta: float = 8.0) -> float:
    """Total bits -sum log2 p(byte | previous bytes) when the model predicts each byte, then learns it."""
    raise NotImplementedError  # TODO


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
    """Compress data with a BackoffModel and arithmetic coding (lesson section 5). Return bytes.

    For each byte: get the model's probabilities, quantize them with quantize(), narrow [low, high]
    to the byte's sub-interval, then renormalize - emit a bit while the interval lies in one half
    (plus any pending opposite bits), or count a pending bit while it straddles the middle half.
    Then update the model. At the end, emit enough bits to identify the final interval and pad to
    whole bytes with zeros.
    """
    raise NotImplementedError  # TODO


def arithmetic_decode(code: bytes, n: int, max_order: int, beta: float = 8.0) -> bytes:
    """Invert arithmetic_encode, given the number of bytes n. The decoder runs the same model and the
    same interval arithmetic, reading bits (zeros past the end) into `value` to pick each byte.
    """
    raise NotImplementedError  # TODO


def bits_per_byte(nats_per_token: float, tokens: int, n_bytes: int) -> float:
    """Convert a language model's loss in nats per token into bits per byte of the original text."""
    raise NotImplementedError  # TODO


def perplexity(nats_per_token: float) -> float:
    """Perplexity from a loss in nats per token."""
    raise NotImplementedError  # TODO

