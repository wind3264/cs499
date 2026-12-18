"""Reference solution for lab 04.07."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

# ---------------------------------------------------------------------------
# Part 1: a vanilla RNN and backpropagation through time
# ---------------------------------------------------------------------------


def rnn_forward(x, h0, W_xh, W_hh, b):
    """Run a tanh RNN over a sequence. x: (T, N, D) inputs, h0: (N, H), W_xh: (H, D), W_hh: (H, H), b: (H,).
    h_t = tanh(x_t W_xh^T + h_{t-1} W_hh^T + b). Return the stacked hidden states h_1..h_T, shape (T, N, H)."""
    hs, h = [], h0
    for t in range(x.shape[0]):
        h = torch.tanh(x[t] @ W_xh.T + h @ W_hh.T + b)
        hs.append(h)
    return torch.stack(hs)


def rnn_backward(x, h0, W_xh, W_hh, b, hs, grad_hs):
    """Backpropagation through time by hand. hs is rnn_forward's output and grad_hs (T, N, H) is dL/dh_t for
    each t from the loss terms that read h_t directly. Walk backward from t = T, carrying the gradient that flows
    into h_t from h_{t+1}. Return a dict with the gradients 'x', 'h0', 'W_xh', 'W_hh', and 'b'."""
    T = x.shape[0]
    g = {"x": torch.zeros_like(x), "W_xh": torch.zeros_like(W_xh), "W_hh": torch.zeros_like(W_hh), "b": torch.zeros_like(b)}
    carry = torch.zeros_like(h0)
    for t in reversed(range(T)):
        dh = grad_hs[t] + carry
        da = dh * (1 - hs[t] ** 2)  # through tanh
        h_prev = hs[t - 1] if t > 0 else h0
        g["x"][t] = da @ W_xh
        g["W_xh"] += da.T @ x[t]
        g["W_hh"] += da.T @ h_prev
        g["b"] += da.sum(0)
        carry = da @ W_hh
    g["h0"] = carry
    return g


def state_gradient_norms(x, h0, W_xh, W_hh, b, v):
    """How much the last state depends on earlier states. Run the RNN with autograd, keeping every hidden state
    (including h0) in the graph with retain_grad(); backpropagate the scalar v . h_T summed over the batch, and
    return the list of gradient norms ||d(v . h_T) / dh_t|| (Frobenius norm over the batch) for t = 0..T."""
    h = h0.clone().requires_grad_()
    hs = [h]
    for t in range(x.shape[0]):
        h = torch.tanh(x[t] @ W_xh.T + h @ W_hh.T + b)
        h.retain_grad()
        hs.append(h)
    (h @ v).sum().backward()
    return [s.grad.norm().item() for s in hs]


# ---------------------------------------------------------------------------
# Part 2: gated cells
# ---------------------------------------------------------------------------


class LSTMCell(nn.Module):
    """An LSTM cell with PyTorch's parameter layout, so that it can load nn.LSTMCell's state_dict:
    weight_ih (4H, D), weight_hh (4H, H), bias_ih (4H,), bias_hh (4H,), with the four gate blocks in the order
    input i, forget f, cell candidate g, output o. Initialize every parameter uniformly in [-1/sqrt(H), 1/sqrt(H)]
    (as PyTorch does), then set the forget-gate block of bias_ih to 1.0."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        H = hidden_size
        k = H**-0.5
        self.hidden_size = H
        self.weight_ih = nn.Parameter(torch.empty(4 * H, input_size).uniform_(-k, k))
        self.weight_hh = nn.Parameter(torch.empty(4 * H, H).uniform_(-k, k))
        self.bias_ih = nn.Parameter(torch.empty(4 * H).uniform_(-k, k))
        self.bias_hh = nn.Parameter(torch.empty(4 * H).uniform_(-k, k))
        with torch.no_grad():
            self.bias_ih[H : 2 * H] = 1.0

    def forward(self, x, state):
        """One step. state = (h, c). i, f, o = sigmoid(...), g = tanh(...); c' = f * c + i * g;
        h' = o * tanh(c'). Return (h', c')."""
        h, c = state
        z = x @ self.weight_ih.T + self.bias_ih + h @ self.weight_hh.T + self.bias_hh
        i, f, g, o = z.chunk(4, dim=-1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        return torch.sigmoid(o) * torch.tanh(c), c


class GRUCell(nn.Module):
    """A GRU cell with PyTorch's parameter layout: weight_ih (3H, D), weight_hh (3H, H), bias_ih, bias_hh (3H,),
    gate blocks in the order reset r, update z, new n. Initialize uniformly in [-1/sqrt(H), 1/sqrt(H)]."""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        H = hidden_size
        k = H**-0.5
        self.hidden_size = H
        self.weight_ih = nn.Parameter(torch.empty(3 * H, input_size).uniform_(-k, k))
        self.weight_hh = nn.Parameter(torch.empty(3 * H, H).uniform_(-k, k))
        self.bias_ih = nn.Parameter(torch.empty(3 * H).uniform_(-k, k))
        self.bias_hh = nn.Parameter(torch.empty(3 * H).uniform_(-k, k))

    def forward(self, x, h):
        """One step, as PyTorch defines it: r = sigmoid(x_r + h_r), z = sigmoid(x_z + h_z),
        n = tanh(x_n + r * h_n), h' = (1 - z) * n + z * h, where x_* and h_* are the blocks of
        x W_ih^T + b_ih and h W_hh^T + b_hh. Return h'."""
        xr, xz, xn = (x @ self.weight_ih.T + self.bias_ih).chunk(3, dim=-1)
        hr, hz, hn = (h @ self.weight_hh.T + self.bias_hh).chunk(3, dim=-1)
        r, z = torch.sigmoid(xr + hr), torch.sigmoid(xz + hz)
        n = torch.tanh(xn + r * hn)
        return (1 - z) * n + z * h


class RNNCell(nn.Module):
    """A tanh RNN cell with the same interface as GRUCell. (Given.)"""

    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.lin = nn.Linear(input_size + hidden_size, hidden_size)

    def forward(self, x, h):
        return torch.tanh(self.lin(torch.cat([x, h], -1)))


def adding_task(n: int, T: int, gen: torch.Generator):
    """The adding problem (Hochreiter and Schmidhuber, 1997). Each of the T steps has two inputs: a random value in
    [0, 1) and a marker that is 1 at exactly two steps, one in each half of the sequence, and 0 elsewhere. The
    target is the sum of the two marked values. Returns (x of shape (T, n, 2), targets of shape (n,)). (Given.)"""
    v = torch.rand(T, n, generator=gen)
    m = torch.zeros(T, n)
    rows = torch.arange(n)
    m[torch.randint(0, T // 2, (n,), generator=gen), rows] = 1
    m[torch.randint(T // 2, T, (n,), generator=gen), rows] = 1
    return torch.stack([v, m], -1), (v * m).sum(0)


class Adder(nn.Module):
    """Runs a cell ("rnn", "gru", or "lstm") with 32 hidden units over the sequence and reads the answer off its
    last hidden state with a linear layer. (Given.)"""

    def __init__(self, kind: str, hidden: int = 32, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.kind = kind
        self.cell = {"rnn": RNNCell, "gru": GRUCell, "lstm": LSTMCell}[kind](2, hidden)
        self.out = nn.Linear(hidden, 1)

    def forward(self, x):
        N, H = x.shape[1], self.cell.hidden_size
        h = torch.zeros(N, H)
        state = (h, torch.zeros(N, H)) if self.kind == "lstm" else h
        for t in range(x.shape[0]):
            state = self.cell(x[t], state)
        return self.out(state[0] if self.kind == "lstm" else state).squeeze(-1)


def train_adder(model: Adder, T: int, steps: int = 400, lr: float = 1e-2, batch: int = 64, seed: int = 0):
    """Train on fresh batches of the adding problem with Adam and gradient clipping at 1.0. Returns the mean
    squared error on 1,000 new sequences; always answering 1 scores about 1/6. (Given.)"""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        x, y = adding_task(batch, T, gen)
        loss = F.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    x, y = adding_task(1000, T, gen)
    with torch.no_grad():
        return F.mse_loss(model(x), y).item()


# ---------------------------------------------------------------------------
# Part 3: sequence to sequence with attention
# ---------------------------------------------------------------------------

BOS, VOCAB = 10, 11  # digits 0-9 and a beginning-of-sequence token


def reverse_task(n: int, L: int, gen: torch.Generator):
    """Source: n random digit sequences of length L, shape (n, L). Target: the same sequences reversed. (Given.)"""
    src = torch.randint(0, 10, (n, L), generator=gen)
    return src, src.flip(1)


def additive_scores(query, keys, W_q, W_k, v):
    """Bahdanau (additive) attention scores. query: (N, Hd), keys: (N, L, He), W_q: (A, Hd), W_k: (A, He),
    v: (A,). score_j = v . tanh(W_q q + W_k k_j). Return (N, L)."""
    return torch.tanh((query @ W_q.T)[:, None, :] + keys @ W_k.T) @ v


def dot_scores(query, keys):
    """Luong (dot-product) attention scores: score_j = q . k_j. query: (N, H), keys: (N, L, H). Return (N, L)."""
    return (keys @ query[:, :, None]).squeeze(-1)


def attend(scores, values):
    """Softmax the scores over the L positions and return (context, weights), where context = sum_j weights_j
    values_j has shape (N, H) and weights has shape (N, L)."""
    w = scores.softmax(-1)
    return (w[:, :, None] * values).sum(1), w


class Seq2Seq(nn.Module):
    """A bidirectional GRU encoder and a GRU decoder. Each encoder output is the concatenation of a forward and a
    backward state (hidden // 2 each), so it describes its position in the context of the whole input. attention
    is "none" (the context is the encoder's final summary at every step, as in Cho et al. 2014), "additive"
    (Bahdanau), or "dot" (Luong). (Given.)"""

    def __init__(self, attention: str = "additive", hidden: int = 64, emb: int = 16, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.attention = attention
        self.embed = nn.Embedding(VOCAB, emb)
        self.encoder = nn.GRU(emb, hidden // 2, batch_first=True, bidirectional=True)
        self.decoder = nn.GRUCell(emb + hidden, hidden)
        self.out = nn.Linear(2 * hidden, VOCAB)
        self.W_q = nn.Parameter(torch.randn(hidden, hidden) / hidden**0.5)
        self.W_k = nn.Parameter(torch.randn(hidden, hidden) / hidden**0.5)
        self.v = nn.Parameter(torch.randn(hidden) / hidden**0.5)

    def encode(self, src):
        """Returns (encoder outputs (N, L, H), initial decoder state (N, H)): the decoder starts from the final
        forward and backward states, concatenated."""
        outs, h = self.encoder(self.embed(src))
        return outs, torch.cat([h[0], h[1]], -1)

    def step(self, y_prev, s, enc):
        """One decoder step from the previous output token y_prev (N,) and state s (N, H). The previous state
        attends over the encoder outputs. Returns (logits (N, VOCAB), new state, attention weights (N, L) or
        None)."""
        if self.attention == "none":
            half = enc.shape[-1] // 2  # the final forward state and the final backward state
            context, w = torch.cat([enc[:, -1, :half], enc[:, 0, half:]], -1), None
        elif self.attention == "additive":
            context, w = attend(additive_scores(s, enc, self.W_q, self.W_k, self.v), enc)
        else:
            context, w = attend(dot_scores(s, enc), enc)
        s = self.decoder(torch.cat([self.embed(y_prev), context], -1), s)
        return self.out(torch.cat([s, context], -1)), s, w


def teacher_forcing_loss(model: Seq2Seq, src, tgt):
    """Mean cross-entropy over all target positions with teacher forcing: encode src, start the decoder from the
    encoder's state with y_prev = BOS, and at every step feed the *true* previous target token (not the model's
    prediction)."""
    enc, s = model.encode(src)
    y_prev = torch.full((src.shape[0],), BOS)
    losses = []
    for t in range(tgt.shape[1]):
        logits, s, _ = model.step(y_prev, s, enc)
        losses.append(F.cross_entropy(logits, tgt[:, t]))
        y_prev = tgt[:, t]
    return torch.stack(losses).mean()


def greedy_decode(model: Seq2Seq, src, length: int):
    """Decode without targets, in evaluation mode and without gradients: at every step feed back the model's own
    most likely token. Return (tokens (N, length), attention weights (N, length, L), or None when the model has
    no attention)."""
    model.eval()
    with torch.no_grad():
        enc, s = model.encode(src)
        y = torch.full((src.shape[0],), BOS)
        toks, ws = [], []
        for _ in range(length):
            logits, s, w = model.step(y, s, enc)
            y = logits.argmax(-1)
            toks.append(y)
            ws.append(w)
    return torch.stack(toks, 1), (torch.stack(ws, 1) if ws[0] is not None else None)


def train_seq2seq(model: Seq2Seq, L: int, steps: int = 600, lr: float = 3e-3, batch: int = 64, seed: int = 0):
    """Train on fresh batches of the reversal task with Adam and clipping at 1.0. (Given.)"""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        src, tgt = reverse_task(batch, L, gen)
        loss = teacher_forcing_loss(model, src, tgt)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


def sequence_accuracy(model: Seq2Seq, L: int, n: int = 500, seed: int = 123):
    """(Token accuracy, fraction of sequences entirely correct) of greedy decoding on new data. (Given.)"""
    src, tgt = reverse_task(n, L, torch.Generator().manual_seed(seed))
    pred, _ = greedy_decode(model, src, L)
    ok = pred == tgt
    return ok.float().mean().item(), ok.all(1).float().mean().item()
