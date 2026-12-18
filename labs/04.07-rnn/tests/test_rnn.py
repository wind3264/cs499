import pytest
import rnn as M
import torch
import torch.nn.functional as F
from torch import nn

torch.set_num_threads(1)  # these models are tiny; extra threads only add overhead


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def rand(*shape, seed=0, scale=1.0):
    return torch.randn(*shape, generator=gen(seed), dtype=torch.float64) * scale


# --- Part 1: a vanilla RNN and backpropagation through time ----------------------------------


def test_rnn_forward_matches_pytorch():
    ref = nn.RNN(4, 5, nonlinearity="tanh").double()
    x, h0 = rand(7, 3, 4), rand(3, 5, seed=1)
    out, _ = ref(x, h0[None])
    b = ref.bias_ih_l0 + ref.bias_hh_l0
    assert torch.allclose(M.rnn_forward(x, h0, ref.weight_ih_l0, ref.weight_hh_l0, b), out)


def test_rnn_backward_matches_autograd():
    x, h0 = rand(7, 3, 4), rand(3, 5, seed=1)
    params = [rand(5, 4, seed=2, scale=0.5), rand(5, 5, seed=3, scale=0.5), rand(5, seed=4, scale=0.1)]
    leaves = [t.clone().requires_grad_() for t in (x, h0, *params)]
    hs = M.rnn_forward(*leaves)
    g = rand(*hs.shape, seed=5)
    g[:-2] = 0  # also try a loss that reads only the last two states
    for grad_hs in (rand(*hs.shape, seed=5), g):
        for leaf in leaves:
            leaf.grad = None
        hs = M.rnn_forward(*leaves)
        hs.backward(grad_hs)
        mine = M.rnn_backward(x, h0, *params, hs.detach(), grad_hs)
        for name, leaf in zip(["x", "h0", "W_xh", "W_hh", "b"], leaves):
            assert torch.allclose(mine[name], leaf.grad), name


def _orthogonal(n, seed):
    q, _ = torch.linalg.qr(torch.randn(n, n, generator=gen(seed)))
    return q


def test_state_gradient_norms():
    H, T, N = 16, 40, 8
    x = torch.randn(T, N, 4, generator=gen(0)) * 0.5
    h0 = torch.zeros(N, H)
    W_xh = torch.randn(H, 4, generator=gen(1)) / 2
    v = torch.randn(H, generator=gen(2))
    v /= v.norm()
    small = M.state_gradient_norms(x, h0, W_xh, 0.5 * _orthogonal(H, 3), torch.zeros(H), v)
    big = M.state_gradient_norms(x, h0, W_xh, 3.0 * _orthogonal(H, 3), torch.zeros(H), v)
    assert len(small) == T + 1
    assert abs(small[-1] - N**0.5) < 1e-5  # d(v . h_T)/dh_T = v for every sequence
    assert small[0] < 1e-6 * small[-1]  # vanishing
    assert big[0] > 1e3 * big[-1]  # exploding
    # one step back: the gradient is v^T diag(1 - h_T^2) W_hh, for each sequence
    W_hh = 0.5 * _orthogonal(H, 3)
    hs = M.rnn_forward(x, h0, W_xh, W_hh, torch.zeros(H))
    expected = ((v * (1 - hs[-1] ** 2)) @ W_hh).norm().item()
    assert abs(small[-2] - expected) < 1e-5


# --- Part 2: gated cells --------------------------------------------------------------------


def test_lstm_cell_matches_pytorch():
    torch.manual_seed(0)
    mine, ref = M.LSTMCell(4, 6), nn.LSTMCell(4, 6)
    assert torch.all(mine.bias_ih[6:12] == 1.0)
    assert mine.weight_ih.abs().max() <= 6**-0.5 and mine.weight_hh.abs().max() <= 6**-0.5
    ref.load_state_dict(mine.state_dict())
    x, h, c = torch.randn(3, 4), torch.randn(3, 6), torch.randn(3, 6)
    for a, b in zip(mine(x, (h, c)), ref(x, (h, c))):
        assert torch.allclose(a, b, atol=1e-6)


def test_gru_cell_matches_pytorch():
    torch.manual_seed(0)
    mine, ref = M.GRUCell(4, 6), nn.GRUCell(4, 6)
    assert {k: v.shape for k, v in mine.state_dict().items()} == {k: v.shape for k, v in ref.state_dict().items()}
    ref.load_state_dict(mine.state_dict())
    x, h = torch.randn(3, 4), torch.randn(3, 6)
    assert torch.allclose(mine(x, h), ref(x, h), atol=1e-6)


def test_gru_solves_the_adding_problem_and_rnn_does_not():
    rnn = M.train_adder(M.Adder("rnn"), T=30, steps=300)
    gru = M.train_adder(M.Adder("gru"), T=30, steps=300)
    assert rnn > 0.1  # no better than always answering 1 (about 1/6)
    assert gru < 0.05


# --- Part 3: sequence to sequence with attention --------------------------------------------


def test_additive_scores():
    N, L, Hd, He, A = 2, 5, 3, 4, 6
    q, K = rand(N, Hd), rand(N, L, He, seed=1)
    W_q, W_k, v = rand(A, Hd, seed=2), rand(A, He, seed=3), rand(A, seed=4)
    s = M.additive_scores(q, K, W_q, W_k, v)
    assert s.shape == (N, L)
    for n in range(N):
        for j in range(L):
            assert torch.isclose(s[n, j], v @ torch.tanh(W_q @ q[n] + W_k @ K[n, j]))


def test_dot_scores_and_attend():
    q, K, V = rand(2, 4), rand(2, 5, 4, seed=1), rand(2, 5, 3, seed=2)
    s = M.dot_scores(q, K)
    assert torch.allclose(s, torch.einsum("nh,nlh->nl", q, K))
    ctx, w = M.attend(s, V)
    assert torch.allclose(w.sum(1), torch.ones(2, dtype=torch.float64)) and (w > 0).all()
    assert torch.allclose(ctx, torch.einsum("nl,nlh->nh", w, V))
    ctx2, w2 = M.attend(s + 100.0, V)  # softmax ignores a constant shift
    assert torch.allclose(w, w2) and torch.allclose(ctx, ctx2)
    _, sharp = M.attend(torch.tensor([[0.0, 50.0, 0.0]]), V[:1, :3])
    assert sharp[0, 1] > 0.999


def _manual_loss(model, src, tgt):
    enc, s = model.encode(src)
    y = torch.full((src.shape[0],), M.BOS)
    total = 0.0
    for t in range(tgt.shape[1]):
        logits, s, _ = model.step(y, s, enc)
        total = total + F.cross_entropy(logits, tgt[:, t])
        y = tgt[:, t]
    return total / tgt.shape[1]


def test_teacher_forcing_loss():
    src, tgt = M.reverse_task(16, 6, gen(0))
    for att in ("none", "additive", "dot"):
        model = M.Seq2Seq(att, hidden=16)
        loss = M.teacher_forcing_loss(model, src, tgt)
        assert torch.isclose(loss, _manual_loss(model, src, tgt))
        loss.backward()
        assert model.embed.weight.grad is not None


def test_greedy_decode():
    src, _ = M.reverse_task(4, 6, gen(1))
    model = M.Seq2Seq("dot", hidden=16)
    model.train()
    toks, w = M.greedy_decode(model, src, 7)
    assert toks.shape == (4, 7) and w.shape == (4, 7, 6) and not model.training
    enc, s = model.encode(src)
    y = torch.full((4,), M.BOS)
    for t in range(7):
        logits, s, wt = model.step(y, s, enc)
        y = logits.argmax(-1)
        assert torch.equal(toks[:, t], y) and torch.allclose(w[:, t], wt)
    assert M.greedy_decode(M.Seq2Seq("none", hidden=16), src, 3)[1] is None


@pytest.fixture(scope="module")
def trained():
    return M.train_seq2seq(M.Seq2Seq("additive"), L=8, steps=300)


def test_attention_learns_to_reverse(trained):
    _, seq_acc = M.sequence_accuracy(trained, 8)
    assert seq_acc > 0.9
    src, _ = M.reverse_task(100, 8, gen(2))
    _, w = M.greedy_decode(trained, src, 8)
    # output step t should look at input position L - 1 - t: the anti-diagonal
    assert (w.argmax(-1) == torch.arange(7, -1, -1)).float().mean() > 0.75
