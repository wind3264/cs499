import math

import numpy as np
import pytest

import mcts as M

MEANS = [0.5, 0.45, 0.4, 0.3, 0.2]

# --- Part 1 --------------------------------------------------------------------


def test_pseudo_regret():
    np.testing.assert_allclose(M.pseudo_regret([0.5, 0.2], np.array([0, 1, 1, 0])), [0, 0.3, 0.6, 0.6])


def test_ucb1_regret_is_logarithmic():
    b = M.BernoulliBandit(MEANS, np.random.default_rng(0))
    arms = M.ucb1(b, 20_000)
    assert list(arms[:5]) == [0, 1, 2, 3, 4]
    counts = np.bincount(arms, minlength=5)
    for a in range(1, 5):  # Auer et al.: E[pulls of arm a] <= 8 ln n / gap^2 + 1 + pi^2 / 3
        assert counts[a] <= 8 * math.log(20_000) / (0.5 - MEANS[a]) ** 2 + 1 + math.pi**2 / 3
    r = M.pseudo_regret(MEANS, arms)
    assert r[-1] < 4.5 * r[1999]  # 10 times the pulls, far less than 10 times the regret


def test_epsilon_greedy_regret_is_linear():
    b = M.BernoulliBandit(MEANS, np.random.default_rng(1))
    r = M.pseudo_regret(MEANS, M.epsilon_greedy(b, 20_000, 0.1, np.random.default_rng(2)))
    assert r[-1] - r[9999] > 80  # constant exploration costs about 0.013 per pull forever


def test_thompson_beats_ucb1():
    tot_ts = tot_ucb = 0.0
    for seed in range(3):
        b = M.BernoulliBandit(MEANS, np.random.default_rng(10 + seed))
        tot_ts += M.pseudo_regret(MEANS, M.thompson(b, 10_000, np.random.default_rng(seed)))[-1]
        b = M.BernoulliBandit(MEANS, np.random.default_rng(20 + seed))
        tot_ucb += M.pseudo_regret(MEANS, M.ucb1(b, 10_000))[-1]
    assert tot_ts < 0.6 * tot_ucb


# --- Part 2 --------------------------------------------------------------------


def test_rollout_and_backpropagate():
    rng = np.random.default_rng(3)
    s = M.TicTacToe((1, 1, 1, -1, -1, 0, 0, 0, 0), -1)  # X has already won; O to move
    assert M.rollout(s, rng) == -1.0
    assert all(M.rollout(M.TicTacToe(), rng) in (-1.0, 0.0, 1.0) for _ in range(20))
    root = M.Node(M.TicTacToe())
    child = M.Node(root.state.play(4), root, 4)
    grandchild = M.Node(child.state.play(0), child, 0)
    M.backpropagate(grandchild, 1.0)  # X (to move at the grandchild) wins
    assert (root.N, child.N, grandchild.N) == (1, 1, 1)
    assert grandchild.W == -1.0 and child.W == 1.0 and root.W == -1.0


def test_uct_counts():
    root = M.uct_search(M.TicTacToe(), 300, np.random.default_rng(4))
    assert root.N == 300 and sum(ch.N for ch in root.children.values()) == 300
    assert len(root.children) == 9


def test_uct_tactics():
    rng = np.random.default_rng(5)
    win = M.TicTacToe((1, 1, 0, -1, -1, 0, 0, 0, 0), 1)
    assert M.best_move(M.uct_search(win, 500, rng)) == 2
    block = M.TicTacToe((1, 0, 0, -1, -1, 0, 1, 0, 0), 1)
    assert M.best_move(M.uct_search(block, 500, rng)) == 5


def test_uct_holds_a_perfect_player():
    rng = np.random.default_rng(6)
    uct = lambda s, r: M.best_move(M.uct_search(s, 4000, r))
    perfect = lambda s, r: (lambda ms: ms[r.integers(len(ms))])(M.perfect_moves(s))
    as_x = [M.play_game(uct, perfect, rng) for _ in range(6)]
    as_o = [M.play_game(perfect, uct, rng) for _ in range(6)]
    assert as_x.count(-1) + as_o.count(1) <= 1  # perfect play cannot be beaten; UCT almost never loses


# --- Part 3 --------------------------------------------------------------------


def all_positions_with_a_mistake():
    seen = {}

    def rec(s):
        if (s.board, s.to_move) in seen:
            return
        seen[(s.board, s.to_move)] = s
        for m in s.legal_moves():
            rec(s.play(m))

    rec(M.TicTacToe())
    return [s for _, s in sorted(seen.items()) if not s.is_terminal() and len(M.perfect_moves(s)) < len(s.legal_moves())]


def test_puct_structure():
    uniform = lambda s: {m: 1 / len(s.legal_moves()) for m in s.legal_moves()}
    root = M.puct_search(M.TicTacToe(), 50, uniform, lambda s: 0.0)
    assert root.N == 50 and len(root.children) == 9
    assert all(ch.prior == pytest.approx(1 / 9) for ch in root.children.values())
    assert sum(ch.N for ch in root.children.values()) == 49  # the first simulation only evaluates the root


def test_value_function_beats_rollouts():
    rng = np.random.default_rng(7)
    positions = all_positions_with_a_mistake()
    sample = [positions[i] for i in rng.choice(len(positions), 120, replace=False)]
    uniform = lambda s: {m: 1 / len(s.legal_moves()) for m in s.legal_moves()}
    exact = lambda s: float(M.exact_value(s))
    roll = lambda s: M.rollout(s, rng)
    acc = lambda vf: np.mean([M.best_move(M.puct_search(s, 16, uniform, vf)) in M.perfect_moves(s) for s in sample])
    a_exact, a_roll = acc(exact), acc(roll)
    assert a_exact >= 0.97
    assert a_exact > a_roll + 0.05


# --- Part 4 --------------------------------------------------------------------


def test_progressive_widening():
    f = lambda a: 0.6 * math.exp(-(((a - 0.73) / 0.05) ** 2)) + 0.15 * math.sin(6 * a) ** 2
    reward = lambda a, r: f(a) + r.normal(0, 0.3)
    hits = 0
    for seed in range(3):
        actions, counts, means = M.progressive_widening(reward, 4000, np.random.default_rng(seed))
        assert len(actions) == math.ceil(4000**0.5) and counts.sum() == 4000
        hits += abs(actions[np.argmax(counts)] - 0.73) < 0.05
    assert hits >= 2
