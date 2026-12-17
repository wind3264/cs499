import math

import numpy as np
import pytest

import games as G

MINMAX = ["max", "min"] * 6

# --- Part 1 --------------------------------------------------------------------


def test_minimax_small():
    t = G.RandomTree(2, 2, MINMAX, seed=0)
    v = t.values
    assert G.minimax(t, (0, 0)) == pytest.approx(max(min(v[0], v[1]), min(v[2], v[3])))
    assert t.leaves_seen == 4


@pytest.mark.parametrize("b,d", [(6, 6), (8, 5), (4, 8), (3, 7)])
def test_alphabeta(b, d):
    t = G.RandomTree(b, d, MINMAX, seed=b + d)
    exact = G.minimax(t, (0, 0))
    assert t.leaves_seen == b**d
    t.leaves_seen = 0
    assert G.alphabeta(t, (0, 0)) == exact
    assert t.leaves_seen < b**d / 3
    t.leaves_seen = 0
    assert G.alphabeta(t, (0, 0), order=G.perfect_order(t)) == exact
    assert t.leaves_seen == G.minimal_tree_leaves(b, d)  # Knuth-Moore: exactly the minimal tree


def test_minimal_tree_formula():
    assert G.minimal_tree_leaves(6, 6) == 431
    assert G.minimal_tree_leaves(8, 5) == 575


# --- Part 2 --------------------------------------------------------------------


def all_positions():
    seen = set()

    def rec(b, p):
        if b in seen:
            return
        seen.add(b)
        if G.is_terminal(b):
            return
        for i in range(9):
            if b[i] == 0:
                rec(b[:i] + (p,) + b[i + 1 :], -p)

    rec((0,) * 9, 1)
    return seen


def to_move(b):
    return 1 if sum(1 for x in b if x) % 2 == 0 else -1


def test_tictactoe_rules():
    assert G.winner((1, 1, 1, -1, -1, 0, 0, 0, 0)) == 1
    assert G.winner((1, -1, 1, 1, -1, 0, 0, -1, 0)) == -1
    assert G.winner((1, -1, 1, 1, -1, -1, -1, 1, 1)) == 0
    assert G.is_terminal((1, -1, 1, 1, -1, -1, -1, 1, 1)) and not G.is_terminal((0,) * 9)


def test_game_tree_size_and_value():
    assert G.count_game_tree() == 549_946
    assert G.negamax((0,) * 9, 1) == 0  # perfect play draws
    assert G.negamax((1, 1, 0, -1, -1, 0, 0, 0, 0), 1) == 1  # X completes the top row
    assert G.negamax((1, 1, 0, -1, -1, 0, 0, 0, 0), -1) == 1  # O completes the middle row


def test_zobrist():
    z = G.zobrist_table(np.random.default_rng(0))
    assert z.shape == (9, 2) and z.dtype == np.int64
    positions = all_positions()
    assert len(positions) == 5478
    assert len({G.zobrist_hash(b, z) for b in positions}) == 5478
    b = (1, 0, -1, 0, 1, 0, 0, 0, 0)
    assert G.zobrist_hash(b, z) == int(z[0, 0]) ^ int(z[4, 0]) ^ int(z[2, 1])


def test_transposition_table():
    z = G.zobrist_table(np.random.default_rng(1))
    table, stats = {}, {"nodes": 0}
    assert G.negamax_tt((0,) * 9, 1, -math.inf, math.inf, table, z, 0, stats) == 0
    assert stats["nodes"] < 10_000  # versus 549,946 nodes in the full tree
    # Reusing one table across many searches with different windows must never give a wrong answer.
    rng = np.random.default_rng(2)
    positions = sorted(all_positions())
    for k in rng.choice(len(positions), 1500, replace=False):
        b = positions[k]
        p = to_move(b)
        stats = {"nodes": 0}
        assert G.negamax_tt(b, p, -math.inf, math.inf, table, z, G.zobrist_hash(b, z), stats) == G.negamax(b, p)


# --- Part 3 --------------------------------------------------------------------


def test_expectiminimax_small():
    t = G.RandomTree(2, 2, ["max", "chance"], seed=0)
    v = t.values
    assert G.expectiminimax(t, (0, 0)) == pytest.approx(max((v[0] + v[1]) / 2, (v[2] + v[3]) / 2))


@pytest.mark.parametrize("b,d,kinds", [(4, 6, ["max", "chance"] * 4), (5, 6, ["max", "chance", "min", "chance"] * 2), (3, 10, ["max", "chance"] * 6)])
def test_star1(b, d, kinds):
    t = G.RandomTree(b, d, kinds, seed=b * d)
    exact = G.expectiminimax(t, (0, 0))
    full = t.leaves_seen
    t.leaves_seen = 0
    assert G.star1(t, (0, 0), -1.0, 1.0) == pytest.approx(exact, abs=1e-12)
    assert t.leaves_seen < 0.9 * full


# --- Part 4 --------------------------------------------------------------------


@pytest.fixture(scope="module")
def pig40():
    return G.pig_value_iteration(40)


def test_pig_values(pig40):
    P, roll = pig40
    assert P.shape == (40, 40, 40)
    assert P[0, 0, 0] == pytest.approx(0.5446944, abs=1e-6)  # the first player's advantage in a race to 40
    i, j, k = np.meshgrid(np.arange(40), np.arange(40), np.arange(40), indexing="ij")
    valid = i + k < 40
    assert np.all((P[valid] >= 0) & (P[valid] <= 1))
    assert np.all(roll[:, :, 0][valid[:, :, 0]])  # with nothing to bank, you must roll
    assert roll[0, 0, 17] and not roll[0, 0, 18]  # at the start, bank a turn total of 18 or more
    assert P[39, 0, 0] > 0.8 and P[0, 39, 0] < P[39, 0, 0]


def test_short_pig_never_holds():
    P, roll = G.pig_value_iteration(20)
    assert P[0, 0, 0] == pytest.approx(0.6155585, abs=1e-6)
    i, j, k = np.meshgrid(np.arange(20), np.arange(20), np.arange(20), indexing="ij")
    assert np.all(roll[i + k < 20])  # in a race to 20, rolling is always optimal


def test_pig_policy_plays_as_predicted(pig40):
    P, roll = pig40
    opt = lambda i, j, k: bool(roll[i, j, k])
    rng = np.random.default_rng(4)
    wins = sum(G.play_pig(opt, opt, 40, rng) == 0 for _ in range(10_000))
    assert wins / 10_000 == pytest.approx(P[0, 0, 0], abs=0.025)  # about 4 standard errors
    timid = lambda i, j, k: k < 6
    wins = sum(G.play_pig(timid, opt, 40, rng) == 0 for _ in range(10_000))
    assert wins / 10_000 < P[0, 0, 0] - 0.05  # a worse policy wins less often, even moving first
