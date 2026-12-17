"""Lab 02.02: game-tree search with chance.

Part 1: minimax and alpha-beta on random game trees, and the Knuth-Moore minimal tree.
Part 2: tic-tac-toe - the full game tree, negamax, Zobrist hashing, and a transposition table that stores
        alpha-beta bounds correctly.
Part 3: expectiminimax for trees with chance nodes, and Star1 pruning.
Part 4: Pig, a dice game whose positions can repeat, solved exactly by value iteration.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/02.02-games
"""

from __future__ import annotations

import math

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: minimax and alpha-beta on random game trees
# ---------------------------------------------------------------------------


class RandomTree:
    """A uniform game tree with branching factor b and depth d. Nodes are (depth, index); the children of
    (t, i) are (t + 1, i * b + c) for c = 0..b-1. `kinds[t]` is the type of the nodes at depth t: "max",
    "min", or "chance" (equiprobable children). Leaves (depth d) have independent values uniform in
    [-1, 1]. `leaves_seen` counts calls to value(). (Given.)"""

    def __init__(self, b: int, d: int, kinds, seed: int = 0):
        self.b, self.d, self.kinds = b, d, list(kinds)
        self.values = np.random.default_rng(seed).uniform(-1, 1, size=b**d)
        self.leaves_seen = 0

    def is_leaf(self, node) -> bool:
        return node[0] == self.d

    def children(self, node):
        t, i = node
        return [(t + 1, i * self.b + c) for c in range(self.b)]

    def kind(self, node) -> str:
        return self.kinds[node[0]]

    def value(self, node) -> float:
        self.leaves_seen += 1
        return float(self.values[node[1]])


def minimax(tree, node) -> float:
    """Minimax value of `node` in `tree` (a RandomTree or anything with the same methods): leaves return
    tree.value(node); max nodes take the maximum over children, min nodes the minimum.
    """
    raise NotImplementedError  # TODO


def alphabeta(tree, node, alpha: float = -math.inf, beta: float = math.inf, order=None) -> float:
    """Alpha-beta search, returning the minimax value when it lies in (alpha, beta) (and a bound otherwise).
    Visit children in the order given by order(node, children) if order is given. Cut off as soon as
    alpha >= beta.
    """
    raise NotImplementedError  # TODO


def perfect_order(tree):
    """An ordering oracle that puts the best child first for the player to move, using exact values
    computed on a copy of the tree (so it does not count leaf visits). (Given.)"""
    shadow = RandomTree.__new__(RandomTree)
    shadow.__dict__.update(tree.__dict__)
    cache = {}

    def exact(node):
        if node not in cache:
            cache[node] = minimax(shadow, node)
        return cache[node]

    def order(node, children):
        return sorted(children, key=exact, reverse=tree.kind(node) == "max")

    return order


def minimal_tree_leaves(b: int, d: int) -> int:
    """Number of leaves alpha-beta visits on a uniform tree with branching factor b and depth d when the best
    move is always searched first (Knuth and Moore): b^ceil(d/2) + b^floor(d/2) - 1.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: transposition tables and Zobrist hashing (tic-tac-toe)
# ---------------------------------------------------------------------------

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board) -> int:
    """1 if X (1) has three in a row on the board (a tuple of 9 values in {1, -1, 0}, row by row), -1 if O
    does, else 0.
    """
    raise NotImplementedError  # TODO


def is_terminal(board) -> bool:
    """Whether someone has won or the board is full."""
    raise NotImplementedError  # TODO


def count_game_tree(board=(0,) * 9, player: int = 1) -> int:
    """Number of nodes in the full game tree below `board` (including `board` itself), where `player` moves
    next and play stops at terminal positions.
    """
    raise NotImplementedError  # TODO


def negamax(board, player: int) -> int:
    """Value of the position for `player` (the side to move) under perfect play: 1 win, 0 draw, -1 loss.
    Use the negamax form: the value of a move is minus the value of the resulting position for the opponent.
    """
    raise NotImplementedError  # TODO


def zobrist_table(rng: np.random.Generator) -> np.ndarray:
    """Random 64-bit keys, one per (cell, piece): rng.integers(0, 2**63, size=(9, 2), dtype=np.int64), where
    column 0 is X and column 1 is O.
    """
    raise NotImplementedError  # TODO


def zobrist_hash(board, table: np.ndarray) -> int:
    """XOR of the keys of all occupied cells (as Python ints)."""
    raise NotImplementedError  # TODO


EXACT, LOWER, UPPER = 0, 1, 2


def negamax_tt(board, player: int, alpha: float, beta: float, table: dict, z: np.ndarray, h: int, stats: dict) -> float:
    """Alpha-beta negamax with a transposition table. `table` maps a Zobrist hash to (value, flag) with flag
    EXACT, LOWER (the true value is >= value), or UPPER (<= value). `h` is the hash of `board`; update it
    incrementally with XOR when making a move. Increment stats['nodes'] on every call.

    On entry, use a stored entry: return an EXACT value; tighten alpha with a LOWER bound or beta with an
    UPPER bound, and return the stored value if that makes alpha >= beta. At terminal positions store and
    return the exact value. Otherwise search the moves in cell order with the window (-beta, -alpha),
    cutting off when alpha >= beta, and store the result with flag UPPER if it is <= the original alpha,
    LOWER if it is >= beta, and EXACT otherwise.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: expectimax and Star1 pruning
# ---------------------------------------------------------------------------


def expectiminimax(tree, node) -> float:
    """Like minimax, with 'chance' nodes taking the average of their (equiprobable) children."""
    raise NotImplementedError  # TODO


def star1(tree, node, alpha: float, beta: float, lo: float = -1.0, hi: float = 1.0) -> float:
    """Star1: alpha-beta extended to chance nodes, for leaf values known to lie in [lo, hi]. Max and min
    nodes are as in alphabeta. At a chance node with n equiprobable children, before searching child i
    (0-based) with `total` the sum of the earlier children's values and rest = n - i - 1, search it with
    the window
        a = max(lo, n * alpha - total - rest * hi),  b = min(hi, n * beta - total - rest * lo).
    Add its value v to total. If v <= a and a > lo, the node's value is at most alpha: return
    (total + rest * hi) / n. If v >= b and b < hi, it is at least beta: return (total + rest * lo) / n.
    If no cutoff happens, return total / n.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: Pig, a dice game with cycles
# ---------------------------------------------------------------------------


def pig_value_iteration(goal: int, tol: float = 1e-10):
    """Optimal play in two-player Pig to `goal` points. On a turn the player repeatedly rolls a die: a 1 ends
    the turn and loses the turn total; 2-6 add to the turn total; the player may instead hold (if the turn
    total is positive), banking the turn total and passing the turn. The first to reach `goal` wins.

    Let P[i, j, k] be the probability that the player to move wins with banked score i, opponent score j,
    and turn total k (arrays of shape (goal, goal, goal); entries with i + k >= goal are unused and 0).
        hold = 1 - P[j, i + k, 0]   (only if k > 0; otherwise holding is not allowed)
        roll = (1 - P[j, i, 0]) / 6 + sum over r = 2..6 of (1 if i + k + r >= goal else P[i, j, k + r]) / 6
        P[i, j, k] = max(hold, roll)
    Start from P = 0 and apply this update to all entries at once (vectorized with NumPy) until the largest
    change is below tol. Return (P, roll_is_optimal) where roll_is_optimal is a boolean array that is True
    where i + k < goal and roll >= hold.
    """
    raise NotImplementedError  # TODO


def play_pig(policy_a, policy_b, goal: int, rng: np.random.Generator) -> int:
    """Play one game; policy(i, j, k) returns True to roll. Returns 0 if player A (who moves first) wins, else 1. (Given.)"""
    scores = [0, 0]
    policies = [policy_a, policy_b]
    p = 0
    while True:
        k = 0
        while True:
            if k > 0 and not policies[p](scores[p], scores[1 - p], k):
                scores[p] += k
                break
            r = int(rng.integers(1, 7))
            if r == 1:
                break
            k += r
            if scores[p] + k >= goal:
                return p
        p = 1 - p
