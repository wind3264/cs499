"""Reference solution for lab 02.02."""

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
    if tree.is_leaf(node):
        return tree.value(node)
    vals = [minimax(tree, c) for c in tree.children(node)]
    return max(vals) if tree.kind(node) == "max" else min(vals)


def alphabeta(tree, node, alpha: float = -math.inf, beta: float = math.inf, order=None) -> float:
    if tree.is_leaf(node):
        return tree.value(node)
    children = tree.children(node)
    if order is not None:
        children = order(node, children)
    if tree.kind(node) == "max":
        best = -math.inf
        for c in children:
            best = max(best, alphabeta(tree, c, alpha, beta, order))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best
    best = math.inf
    for c in children:
        best = min(best, alphabeta(tree, c, alpha, beta, order))
        beta = min(beta, best)
        if alpha >= beta:
            break
    return best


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
    return b ** math.ceil(d / 2) + b ** (d // 2) - 1


# ---------------------------------------------------------------------------
# Part 2: transposition tables and Zobrist hashing (tic-tac-toe)
# ---------------------------------------------------------------------------

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def winner(board) -> int:
    for a, b, c in LINES:
        if board[a] != 0 and board[a] == board[b] == board[c]:
            return board[a]
    return 0


def is_terminal(board) -> bool:
    return winner(board) != 0 or all(board)


def count_game_tree(board=(0,) * 9, player: int = 1) -> int:
    if is_terminal(board):
        return 1
    total = 1
    for i in range(9):
        if board[i] == 0:
            nb = board[:i] + (player,) + board[i + 1:]
            total += count_game_tree(nb, -player)
    return total


def negamax(board, player: int) -> int:
    w = winner(board)
    if w != 0:
        return w * player
    if all(board):
        return 0
    return max(-negamax(board[:i] + (player,) + board[i + 1:], -player) for i in range(9) if board[i] == 0)


def zobrist_table(rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2**63, size=(9, 2), dtype=np.int64)


def zobrist_hash(board, table: np.ndarray) -> int:
    h = 0
    for i, v in enumerate(board):
        if v != 0:
            h ^= int(table[i, 0 if v == 1 else 1])
    return h


EXACT, LOWER, UPPER = 0, 1, 2


def negamax_tt(board, player: int, alpha: float, beta: float, table: dict, z: np.ndarray, h: int, stats: dict) -> float:
    """Alpha-beta negamax with a transposition table keyed by the Zobrist hash h of the board
    (the side to move is determined by the board in tic-tac-toe)."""
    stats["nodes"] += 1
    alpha0 = alpha
    entry = table.get(h)
    if entry is not None:
        value, flag = entry
        if flag == EXACT:
            return value
        if flag == LOWER:
            alpha = max(alpha, value)
        else:
            beta = min(beta, value)
        if alpha >= beta:
            return value
    w = winner(board)
    if w != 0 or all(board):
        value = w * player
        table[h] = (value, EXACT)
        return value
    best = -math.inf
    for i in range(9):
        if board[i] == 0:
            nb = board[:i] + (player,) + board[i + 1:]
            nh = h ^ int(z[i, 0 if player == 1 else 1])
            best = max(best, -negamax_tt(nb, -player, -beta, -alpha, table, z, nh, stats))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
    if best <= alpha0:
        flag = UPPER
    elif best >= beta:
        flag = LOWER
    else:
        flag = EXACT
    table[h] = (best, flag)
    return best


# ---------------------------------------------------------------------------
# Part 3: expectimax and Star1 pruning
# ---------------------------------------------------------------------------


def expectiminimax(tree, node) -> float:
    if tree.is_leaf(node):
        return tree.value(node)
    vals = [expectiminimax(tree, c) for c in tree.children(node)]
    k = tree.kind(node)
    if k == "max":
        return max(vals)
    if k == "min":
        return min(vals)
    return sum(vals) / len(vals)


def star1(tree, node, alpha: float, beta: float, lo: float = -1.0, hi: float = 1.0) -> float:
    """Alpha-beta extended to chance nodes (Ballard's Star1), for leaf values in [lo, hi]."""
    if tree.is_leaf(node):
        return tree.value(node)
    children = tree.children(node)
    k = tree.kind(node)
    if k == "max":
        best = -math.inf
        for c in children:
            best = max(best, star1(tree, c, alpha, beta, lo, hi))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best
    if k == "min":
        best = math.inf
        for c in children:
            best = min(best, star1(tree, c, alpha, beta, lo, hi))
            beta = min(beta, best)
            if alpha >= beta:
                break
        return best
    n = len(children)
    total = 0.0
    for i, c in enumerate(children):
        rest = n - i - 1
        a = max(lo, n * alpha - total - rest * hi)
        bb = min(hi, n * beta - total - rest * lo)
        v = star1(tree, c, a, bb, lo, hi)
        total += v
        if v <= a and a > lo:  # even if all remaining children are hi, the average is at most alpha
            return (total + rest * hi) / n
        if v >= bb and bb < hi:  # even if all remaining children are lo, the average is at least beta
            return (total + rest * lo) / n
    return total / n


# ---------------------------------------------------------------------------
# Part 4: Pig, a dice game with cycles
# ---------------------------------------------------------------------------


def pig_value_iteration(goal: int, tol: float = 1e-10):
    """Optimal play in two-player Pig. Returns (P, roll) where P[i, j, k] is the probability that the
    player to move wins with banked score i, opponent score j, and turn total k (i + k < goal), and
    roll[i, j, k] is True where rolling is optimal."""
    P = np.zeros((goal, goal, goal))
    i, j, k = np.meshgrid(np.arange(goal), np.arange(goal), np.arange(goal), indexing="ij")
    valid = i + k < goal
    while True:
        # Holding banks k: the opponent then moves at (j, i + k, 0); if i + k >= goal it is not reachable here.
        hold = np.where(k > 0, 1.0 - P[j, np.minimum(i + k, goal - 1), 0], 0.0)
        roll = (1.0 - P[j, i, 0]) / 6.0
        for r in range(2, 7):
            kr = k + r
            win = i + kr >= goal
            roll = roll + np.where(win, 1.0, P[i, j, np.minimum(kr, goal - 1)]) / 6.0
        new = np.where(valid, np.maximum(hold, roll), 0.0)
        delta = float(np.max(np.abs(new - P)))
        P = new
        if delta < tol:
            return P, valid & (roll >= hold)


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
