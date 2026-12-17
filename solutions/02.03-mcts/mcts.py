"""Reference solution for lab 02.03."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: multi-armed bandits
# ---------------------------------------------------------------------------


class BernoulliBandit:
    """Arm a pays 1 with probability means[a], else 0. (Given.)"""

    def __init__(self, means, rng: np.random.Generator):
        self.means = np.asarray(means, dtype=float)
        self.rng = rng

    def pull(self, a: int) -> float:
        return float(self.rng.random() < self.means[a])


def epsilon_greedy(bandit, n: int, eps: float, rng: np.random.Generator) -> np.ndarray:
    k = len(bandit.means)
    counts, sums = np.zeros(k), np.zeros(k)
    arms = np.empty(n, dtype=np.int64)
    for t in range(n):
        if t < k:
            a = t
        elif rng.random() < eps:
            a = int(rng.integers(k))
        else:
            a = int(np.argmax(sums / counts))
        r = bandit.pull(a)
        counts[a] += 1
        sums[a] += r
        arms[t] = a
    return arms


def ucb1(bandit, n: int, c: float = 2.0) -> np.ndarray:
    k = len(bandit.means)
    counts, sums = np.zeros(k), np.zeros(k)
    arms = np.empty(n, dtype=np.int64)
    for t in range(n):
        if t < k:
            a = t
        else:
            a = int(np.argmax(sums / counts + np.sqrt(c * math.log(t) / counts)))
        r = bandit.pull(a)
        counts[a] += 1
        sums[a] += r
        arms[t] = a
    return arms


def thompson(bandit, n: int, rng: np.random.Generator) -> np.ndarray:
    k = len(bandit.means)
    wins, losses = np.ones(k), np.ones(k)
    arms = np.empty(n, dtype=np.int64)
    for t in range(n):
        a = int(np.argmax(rng.beta(wins, losses)))
        r = bandit.pull(a)
        wins[a] += r
        losses[a] += 1 - r
        arms[t] = a
    return arms


def pseudo_regret(means, arms: np.ndarray) -> np.ndarray:
    means = np.asarray(means, dtype=float)
    return np.cumsum(means.max() - means[arms])


# ---------------------------------------------------------------------------
# Part 2: UCT on tic-tac-toe
# ---------------------------------------------------------------------------

LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


class TicTacToe:
    """Immutable tic-tac-toe state. Players are 1 (X, moves first) and -1 (O). (Given.)"""

    __slots__ = ("board", "to_move")

    def __init__(self, board=(0,) * 9, to_move: int = 1):
        self.board, self.to_move = tuple(board), to_move

    def legal_moves(self):
        return [] if self.is_terminal() else [i for i in range(9) if self.board[i] == 0]

    def play(self, m: int) -> "TicTacToe":
        b = list(self.board)
        b[m] = self.to_move
        return TicTacToe(b, -self.to_move)

    def winner(self) -> int:
        for a, b, c in LINES:
            if self.board[a] != 0 and self.board[a] == self.board[b] == self.board[c]:
                return self.board[a]
        return 0

    def is_terminal(self) -> bool:
        return self.winner() != 0 or all(self.board)

    def result(self, player: int) -> float:
        """Final payoff for `player`: 1 win, 0 draw, -1 loss."""
        return float(self.winner() * player)


@lru_cache(maxsize=None)
def _negamax(board, to_move) -> int:
    s = TicTacToe(board, to_move)
    if s.is_terminal():
        return int(s.result(to_move))
    return max(-_negamax(s.play(m).board, -to_move) for m in s.legal_moves())


def exact_value(state: TicTacToe) -> int:
    """Value for the player to move under perfect play. (Given.)"""
    return _negamax(state.board, state.to_move)


def perfect_moves(state: TicTacToe):
    """All moves that achieve the exact value. (Given.)"""
    v = exact_value(state)
    return [m for m in state.legal_moves() if -exact_value(state.play(m)) == v]


class Node:
    """A search-tree node. W is the total payoff from the point of view of the player who made the move
    leading here (the player to move at the parent), so a parent maximizes W / N over its children. (Given.)"""

    def __init__(self, state, parent=None, move=None, prior: float = 1.0):
        self.state, self.parent, self.move, self.prior = state, parent, move, prior
        self.children: dict = {}
        self.untried = list(state.legal_moves())
        self.N = 0
        self.W = 0.0

    def q(self) -> float:
        return self.W / self.N if self.N else 0.0


def uct_select(node: Node, c: float) -> Node:
    log_n = math.log(node.N)
    return max(node.children.values(), key=lambda ch: ch.W / ch.N + c * math.sqrt(log_n / ch.N))


def rollout(state, rng: np.random.Generator) -> float:
    """Play uniformly random moves to the end; return the payoff for the player to move at `state`."""
    player = state.to_move
    while not state.is_terminal():
        moves = state.legal_moves()
        state = state.play(moves[rng.integers(len(moves))])
    return state.result(player)


def backpropagate(node: Node, value: float) -> None:
    """`value` is the payoff for the player to move at `node`."""
    while node is not None:
        node.N += 1
        node.W += -value  # credited to the player who moved into this node
        value = -value
        node = node.parent


def uct_search(root_state, iterations: int, rng: np.random.Generator, c: float = 1.4) -> Node:
    root = Node(root_state)
    for _ in range(iterations):
        node = root
        while not node.untried and node.children:  # selection
            node = uct_select(node, c)
        if node.untried:  # expansion
            m = node.untried.pop(rng.integers(len(node.untried)))
            child = Node(node.state.play(m), node, m)
            node.children[m] = child
            node = child
        value = rollout(node.state, rng)  # simulation
        backpropagate(node, value)
    return root


def best_move(root: Node):
    return max(root.children.values(), key=lambda ch: ch.N).move


def play_game(policy_x, policy_o, rng: np.random.Generator) -> int:
    """Play one game; a policy maps (state, rng) to a move. Returns the winner (1, -1) or 0. (Given.)"""
    s = TicTacToe()
    while not s.is_terminal():
        s = s.play((policy_x if s.to_move == 1 else policy_o)(s, rng))
    return s.winner()


# ---------------------------------------------------------------------------
# Part 3: PUCT with priors and a value function
# ---------------------------------------------------------------------------


def puct_select(node: Node, c_puct: float) -> Node:
    sqrt_n = math.sqrt(node.N)
    return max(node.children.values(), key=lambda ch: ch.q() + c_puct * ch.prior * sqrt_n / (1 + ch.N))


def puct_search(root_state, simulations: int, prior_fn, value_fn, c_puct: float = 1.5) -> Node:
    """AlphaZero-style search: prior_fn(state) returns {move: probability}; value_fn(state) returns the value
    for the player to move. Leaves are evaluated with value_fn instead of rollouts."""
    root = Node(root_state)
    for _ in range(simulations):
        node = root
        while node.children:
            node = puct_select(node, c_puct)
        if node.state.is_terminal():
            value = node.state.result(node.state.to_move)
        else:
            for m, p in prior_fn(node.state).items():
                node.children[m] = Node(node.state.play(m), node, m, prior=p)
            node.untried = []
            value = value_fn(node.state)
        backpropagate(node, value)
    return root


# ---------------------------------------------------------------------------
# Part 4: progressive widening for a continuous action
# ---------------------------------------------------------------------------


def progressive_widening(reward, iterations: int, rng: np.random.Generator, k: float = 1.0, alpha: float = 0.5, c: float = 0.5):
    """One-step search over actions in [0, 1] with noisy rewards. Keep at most ceil(k * N^alpha) actions,
    adding a uniformly random new one whenever that limit grows; otherwise pick by UCB1. Returns
    (actions, counts, means) as arrays."""
    actions, counts, sums = [], [], []
    for t in range(1, iterations + 1):
        if len(actions) < math.ceil(k * t**alpha):
            actions.append(float(rng.random()))
            counts.append(0)
            sums.append(0.0)
            i = len(actions) - 1
        else:
            cnt, sm = np.array(counts), np.array(sums)
            i = int(np.argmax(sm / cnt + c * np.sqrt(math.log(t) / cnt)))
        r = reward(actions[i], rng)
        counts[i] += 1
        sums[i] += r
    counts = np.array(counts)
    return np.array(actions), counts, np.array(sums) / counts
