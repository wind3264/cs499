"""Lab 02.03: Monte Carlo tree search.

Part 1: multi-armed bandits - epsilon-greedy, UCB1, and Thompson sampling, measured by regret.
Part 2: UCT (MCTS with UCB1 at every node and random rollouts) on tic-tac-toe, checked against a perfect player.
Part 3: PUCT, AlphaZero's variant, which replaces rollouts with a value function and guides search with priors.
Part 4: progressive widening, for actions drawn from a continuous range.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/02.03-mcts
"""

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
    """Run epsilon-greedy for n pulls and return the array of arms pulled. Pull each arm once first (arm t at
    step t); then with probability eps (rng.random() < eps) pull a uniformly random arm (rng.integers(k)),
    otherwise the arm with the highest empirical mean (ties to the lowest index).
    """
    raise NotImplementedError  # TODO


def ucb1(bandit, n: int, c: float = 2.0) -> np.ndarray:
    """Run UCB1 for n pulls and return the array of arms pulled. Pull each arm once first; at step t (0-based)
    after that, pull the arm maximizing  mean_a + sqrt(c * ln(t) / n_a).
    """
    raise NotImplementedError  # TODO


def thompson(bandit, n: int, rng: np.random.Generator) -> np.ndarray:
    """Thompson sampling with independent Beta(1, 1) priors: at each step draw one sample per arm from its
    Beta(1 + successes, 1 + failures) posterior (rng.beta with arrays) and pull the arm with the largest
    sample. Return the array of arms pulled.
    """
    raise NotImplementedError  # TODO


def pseudo_regret(means, arms: np.ndarray) -> np.ndarray:
    """Cumulative pseudo-regret: element t is the sum over the first t + 1 pulls of (best mean - mean of the
    arm pulled).
    """
    raise NotImplementedError  # TODO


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
    """The child maximizing  W / N + c * sqrt(ln(N_parent) / N)  (every child has N >= 1 when this is called)."""
    raise NotImplementedError  # TODO


def rollout(state, rng: np.random.Generator) -> float:
    """Play uniformly random legal moves (moves[rng.integers(len(moves))]) until the game ends, and return the
    final payoff for the player to move at the starting state.
    """
    raise NotImplementedError  # TODO


def backpropagate(node: Node, value: float) -> None:
    """Walk from `node` to the root, adding 1 to N at every node and adding the payoff to W from the point of
    view of the player who moved into that node. `value` is the payoff for the player to move at `node`, so
    the first node gets -value, its parent +value, and so on, alternating.
    """
    raise NotImplementedError  # TODO


def uct_search(root_state, iterations: int, rng: np.random.Generator, c: float = 1.4) -> Node:
    """Run `iterations` iterations of UCT from root_state and return the root Node. Each iteration:
      selection: from the root, while the node has no untried moves and has children, go to uct_select(node, c);
      expansion: if the node has untried moves, pop one at random (node.untried.pop(rng.integers(len(...)))),
                 create its child Node, and move to it;
      simulation: value = rollout(node.state, rng);
      backpropagation: backpropagate(node, value).
    """
    raise NotImplementedError  # TODO


def best_move(root: Node):
    """The move of the root's most visited child."""
    raise NotImplementedError  # TODO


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
    """The child maximizing  Q + c_puct * prior * sqrt(N_parent) / (1 + N_child), with Q = W / N (0 if unvisited)."""
    raise NotImplementedError  # TODO


def puct_search(root_state, simulations: int, prior_fn, value_fn, c_puct: float = 1.5) -> Node:
    """AlphaZero-style search for `simulations` simulations; returns the root Node. Each simulation: descend
    with puct_select while the node has children. At the leaf: if it is terminal, value = its result for the
    player to move; otherwise create a child for every (move, probability) in prior_fn(state) (with that
    prior), set node.untried = [], and let value = value_fn(state). Then backpropagate(node, value).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: progressive widening for a continuous action
# ---------------------------------------------------------------------------


def progressive_widening(reward, iterations: int, rng: np.random.Generator, k: float = 1.0, alpha: float = 0.5, c: float = 0.5):
    """One-step search over actions in [0, 1]; reward(a, rng) returns a noisy reward. At step t = 1..iterations,
    if fewer than ceil(k * t ** alpha) actions exist, add a new action rng.random() and try it; otherwise
    pick the existing action maximizing  mean + c * sqrt(ln(t) / count). Returns (actions, counts, means) as
    NumPy arrays.
    """
    raise NotImplementedError  # TODO

