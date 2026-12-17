"""Lab 02.01: heuristic and local search.

Part 1: A* (and weighted A*) as one generic best-first search.
Part 2: the 8- and 15-puzzles, and a ladder of admissible heuristics: misplaced tiles, Manhattan distance,
        linear conflicts, and additive pattern databases.
Part 3: IDA*, which needs memory only for the current path.
Part 4: local search - 2-opt hill climbing and simulated annealing for the traveling salesman problem,
        and min-conflicts for n-queens.

States of the sliding-tile puzzle are tuples of length n * n read row by row, with 0 for the blank;
the goal is (1, 2, ..., n * n - 1, 0).

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/02.01-search
"""

from __future__ import annotations

import heapq
import itertools
import math
from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: best-first search
# ---------------------------------------------------------------------------


def astar(start, is_goal, successors, h, w: float = 1.0):
    """A* search. successors(s) returns a list of (next_state, step_cost); h(s) is the heuristic; the
    priority of a node is g + w * h, so w = 1 is A*, w > 1 is weighted A*, and h = 0 is uniform-cost search.
    Break ties in f by preferring larger g, then by insertion order. If a cheaper path to an already-seen
    state is found, update it and push it again (this keeps A* optimal with admissible heuristics that are not
    consistent); skip stale heap entries when popped. Count an expansion each time a state is popped, is not
    stale, is not a goal, and has its successors generated.

    Returns (path from start to the goal as a list of states, its cost, number of expansions), or
    (None, inf, expansions) if no goal is reachable.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: sliding-tile puzzles and heuristics
# ---------------------------------------------------------------------------


def goal_state(n: int) -> tuple:
    """The goal (1, 2, ..., n * n - 1, 0)."""
    raise NotImplementedError  # TODO


def puzzle_successors(state: tuple, n: int):
    """All states reachable by sliding one tile into the blank, each with cost 1, as a list of (state, 1)."""
    raise NotImplementedError  # TODO


def is_solvable(state: tuple, n: int) -> bool:
    """Whether the state can reach the goal. Count inversions among the tiles (ignoring the blank). For odd n,
    solvable iff the count is even. For even n, solvable iff inversions + (row of the blank counted from the
    bottom, starting at 1) is odd.
    """
    raise NotImplementedError  # TODO


def scramble(n: int, moves: int, rng: np.random.Generator) -> tuple:
    """Random walk of `moves` blank moves from the goal, never undoing the previous move. (Given.)"""
    s, prev = goal_state(n), None
    for _ in range(moves):
        options = [t for t, _ in puzzle_successors(s, n) if t != prev]
        prev, s = s, options[rng.integers(len(options))]
    return s


def misplaced(state: tuple, n: int) -> int:
    """Number of tiles (not the blank) that are not in their goal cell."""
    raise NotImplementedError  # TODO


def manhattan(state: tuple, n: int) -> int:
    """Sum over tiles of the row distance plus column distance to the tile's goal cell."""
    raise NotImplementedError  # TODO


def _lis_length(seq) -> int:
    """Length of the longest strictly increasing subsequence of seq (patience sorting, O(m log m))."""
    raise NotImplementedError  # TODO


def linear_conflict(state: tuple, n: int) -> int:
    """Manhattan distance plus 2 for every tile that must leave its line. In each row, take the tiles whose goal
    is in that row, in their current left-to-right order; at least (their number - length of the longest
    increasing subsequence of their goal columns) of them must leave the row and come back, at 2 extra moves
    each. Do the same for each column with goal rows. (Counting every conflicting pair instead would
    overestimate.)
    """
    raise NotImplementedError  # TODO


def build_pdb(pattern: tuple, n: int) -> dict:
    """Additive pattern database for the tiles in `pattern`. Search backward from the goal in the abstract
    space whose states are (positions of the pattern tiles, position of the blank); the blank may swap with
    any neighbor; the move costs 1 if the neighbor is a pattern tile and 0 otherwise (use 0-1 BFS with a
    deque). Return a dict mapping each tuple of pattern-tile positions (in the order of `pattern`) to the
    minimum cost over blank positions.
    """
    raise NotImplementedError  # TODO


def pdb_heuristic(state: tuple, patterns, pdbs) -> int:
    """Sum over patterns of the database value for the current positions of that pattern's tiles."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: IDA* and weighted A*
# ---------------------------------------------------------------------------


def ida_star(start, is_goal, successors, h):
    """Iterative-deepening A*. Run depth-first searches that cut off any node with g + h > bound, starting
    with bound = h(start) and raising it each time to the smallest f that exceeded it. Do not revisit
    states on the current path. Count an expansion each time a node within the bound that is not a goal has
    its successors generated (across all iterations).

    Returns (cost of an optimal path, total expansions), or (inf, expansions) if there is none.
    """
    raise NotImplementedError  # TODO


def _path_cost(path, successors) -> float:
    """Total step cost along a path of states."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 4: local search
# ---------------------------------------------------------------------------


def tour_length(tour, pts: np.ndarray) -> float:
    """Length of the closed tour visiting pts[tour[0]], pts[tour[1]], ..., and back to the start."""
    raise NotImplementedError  # TODO


def nearest_neighbor_tour(pts: np.ndarray) -> list:
    """Greedy tour: start at city 0 and repeatedly go to the nearest unvisited city."""
    raise NotImplementedError  # TODO


def two_opt_delta(tour, pts: np.ndarray, i: int, j: int) -> float:
    """Change in tour length from reversing tour[i..j] inclusive (1 <= i < j < n): the edges (tour[i-1], tour[i])
    and (tour[j], tour[j+1 mod n]) are replaced by (tour[i-1], tour[j]) and (tour[i], tour[j+1 mod n]).
    Computed in O(1) from those four cities.
    """
    raise NotImplementedError  # TODO


def two_opt(tour, pts: np.ndarray) -> list:
    """Hill climbing with 2-opt moves: sweep over all 1 <= i < j < n, apply any reversal that shortens the tour
    (delta < -1e-12) immediately, and repeat sweeps until a full sweep finds no improvement. Returns a new list.
    """
    raise NotImplementedError  # TODO


def simulated_annealing(tour, pts: np.ndarray, steps: int, t_start: float, t_end: float, rng: np.random.Generator) -> list:
    """Simulated annealing with random 2-opt moves. At step k the temperature is
    T = t_start * (t_end / t_start) ** (k / steps). Pick i < j as two distinct values from 1..n-1
    (rng.choice(np.arange(1, n), size=2, replace=False), sorted); accept the reversal if delta < 0 or with
    probability exp(-delta / T). Return the best tour seen.
    """
    raise NotImplementedError  # TODO


def queen_conflicts(cols: np.ndarray) -> int:
    """Number of attacking pairs among queens at (r, cols[r]): same column or same diagonal."""
    raise NotImplementedError  # TODO


def min_conflicts(n: int, max_steps: int, rng: np.random.Generator):
    """Min-conflicts local search for n-queens, one queen per row. Start by placing rows in order, each in a
    column with the fewest conflicts with the queens already placed (ties broken at random). Then repeat:
    pick a random conflicted queen and move it to a column of its row with the fewest conflicts (ties at
    random). Keep counts per column and per diagonal so each step costs O(n).

    Returns (cols, steps) when no queen is attacked, or (None, max_steps).
    """
    raise NotImplementedError  # TODO

