import math
from collections import deque

import numpy as np
import pytest

import search as S

# --- Part 1 --------------------------------------------------------------------

GRAPH = {
    "S": [("A", 1), ("B", 4)],
    "A": [("B", 2), ("C", 5)],
    "B": [("C", 1)],
    "C": [("G", 3)],
    "G": [],
    "X": [("G", 1)],
}


def succ_graph(s):
    return GRAPH[s]


def test_astar_uniform_cost():
    path, cost, _ = S.astar("S", lambda s: s == "G", succ_graph, lambda s: 0)
    assert path == ["S", "A", "B", "C", "G"] and cost == 7


def test_astar_unreachable():
    path, cost, _ = S.astar("G", lambda s: s == "S", succ_graph, lambda s: 0)
    assert path is None and cost == math.inf


def test_astar_reopens_with_inconsistent_heuristic():
    # Admissible but inconsistent: h(A) = 4 makes A look worse than it is, so C is first reached via B.
    graph = {"S": [("A", 1), ("B", 1)], "A": [("C", 1)], "B": [("C", 3)], "C": [("G", 3)], "G": []}
    h = {"S": 0, "A": 4, "B": 1, "C": 0, "G": 0}
    path, cost, _ = S.astar("S", lambda s: s == "G", lambda s: graph[s], h.get)
    assert cost == 5 and path == ["S", "A", "C", "G"]


# --- Part 2 --------------------------------------------------------------------


@pytest.fixture(scope="module")
def dist8():
    """Exact distance to the goal of every solvable 8-puzzle state, by breadth-first search."""
    g = S.goal_state(3)
    dist = {g: 0}
    dq = deque([g])
    while dq:
        s = dq.popleft()
        for t, _ in S.puzzle_successors(s, 3):
            if t not in dist:
                dist[t] = dist[s] + 1
                dq.append(t)
    return dist


@pytest.fixture(scope="module")
def pdbs():
    patterns = [(1, 2, 3, 4), (5, 6, 7, 8)]
    return patterns, [S.build_pdb(p, 3) for p in patterns]


def test_puzzle_basics(dist8):
    assert S.goal_state(3) == (1, 2, 3, 4, 5, 6, 7, 8, 0)
    assert len(S.puzzle_successors(S.goal_state(3), 3)) == 2
    assert sorted(S.puzzle_successors((1, 2, 3, 4, 0, 5, 6, 7, 8), 3)) == sorted(
        [((1, 0, 3, 4, 2, 5, 6, 7, 8), 1), ((1, 2, 3, 4, 7, 5, 6, 0, 8), 1), ((1, 2, 3, 0, 4, 5, 6, 7, 8), 1), ((1, 2, 3, 4, 5, 0, 6, 7, 8), 1)]
    )
    assert len(dist8) == 181_440 and max(dist8.values()) == 31  # half of the 9! arrangements; hardest needs 31 moves


def test_solvability():
    rng = np.random.default_rng(0)
    for n in (3, 4):
        s = S.scramble(n, 50, rng)
        assert S.is_solvable(s, n)
        t = list(s)
        i, j = [k for k, v in enumerate(t) if v][:2]
        t[i], t[j] = t[j], t[i]  # swapping two tiles flips solvability
        assert not S.is_solvable(tuple(t), n)


def test_heuristic_values():
    s = (2, 1, 3, 4, 5, 6, 7, 8, 0)
    assert S.misplaced(s, 3) == 2 and S.manhattan(s, 3) == 2 and S.linear_conflict(s, 3) == 4
    s = (3, 2, 1, 4, 5, 6, 7, 8, 0)
    assert S.manhattan(s, 3) == 4 and S.linear_conflict(s, 3) == 8  # two of the three tiles must leave the row
    assert S._lis_length([3, 1, 2, 5, 4, 6]) == 4


def test_pdb(pdbs):
    patterns, dbs = pdbs
    assert all(len(d) == 9 * 8 * 7 * 6 for d in dbs)
    assert S.pdb_heuristic(S.goal_state(3), patterns, dbs) == 0


def test_heuristics_admissible_and_ordered(dist8, pdbs):
    patterns, dbs = pdbs
    rng = np.random.default_rng(1)
    states = list(dist8)
    for k in rng.choice(len(states), 3000, replace=False):
        s = states[k]
        m, md, lc, p = S.misplaced(s, 3), S.manhattan(s, 3), S.linear_conflict(s, 3), S.pdb_heuristic(s, patterns, dbs)
        assert m <= md <= lc <= dist8[s]
        assert p <= dist8[s]
        for t, _ in S.puzzle_successors(s, 3):  # Manhattan distance is consistent: each move changes it by exactly 1
            assert abs(S.manhattan(t, 3) - md) == 1


def test_better_heuristics_expand_fewer_nodes(dist8, pdbs):
    patterns, dbs = pdbs
    rng = np.random.default_rng(2)
    goal = S.goal_state(3)
    hs = [lambda s: S.misplaced(s, 3), lambda s: S.manhattan(s, 3), lambda s: S.linear_conflict(s, 3), lambda s: S.pdb_heuristic(s, patterns, dbs)]
    states = [s for s in (tuple(rng.permutation(9)) for _ in range(40)) if S.is_solvable(s, 3)][:15]
    expansions = np.zeros(len(hs))
    for s in states:
        for k, h in enumerate(hs):
            path, cost, e = S.astar(s, lambda x: x == goal, lambda x: S.puzzle_successors(x, 3), h)
            assert cost == dist8[s] and len(path) == cost + 1 and path[-1] == goal
            expansions[k] += e
    assert expansions[0] > 5 * expansions[1] and expansions[1] > expansions[2] > 2 * expansions[3]


def test_weighted_astar_bound(dist8):
    rng = np.random.default_rng(3)
    goal = S.goal_state(4)
    s = S.scramble(4, 50, rng)
    _, opt, e1 = S.astar(s, lambda x: x == goal, lambda x: S.puzzle_successors(x, 4), lambda x: S.linear_conflict(x, 4))
    _, c2, e2 = S.astar(s, lambda x: x == goal, lambda x: S.puzzle_successors(x, 4), lambda x: S.linear_conflict(x, 4), w=2.0)
    assert opt <= c2 <= 2 * opt  # weighted A* is at most w times optimal
    assert e2 < e1


# --- Part 3 --------------------------------------------------------------------


def test_ida_star(dist8):
    rng = np.random.default_rng(4)
    goal3 = S.goal_state(3)
    for _ in range(5):
        s = S.scramble(3, 40, rng)
        cost, _ = S.ida_star(s, lambda x: x == goal3, lambda x: S.puzzle_successors(x, 3), lambda x: S.manhattan(x, 3))
        assert cost == dist8[s]
    goal4 = S.goal_state(4)
    s = S.scramble(4, 40, np.random.default_rng(0))
    cost, _ = S.ida_star(s, lambda x: x == goal4, lambda x: S.puzzle_successors(x, 4), lambda x: S.linear_conflict(x, 4))
    _, opt, _ = S.astar(s, lambda x: x == goal4, lambda x: S.puzzle_successors(x, 4), lambda x: S.linear_conflict(x, 4))
    assert cost == opt
    assert S.ida_star("S", lambda x: x == "G", succ_graph, lambda x: 0)[0] == 7


# --- Part 4 --------------------------------------------------------------------


def test_tour_length_and_delta():
    sq = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    assert S.tour_length([0, 1, 2, 3], sq) == pytest.approx(4.0)
    assert S.tour_length([0, 2, 1, 3], sq) == pytest.approx(2 + 2 * math.sqrt(2))
    rng = np.random.default_rng(5)
    pts = rng.random((30, 2))
    tour = list(rng.permutation(30))
    for _ in range(20):
        i, j = sorted(rng.choice(np.arange(1, 30), 2, replace=False))
        new = tour[:i] + tour[i : j + 1][::-1] + tour[j + 1 :]
        assert S.two_opt_delta(tour, pts, i, j) == pytest.approx(S.tour_length(new, pts) - S.tour_length(tour, pts))


def test_two_opt_and_annealing():
    rng = np.random.default_rng(6)
    pts = rng.random((60, 2))
    start = list(rng.permutation(60))
    nn = S.nearest_neighbor_tour(pts)
    assert sorted(nn) == list(range(60)) and nn[0] == 0
    local = S.two_opt(start, pts)
    assert sorted(local) == list(range(60))
    assert S.tour_length(local, pts) < S.tour_length(nn, pts) < S.tour_length(start, pts)
    for i in range(1, 59):  # a 2-opt local optimum has no improving move
        for j in range(i + 1, 60):
            assert S.two_opt_delta(local, pts, i, j) > -1e-9
    sa = S.simulated_annealing(start, pts, 60_000, 1.0, 1e-3, rng)
    assert sorted(sa) == list(range(60))
    assert S.tour_length(sa, pts) < 1.03 * S.tour_length(local, pts)


def test_min_conflicts():
    rng = np.random.default_rng(7)
    assert S.queen_conflicts(np.array([0, 1, 2, 3])) == 6
    assert S.queen_conflicts(np.array([1, 3, 0, 2])) == 0
    cols, steps = S.min_conflicts(1000, 2000, rng)
    assert cols is not None and S.queen_conflicts(cols) == 0 and steps < 2000
    cols, _ = S.min_conflicts(3, 200, rng)  # 3-queens has no solution
    assert cols is None
