"""Reference solution for lab 02.01."""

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
    """Returns (path from start to a goal as a list of states, its cost, number of expansions), or
    (None, inf, expansions) if no goal is reachable."""
    counter = itertools.count()
    g = {start: 0.0}
    parent = {start: None}
    frontier = [(w * h(start), 0.0, next(counter), start)]
    expansions = 0
    while frontier:
        _, neg_g, _, s = heapq.heappop(frontier)
        if -neg_g > g[s]:
            continue  # stale entry: s was reached more cheaply after this was pushed
        if is_goal(s):
            path = []
            while s is not None:
                path.append(s)
                s = parent[s]
            return path[::-1], g[path[0]], expansions
        expansions += 1
        for t, c in successors(s):
            gt = g[s] + c
            if gt < g.get(t, math.inf):
                g[t] = gt
                parent[t] = s
                heapq.heappush(frontier, (gt + w * h(t), -gt, next(counter), t))
    return None, math.inf, expansions


# ---------------------------------------------------------------------------
# Part 2: sliding-tile puzzles and heuristics
# ---------------------------------------------------------------------------


def goal_state(n: int) -> tuple:
    return tuple(range(1, n * n)) + (0,)


def puzzle_successors(state: tuple, n: int):
    b = state.index(0)
    r, c = divmod(b, n)
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        rr, cc = r + dr, c + dc
        if 0 <= rr < n and 0 <= cc < n:
            j = rr * n + cc
            s = list(state)
            s[b], s[j] = s[j], 0
            out.append((tuple(s), 1))
    return out


def is_solvable(state: tuple, n: int) -> bool:
    tiles = [t for t in state if t]
    inversions = sum(1 for i in range(len(tiles)) for j in range(i + 1, len(tiles)) if tiles[i] > tiles[j])
    if n % 2 == 1:
        return inversions % 2 == 0
    blank_row_from_bottom = n - state.index(0) // n
    return (inversions + blank_row_from_bottom) % 2 == 1


def scramble(n: int, moves: int, rng: np.random.Generator) -> tuple:
    """Random walk of `moves` blank moves from the goal, never undoing the previous move. (Given.)"""
    s, prev = goal_state(n), None
    for _ in range(moves):
        options = [t for t, _ in puzzle_successors(s, n) if t != prev]
        prev, s = s, options[rng.integers(len(options))]
    return s


def misplaced(state: tuple, n: int) -> int:
    return sum(1 for i, t in enumerate(state) if t and t != i + 1)


def manhattan(state: tuple, n: int) -> int:
    total = 0
    for i, t in enumerate(state):
        if t:
            r, c = divmod(i, n)
            gr, gc = divmod(t - 1, n)
            total += abs(r - gr) + abs(c - gc)
    return total


def _lis_length(seq) -> int:
    tails = []
    for x in seq:
        lo, hi = 0, len(tails)
        while lo < hi:
            mid = (lo + hi) // 2
            if tails[mid] < x:
                lo = mid + 1
            else:
                hi = mid
        tails[lo:lo + 1] = [x]
    return len(tails)


def linear_conflict(state: tuple, n: int) -> int:
    extra = 0
    for k in range(n):
        row = [state[k * n + c] for c in range(n)]
        in_row = [(t - 1) % n for t in row if t and (t - 1) // n == k]  # goal columns, in current order
        extra += len(in_row) - _lis_length(in_row)
        col = [state[r * n + k] for r in range(n)]
        in_col = [(t - 1) // n for t in col if t and (t - 1) % n == k]  # goal rows, in current order
        extra += len(in_col) - _lis_length(in_col)
    return manhattan(state, n) + 2 * extra


def build_pdb(pattern: tuple, n: int) -> dict:
    """Additive pattern database: for every placement of the pattern tiles, the minimum number of
    moves of pattern tiles needed to bring them home (moves of other tiles are free)."""
    cells = n * n
    start = (tuple(t - 1 for t in pattern), cells - 1)  # (positions of pattern tiles, blank position)
    dist = {start: 0}
    dq = deque([start])
    while dq:
        key = dq.popleft()
        pos, b = key
        d = dist[key]
        r, c = divmod(b, n)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            rr, cc = r + dr, c + dc
            if not (0 <= rr < n and 0 <= cc < n):
                continue
            j = rr * n + cc
            if j in pos:
                new = (tuple(b if p == j else p for p in pos), j)
                cost = 1
            else:
                new, cost = (pos, j), 0
            if d + cost < dist.get(new, math.inf):
                dist[new] = d + cost
                (dq.appendleft if cost == 0 else dq.append)(new)
    pdb = {}
    for (pos, _), d in dist.items():
        if d < pdb.get(pos, math.inf):
            pdb[pos] = d
    return pdb


def pdb_heuristic(state: tuple, patterns, pdbs) -> int:
    where = {t: i for i, t in enumerate(state)}
    return sum(pdb[tuple(where[t] for t in pattern)] for pattern, pdb in zip(patterns, pdbs))


# ---------------------------------------------------------------------------
# Part 3: IDA* and weighted A*
# ---------------------------------------------------------------------------


def ida_star(start, is_goal, successors, h):
    """Returns (cost of an optimal path, number of expansions over all iterations)."""
    expansions = 0
    path = [start]
    on_path = {start}

    def dfs(g, bound):
        nonlocal expansions
        s = path[-1]
        f = g + h(s)
        if f > bound:
            return f
        if is_goal(s):
            return -1.0
        expansions += 1
        smallest = math.inf
        for t, c in successors(s):
            if t in on_path:
                continue
            path.append(t)
            on_path.add(t)
            r = dfs(g + c, bound)
            if r == -1.0:
                return -1.0
            path.pop()
            on_path.discard(t)
            smallest = min(smallest, r)
        return smallest

    bound = h(start)
    while True:
        r = dfs(0.0, bound)
        if r == -1.0:
            return _path_cost(path, successors), expansions
        if r == math.inf:
            return math.inf, expansions
        bound = r


def _path_cost(path, successors) -> float:
    return sum(dict(successors(a))[b] for a, b in zip(path, path[1:]))


# ---------------------------------------------------------------------------
# Part 4: local search
# ---------------------------------------------------------------------------


def tour_length(tour, pts: np.ndarray) -> float:
    p = pts[np.asarray(tour)]
    return float(np.sum(np.linalg.norm(p - np.roll(p, -1, axis=0), axis=1)))


def nearest_neighbor_tour(pts: np.ndarray) -> list:
    n = len(pts)
    tour, left = [0], set(range(1, n))
    while left:
        last = pts[tour[-1]]
        nxt = min(left, key=lambda j: np.linalg.norm(pts[j] - last))
        tour.append(nxt)
        left.remove(nxt)
    return tour


def two_opt_delta(tour, pts: np.ndarray, i: int, j: int) -> float:
    n = len(tour)
    a, b = pts[tour[i - 1]], pts[tour[i]]
    c, d = pts[tour[j]], pts[tour[(j + 1) % n]]
    dist = lambda x, y: math.hypot(x[0] - y[0], x[1] - y[1])
    return dist(a, c) + dist(b, d) - dist(a, b) - dist(c, d)


def two_opt(tour, pts: np.ndarray) -> list:
    tour = list(tour)
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                if two_opt_delta(tour, pts, i, j) < -1e-12:
                    tour[i:j + 1] = tour[i:j + 1][::-1]
                    improved = True
    return tour


def simulated_annealing(tour, pts: np.ndarray, steps: int, t_start: float, t_end: float, rng: np.random.Generator) -> list:
    tour = list(tour)
    n = len(tour)
    cur = best_len = tour_length(tour, pts)
    best = tour[:]
    for k in range(steps):
        T = t_start * (t_end / t_start) ** (k / steps)
        i, j = sorted(rng.choice(np.arange(1, n), size=2, replace=False))
        delta = two_opt_delta(tour, pts, i, j)
        if delta < 0 or rng.random() < math.exp(-delta / T):
            tour[i:j + 1] = tour[i:j + 1][::-1]
            cur += delta
            if cur < best_len:
                best_len, best = cur, tour[:]
    return best


def queen_conflicts(cols: np.ndarray) -> int:
    n = len(cols)
    rows = np.arange(n)
    same_col = cols[:, None] == cols[None, :]
    same_diag = np.abs(cols[:, None] - cols[None, :]) == np.abs(rows[:, None] - rows[None, :])
    return int(np.triu(same_col | same_diag, k=1).sum())


def min_conflicts(n: int, max_steps: int, rng: np.random.Generator):
    """Returns (cols, steps): cols[r] is the column of the queen in row r, or (None, max_steps) on failure."""
    cols = np.empty(n, dtype=np.int64)
    col_count = np.zeros(n, dtype=np.int64)
    d1 = np.zeros(2 * n, dtype=np.int64)  # r + c
    d2 = np.zeros(2 * n, dtype=np.int64)  # r - c + n
    for r in range(n):  # greedy start: each row takes a least-conflicted column
        conf = col_count + d1[r + np.arange(n)] + d2[r - np.arange(n) + n]
        c = int(rng.choice(np.flatnonzero(conf == conf.min())))
        cols[r] = c
        col_count[c] += 1
        d1[r + c] += 1
        d2[r - c + n] += 1
    for step in range(max_steps):
        conf_now = col_count[cols] + d1[np.arange(n) + cols] + d2[np.arange(n) - cols + n] - 3
        bad = np.flatnonzero(conf_now > 0)
        if len(bad) == 0:
            return cols, step
        r = int(rng.choice(bad))
        c0 = cols[r]
        col_count[c0] -= 1
        d1[r + c0] -= 1
        d2[r - c0 + n] -= 1
        conf = col_count + d1[r + np.arange(n)] + d2[r - np.arange(n) + n]
        c = int(rng.choice(np.flatnonzero(conf == conf.min())))
        cols[r] = c
        col_count[c] += 1
        d1[r + c] += 1
        d2[r - c + n] += 1
    return None, max_steps
