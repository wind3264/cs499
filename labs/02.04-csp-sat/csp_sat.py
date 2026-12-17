"""Lab 02.04: constraint satisfaction and SAT.

Part 1: binary CSPs - arc consistency (AC-3) and backtracking search with MRV, forward checking, and
        maintained arc consistency, on sudoku and n-queens.
Part 2: SAT - DPLL, and a conflict-driven clause learning (CDCL) solver with watched literals, first-UIP
        learning, backjumping, activity-based branching, phase saving, and restarts.
Part 3: encoding problems as CNF: pigeonhole and sudoku.

Formulas are lists of clauses; a clause is a list of nonzero ints, where v means variable v is true and -v
means it is false (variables are 1..n, as in the DIMACS format). A model is a list of n + 1 booleans whose
index 0 is unused.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/02.04-csp-sat
"""

from __future__ import annotations

from collections import deque

import numpy as np

# ---------------------------------------------------------------------------
# Part 1: constraint satisfaction
# ---------------------------------------------------------------------------


class CSP:
    """A binary CSP: domains maps each variable to a set of values, neighbors maps each variable to the
    variables it shares a constraint with, and ok(x, a, y, b) says whether x = a and y = b are compatible.
    (Given.)"""

    def __init__(self, domains: dict, neighbors: dict, ok):
        self.domains, self.neighbors, self.ok = domains, neighbors, ok


def revise(csp: CSP, domains: dict, x, y) -> bool:
    """Remove from domains[x] every value a with no value b in domains[y] such that csp.ok(x, a, y, b).
    Return True if anything was removed.
    """
    raise NotImplementedError  # TODO


def ac3(csp: CSP, domains: dict, arcs=None):
    """AC-3, modifying `domains` in place. Start from the given arcs, or from every arc (x, y) with y a
    neighbor of x. Pop arcs from a FIFO queue; whenever revise(x, y) removes values, return False if
    domains[x] became empty, and otherwise enqueue (z, x) for every neighbor z of x other than y.
    Return True when the queue empties.
    """
    raise NotImplementedError  # TODO


class SearchLimit(Exception):
    """Raised by backtrack when it exceeds max_nodes. (Given.)"""


def backtrack(csp: CSP, mrv: bool = True, inference: str = "fc", stats=None, max_nodes=None):
    """Recursive backtracking search over csp.domains (in their dict order when mrv is False; otherwise pick
    the unassigned variable with the fewest remaining values, ties by dict order). Try values in sorted
    order; count each try in stats["nodes"] and raise SearchLimit once it exceeds max_nodes. Skip a value
    that conflicts with an assigned neighbor. Then copy the current domains, set the variable's domain to
    {value}, and apply the inference:
      "none": nothing;
      "fc":   remove incompatible values from each unassigned neighbor's domain; fail if one empties;
      "mac":  run ac3 on the arcs (y, var) for unassigned neighbors y; fail if it returns False.
    Return a complete assignment dict, or None if there is none.
    """
    raise NotImplementedError  # TODO


def sudoku_csp(grid: str) -> CSP:
    """The sudoku CSP. Variables are (row, col); a clue's domain is {digit}, a blank's is {1..9}; neighbors
    are the other cells in the same row, column, or 3x3 box; the constraint is a != b. Blanks in `grid`
    are '.' or '0'.
    """
    raise NotImplementedError  # TODO


def queens_csp(n: int) -> CSP:
    """n-queens as a CSP: variable r is the column of the queen in row r; every pair of rows is constrained
    (different columns, not on a diagonal).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: SAT - DPLL and CDCL
# ---------------------------------------------------------------------------


def check_model(clauses, model) -> bool:
    """Whether every clause has a literal made true by the model."""
    raise NotImplementedError  # TODO


def random_3sat(n: int, m: int, rng: np.random.Generator):
    clauses = []
    for _ in range(m):
        vs = rng.choice(np.arange(1, n + 1), size=3, replace=False)
        signs = rng.choice([-1, 1], size=3)
        clauses.append([int(v * s) for v, s in zip(vs, signs)])
    return clauses


def pigeonhole(n: int):
    """The pigeonhole formula: n + 1 pigeons, n holes. Variable p * n + h + 1 (p = 0..n, h = 0..n-1) means
    pigeon p is in hole h. Each pigeon is in some hole (one clause per pigeon, holes in order), and no two
    pigeons share a hole (a clause [-x, -y] for each hole and each pair p < q).
    """
    raise NotImplementedError  # TODO


def dpll(clauses, n: int, stats=None):
    """DPLL. Repeatedly apply unit propagation (a one-literal clause forces its literal; simplify: drop
    satisfied clauses, delete false literals, fail on an empty clause), then pure-literal elimination. If no
    clauses remain, return the model (unassigned variables False). Otherwise branch on the variable of the
    first literal of a shortest clause, trying true then false, counting each try in stats["decisions"].
    Returns a model or None.
    """
    raise NotImplementedError  # TODO


def luby(i: int) -> int:
    """The i-th term (1-based) of the Luby sequence 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, ...:
    luby(i) = 2^(k-1) if i = 2^k - 1, else luby(i - 2^(k-1) + 1) where 2^(k-1) <= i < 2^k - 1.
    """
    raise NotImplementedError  # TODO


def cdcl(clauses, n: int, stats=None, restart_base: int = 100):
    """CDCL solver. Returns a model or None (unsatisfiable), and fills stats with counts of decisions,
    conflicts, propagations (literals assigned by unit propagation), and learned (clauses of length >= 2).

    State: val[v] in {1, -1, 0}; level[v]; reason[v] (index of the clause that forced v, or None); a trail
    of assigned literals in order; trail_lim[d] = trail length when decision level d + 1 began; a clause
    database; watches[lit] = indices of clauses watching lit. Each clause of length >= 2 watches its first
    two literals.

    1. Load: drop duplicate literals and tautologies; return None on an empty clause; assign unit clauses
       at level 0 (return None if two contradict); add the rest to the database with watches.
    2. Propagate (from a queue head into the trail): for each newly true literal p, visit the clauses
       watching -p. Make -p the clause's second literal. If the first is true, keep the watch. Otherwise
       look for a non-false literal among the rest; if found, swap it into position 1 and move the watch.
       If none: the first literal is false -> conflict (return the clause); else assign it with this clause
       as reason.
    3. On a conflict at level 0 return None. Otherwise analyze it to the first UIP: walk the trail
       backward, resolving with reason clauses, until exactly one literal of the current level remains;
       bump the activity of every variable seen (activity += bump; then bump /= 0.95 per conflict); skip
       level-0 literals. The learned clause is [negation of the UIP literal] + the lower-level literals;
       put the one with the highest level second. Backjump to that level (0 for a unit clause): unassign
       later literals, saving each variable's last value as its phase. Add the clause (unless unit) and
       assign its first literal with it as reason.
    4. After restart_base * luby(r) conflicts since the last restart, backjump to level 0 and increment r.
    5. Otherwise, if no variable is unassigned, return the model. Else decide: open a new level and assign
       the unassigned variable of highest activity (ties to the smallest index) to its saved phase
       (initially False).
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: encoding problems as SAT
# ---------------------------------------------------------------------------


def exactly_one(lits):
    """Clauses saying exactly one of lits is true: one at-least-one clause, then pairwise [-a, -b]."""
    raise NotImplementedError  # TODO


def sudoku_cnf(grid: str):
    """CNF for sudoku with variable 81 * r + 9 * c + d meaning cell (r, c) holds d (1..9). Exactly one digit per
    cell; each digit exactly once per row, column, and box; and a unit clause per clue. Returns
    (clauses, 729).
    """
    raise NotImplementedError  # TODO


def decode_sudoku(model) -> str:
    out = []
    for r in range(9):
        for c in range(9):
            out.append(str(next(d for d in range(1, 10) if model[81 * r + 9 * c + d])))
    return "".join(out)
