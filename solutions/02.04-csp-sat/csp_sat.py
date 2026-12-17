"""Reference solution for lab 02.04."""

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
    removed = {a for a in domains[x] if not any(csp.ok(x, a, y, b) for b in domains[y])}
    domains[x] -= removed
    return bool(removed)


def ac3(csp: CSP, domains: dict, arcs=None):
    """Make every arc consistent, in place. Returns False if some domain becomes empty."""
    queue = deque(arcs if arcs is not None else [(x, y) for x in csp.domains for y in csp.neighbors[x]])
    while queue:
        x, y = queue.popleft()
        if revise(csp, domains, x, y):
            if not domains[x]:
                return False
            queue.extend((z, x) for z in csp.neighbors[x] if z != y)
    return True


class SearchLimit(Exception):
    """Raised by backtrack when it exceeds max_nodes. (Given.)"""


def backtrack(csp: CSP, mrv: bool = True, inference: str = "fc", stats=None, max_nodes=None):
    """Backtracking search. inference is "none", "fc" (forward checking), or "mac" (maintain arc consistency).
    Returns a complete assignment (dict) or None; stats["nodes"] counts assignments tried. Raises
    SearchLimit if more than max_nodes assignments are tried."""
    if stats is None:
        stats = {}
    stats.setdefault("nodes", 0)
    order = list(csp.domains)

    def consistent(var, val, assignment):
        return all(csp.ok(var, val, y, assignment[y]) for y in csp.neighbors[var] if y in assignment)

    def rec(assignment, domains):
        if len(assignment) == len(order):
            return dict(assignment)
        unassigned = [v for v in order if v not in assignment]
        var = min(unassigned, key=lambda v: len(domains[v])) if mrv else unassigned[0]
        for val in sorted(domains[var]):
            stats["nodes"] += 1
            if max_nodes is not None and stats["nodes"] > max_nodes:
                raise SearchLimit
            if not consistent(var, val, assignment):
                continue
            new = {v: set(d) for v, d in domains.items()}
            new[var] = {val}
            if inference == "fc":
                wiped = False
                for y in csp.neighbors[var]:
                    if y not in assignment:
                        new[y] = {b for b in new[y] if csp.ok(var, val, y, b)}
                        if not new[y]:
                            wiped = True
                            break
                if wiped:
                    continue
            elif inference == "mac":
                if not ac3(csp, new, [(y, var) for y in csp.neighbors[var] if y not in assignment]):
                    continue
            assignment[var] = val
            result = rec(assignment, new)
            if result is not None:
                return result
            del assignment[var]
        return None

    return rec({}, {v: set(d) for v, d in csp.domains.items()})


def sudoku_csp(grid: str) -> CSP:
    """grid: 81 characters, digits 1-9 for clues and '.' or '0' for blanks, row by row."""
    cells = [(r, c) for r in range(9) for c in range(9)]
    domains = {}
    for (r, c), ch in zip(cells, grid):
        domains[(r, c)] = {int(ch)} if ch in "123456789" else set(range(1, 10))
    neighbors = {
        (r, c): {(rr, cc) for (rr, cc) in cells if (rr, cc) != (r, c) and (rr == r or cc == c or (rr // 3, cc // 3) == (r // 3, c // 3))}
        for (r, c) in cells
    }
    return CSP(domains, neighbors, lambda x, a, y, b: a != b)


def queens_csp(n: int) -> CSP:
    domains = {r: set(range(n)) for r in range(n)}
    neighbors = {r: set(range(n)) - {r} for r in range(n)}
    return CSP(domains, neighbors, lambda r1, c1, r2, c2: c1 != c2 and abs(c1 - c2) != abs(r1 - r2))


# ---------------------------------------------------------------------------
# Part 2: SAT - DPLL and CDCL
# ---------------------------------------------------------------------------


def check_model(clauses, model) -> bool:
    """model[v] is the boolean value of variable v (index 0 unused)."""
    return all(any((lit > 0) == model[abs(lit)] for lit in c) for c in clauses)


def random_3sat(n: int, m: int, rng: np.random.Generator):
    clauses = []
    for _ in range(m):
        vs = rng.choice(np.arange(1, n + 1), size=3, replace=False)
        signs = rng.choice([-1, 1], size=3)
        clauses.append([int(v * s) for v, s in zip(vs, signs)])
    return clauses


def pigeonhole(n: int):
    """n + 1 pigeons, n holes: variable p * n + h + 1 means pigeon p is in hole h. Unsatisfiable."""
    var = lambda p, h: p * n + h + 1
    clauses = [[var(p, h) for h in range(n)] for p in range(n + 1)]
    for h in range(n):
        for p in range(n + 1):
            for q in range(p + 1, n + 1):
                clauses.append([-var(p, h), -var(q, h)])
    return clauses


def dpll(clauses, n: int, stats=None):
    """Returns a model (list of n + 1 booleans, index 0 unused) or None. stats["decisions"] counts branches."""
    if stats is None:
        stats = {}
    stats.setdefault("decisions", 0)

    def simplify(cls, lit):
        out = []
        for c in cls:
            if lit in c:
                continue
            if -lit in c:
                c = [x for x in c if x != -lit]
                if not c:
                    return None
            out.append(c)
        return out

    def rec(cls, assign):
        while True:  # unit propagation
            unit = next((c[0] for c in cls if len(c) == 1), None)
            if unit is None:
                break
            assign[abs(unit)] = unit > 0
            cls = simplify(cls, unit)
            if cls is None:
                return None
        if not cls:
            return assign
        lits = {x for c in cls for x in c}  # pure literal elimination
        pure = [x for x in lits if -x not in lits]
        if pure:
            for x in pure:
                assign[abs(x)] = x > 0
                cls = simplify(cls, x)
            return rec(cls, assign)
        shortest = min(cls, key=len)
        v = abs(shortest[0])
        for lit in (v, -v):
            stats["decisions"] += 1
            new = simplify(cls, lit)
            if new is not None:
                result = rec(new, {**assign, v: lit > 0})
                if result is not None:
                    return result
        return None

    result = rec([list(c) for c in clauses], {})
    if result is None:
        return None
    return [False] + [bool(result.get(v, False)) for v in range(1, n + 1)]


def luby(i: int) -> int:
    """The i-th term (1-based) of the Luby sequence 1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8, ..."""
    k = 1
    while (1 << k) - 1 < i:
        k += 1
    while (1 << k) - 1 != i:
        i -= (1 << (k - 1)) - 1
        k = 1
        while (1 << k) - 1 < i:
            k += 1
    return 1 << (k - 1)


def cdcl(clauses, n: int, stats=None, restart_base: int = 100):
    """Conflict-driven clause learning with two watched literals, first-UIP learning, non-chronological
    backjumping, VSIDS-style activities, phase saving, and Luby restarts.
    Returns a model (list of n + 1 booleans, index 0 unused) or None if unsatisfiable."""
    if stats is None:
        stats = {}
    stats.update(decisions=0, conflicts=0, propagations=0, learned=0)
    val = [0] * (n + 1)  # 1 true, -1 false, 0 unassigned
    level = [0] * (n + 1)
    reason = [None] * (n + 1)
    phase = [False] * (n + 1)
    activity = [0.0] * (n + 1)
    bump = 1.0
    trail: list[int] = []
    trail_lim: list[int] = []
    db: list[list[int]] = []
    watches: dict[int, list[int]] = {lit: [] for v in range(1, n + 1) for lit in (v, -v)}

    def value(lit):
        return val[abs(lit)] * (1 if lit > 0 else -1)

    def assign(lit, why):
        v = abs(lit)
        val[v] = 1 if lit > 0 else -1
        level[v] = len(trail_lim)
        reason[v] = why
        trail.append(lit)

    def add_clause(c):
        db.append(c)
        watches[c[0]].append(len(db) - 1)
        watches[c[1]].append(len(db) - 1)
        return len(db) - 1

    units = []
    for c in clauses:
        c = list(dict.fromkeys(c))
        if any(-x in c for x in c):
            continue  # tautology
        if not c:
            return None
        if len(c) == 1:
            units.append(c[0])
        else:
            add_clause(c)
    for u in units:
        if value(u) == -1:
            return None
        if value(u) == 0:
            assign(u, None)

    qhead = 0

    def propagate():
        nonlocal qhead
        while qhead < len(trail):
            p = trail[qhead]
            qhead += 1
            false_lit = -p
            ws = watches[false_lit]
            i = 0
            while i < len(ws):
                ci = ws[i]
                c = db[ci]
                if c[0] == false_lit:
                    c[0], c[1] = c[1], c[0]
                if value(c[0]) == 1:
                    i += 1
                    continue
                for k in range(2, len(c)):
                    if value(c[k]) != -1:
                        c[1], c[k] = c[k], c[1]
                        watches[c[1]].append(ci)
                        ws[i] = ws[-1]
                        ws.pop()
                        break
                else:
                    if value(c[0]) == -1:
                        return ci
                    stats["propagations"] += 1
                    assign(c[0], ci)
                    i += 1
        return None

    def analyze(ci):
        nonlocal bump
        learned = [0]
        seen = [False] * (n + 1)
        counter = 0
        idx = len(trail) - 1
        clause = db[ci]
        p = None
        while True:
            for lit in clause:
                if p is not None and lit == p:
                    continue
                v = abs(lit)
                if not seen[v] and level[v] > 0:
                    seen[v] = True
                    activity[v] += bump
                    if level[v] == len(trail_lim):
                        counter += 1
                    else:
                        learned.append(lit)
            while not seen[abs(trail[idx])]:
                idx -= 1
            p = trail[idx]
            idx -= 1
            seen[abs(p)] = False
            counter -= 1
            if counter == 0:
                break
            clause = db[reason[abs(p)]]
        learned[0] = -p
        bump /= 0.95
        if len(learned) == 1:
            return learned, 0
        j = max(range(1, len(learned)), key=lambda t: level[abs(learned[t])])
        learned[1], learned[j] = learned[j], learned[1]
        return learned, level[abs(learned[1])]

    def backjump(lvl):
        nonlocal qhead
        while len(trail_lim) > lvl:
            start = trail_lim.pop()
            while len(trail) > start:
                lit = trail.pop()
                v = abs(lit)
                phase[v] = lit > 0
                val[v] = 0
                reason[v] = None
        qhead = min(qhead, len(trail))

    restart_count, conflicts_since = 1, 0
    while True:
        ci = propagate()
        if ci is not None:
            stats["conflicts"] += 1
            conflicts_since += 1
            if not trail_lim:
                return None
            learned, back = analyze(ci)
            backjump(back)
            if len(learned) == 1:
                assign(learned[0], None)
            else:
                assign(learned[0], add_clause(learned))
                stats["learned"] += 1
            continue
        if conflicts_since >= restart_base * luby(restart_count):
            restart_count += 1
            conflicts_since = 0
            backjump(0)
            continue
        free = [v for v in range(1, n + 1) if val[v] == 0]
        if not free:
            return [False] + [val[v] == 1 for v in range(1, n + 1)]
        v = max(free, key=lambda u: activity[u])
        stats["decisions"] += 1
        trail_lim.append(len(trail))
        assign(v if phase[v] else -v, None)


# ---------------------------------------------------------------------------
# Part 3: encoding problems as SAT
# ---------------------------------------------------------------------------


def exactly_one(lits):
    return [list(lits)] + [[-a, -b] for i, a in enumerate(lits) for b in lits[i + 1:]]


def sudoku_cnf(grid: str):
    """Variable 81 * r + 9 * c + d (d = 1..9) means cell (r, c) holds digit d. Returns (clauses, n_vars)."""
    var = lambda r, c, d: 81 * r + 9 * c + d
    clauses = []
    for r in range(9):
        for c in range(9):
            clauses += exactly_one([var(r, c, d) for d in range(1, 10)])
    for d in range(1, 10):
        for k in range(9):
            clauses += exactly_one([var(k, c, d) for c in range(9)])
            clauses += exactly_one([var(r, k, d) for r in range(9)])
            br, bc = 3 * (k // 3), 3 * (k % 3)
            clauses += exactly_one([var(br + i, bc + j, d) for i in range(3) for j in range(3)])
    for i, ch in enumerate(grid):
        if ch in "123456789":
            clauses.append([var(i // 9, i % 9, int(ch))])
    return clauses, 729


def decode_sudoku(model) -> str:
    out = []
    for r in range(9):
        for c in range(9):
            out.append(str(next(d for d in range(1, 10) if model[81 * r + 9 * c + d])))
    return "".join(out)
