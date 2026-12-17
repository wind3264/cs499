"""Reference solution for lab 02.05."""

from __future__ import annotations

import heapq
import itertools
import math
from collections import deque
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Part 1: propositional resolution
# ---------------------------------------------------------------------------


def resolve(c1: frozenset, c2: frozenset) -> list:
    """All resolvents of two clauses (frozensets of nonzero ints), skipping tautologies."""
    out = []
    for lit in c1:
        if -lit in c2:
            r = (c1 - {lit}) | (c2 - {-lit})
            if not any(-x in r for x in r):
                out.append(frozenset(r))
    return out


def entails(kb, query: int, max_clauses: int = 100_000) -> bool:
    """Whether the CNF knowledge base kb (list of clauses) entails the literal `query`, by resolution
    refutation: add the negated query and saturate until the empty clause appears or nothing new does."""
    clauses = {frozenset(c) for c in kb} | {frozenset([-query])}
    new_found = True
    while new_found:
        new_found = False
        current = list(clauses)
        for i in range(len(current)):
            for j in range(i + 1, len(current)):
                for r in resolve(current[i], current[j]):
                    if not r:
                        return True
                    if r not in clauses:
                        clauses.add(r)
                        new_found = True
                        if len(clauses) > max_clauses:
                            raise RuntimeError("too many clauses")
    return False


# ---------------------------------------------------------------------------
# Part 2: first-order unification and forward chaining
# ---------------------------------------------------------------------------
# Terms: a variable is a string starting with "?"; a constant is any other string; a compound term or
# atom is a tuple (functor, arg1, ..., argk).


def is_var(t) -> bool:
    return isinstance(t, str) and t.startswith("?")


def substitute(t, s: dict):
    if is_var(t):
        return substitute(s[t], s) if t in s else t
    if isinstance(t, tuple):
        return tuple(substitute(a, s) for a in t)
    return t


def occurs(v: str, t, s: dict) -> bool:
    t = substitute(t, s)
    if t == v:
        return True
    return isinstance(t, tuple) and any(occurs(v, a, s) for a in t)


def unify(x, y, s: dict | None = None):
    """Most general unifier extending s, or None. Includes the occurs check."""
    if s is None:
        s = {}
    x, y = substitute(x, s), substitute(y, s)
    if x == y:
        return s
    if is_var(x):
        return None if occurs(x, y, s) else {**s, x: y}
    if is_var(y):
        return None if occurs(y, x, s) else {**s, y: x}
    if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
        for a, b in zip(x, y):
            s = unify(a, b, s)
            if s is None:
                return None
        return s
    return None


def forward_chain(facts, rules):
    """Datalog forward chaining. facts: ground atoms; rules: (list of body atoms, head atom), every head
    variable occurring in the body. Returns the set of all derivable ground atoms."""
    known = set(facts)
    changed = True
    while changed:
        changed = False
        for body, head in rules:
            substs = [{}]
            for atom in body:
                substs = [s2 for s in substs for f in known if (s2 := unify(atom, f, s)) is not None]
            for s in substs:
                h = substitute(head, s)
                if h not in known:
                    known.add(h)
                    changed = True
    return known


# ---------------------------------------------------------------------------
# Part 3: STRIPS planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Action:
    """A ground STRIPS action. (Given.)"""

    name: str
    pre: frozenset
    add: frozenset
    delete: frozenset


def blocks_world_actions(blocks) -> list:
    acts = []
    for x in blocks:
        acts.append(Action(f"pickup({x})", frozenset({f"clear({x})", f"ontable({x})", "handempty"}),
                           frozenset({f"holding({x})"}), frozenset({f"clear({x})", f"ontable({x})", "handempty"})))
        acts.append(Action(f"putdown({x})", frozenset({f"holding({x})"}),
                           frozenset({f"clear({x})", f"ontable({x})", "handempty"}), frozenset({f"holding({x})"})))
        for y in blocks:
            if x != y:
                acts.append(Action(f"stack({x},{y})", frozenset({f"holding({x})", f"clear({y})"}),
                                   frozenset({f"on({x},{y})", f"clear({x})", "handempty"}), frozenset({f"holding({x})", f"clear({y})"})))
                acts.append(Action(f"unstack({x},{y})", frozenset({f"on({x},{y})", f"clear({x})", "handempty"}),
                                   frozenset({f"holding({x})", f"clear({y})"}), frozenset({f"on({x},{y})", f"clear({x})", "handempty"})))
    return acts


def blocks_state(towers) -> frozenset:
    """Facts for a list of towers, each listed bottom to top, with the hand empty. (Given.)"""
    facts = {"handempty"}
    for t in towers:
        facts.add(f"ontable({t[0]})")
        for below, above in zip(t, t[1:]):
            facts.add(f"on({above},{below})")
        facts.add(f"clear({t[-1]})")
    return frozenset(facts)


def applicable(state: frozenset, a: Action) -> bool:
    return a.pre <= state


def progress(state: frozenset, a: Action) -> frozenset:
    return (state - a.delete) | a.add


def validate(plan, init: frozenset, goal: frozenset, actions) -> bool:
    by_name = {a.name: a for a in actions}
    s = init
    for name in plan:
        a = by_name[name]
        if not applicable(s, a):
            return False
        s = progress(s, a)
    return goal <= s


def h_max_add(state: frozenset, goal: frozenset, actions, combine) -> float:
    """Cost of reaching each fact in the delete relaxation, combining precondition costs with `combine`
    (max gives h_max, sum gives h_add). Returns the combined cost of the goal facts (inf if unreachable)."""
    cost = {f: 0.0 for f in state}
    changed = True
    while changed:
        changed = False
        for a in actions:
            if all(p in cost for p in a.pre):
                c = 1 + (combine(cost[p] for p in a.pre) if a.pre else 0.0)
                for f in a.add:
                    if c < cost.get(f, math.inf):
                        cost[f] = c
                        changed = True
    if not all(g in cost for g in goal):
        return math.inf
    return combine(cost[g] for g in goal) if goal else 0.0


def h_max(state, goal, actions) -> float:
    return h_max_add(state, goal, actions, max)


def h_add(state, goal, actions) -> float:
    return h_max_add(state, goal, actions, sum)


def h_ff(state: frozenset, goal: frozenset, actions) -> float:
    """Length of a relaxed plan extracted from the relaxed planning graph (Hoffmann and Nebel's FF)."""
    level = {f: 0 for f in state}
    achiever = {}
    layer_facts = set(state)
    t = 0
    while not goal <= layer_facts:
        t += 1
        new = {}
        for a in actions:
            if a.pre <= layer_facts:
                for f in a.add:
                    if f not in level and f not in new:
                        new[f] = a
        if not new:
            return math.inf
        for f, a in new.items():
            level[f] = t
            achiever[f] = a
        layer_facts |= set(new)
    plan = set()
    targets = [set() for _ in range(t + 1)]
    for g in goal:
        targets[level[g]].add(g)
    for i in range(t, 0, -1):
        for f in targets[i]:
            a = achiever[f]
            if a.name not in plan:
                plan.add(a.name)
                for p in a.pre:
                    targets[level[p]].add(p)
    return float(len(plan))


def search_plan(init: frozenset, goal: frozenset, actions, h=None, w: float = 1.0, greedy: bool = False):
    """Forward state-space search. h=None is breadth-first search; otherwise best-first with priority
    g + w * h (A* / weighted A*), or h alone if greedy. Returns (plan as action names, expansions)."""
    counter = itertools.count()
    if h is None:
        parent = {init: None}
        q = deque([init])
        expansions = 0
        while q:
            s = q.popleft()
            if goal <= s:
                return _extract(parent, s), expansions
            expansions += 1
            for a in actions:
                if applicable(s, a):
                    t = progress(s, a)
                    if t not in parent:
                        parent[t] = (s, a.name)
                        q.append(t)
        return None, expansions
    g = {init: 0}
    parent = {init: None}
    hv = h(init, goal, actions)
    frontier = [(hv if greedy else w * hv, next(counter), init)]
    expansions = 0
    closed = set()
    while frontier:
        _, _, s = heapq.heappop(frontier)
        if s in closed:
            continue
        if goal <= s:
            return _extract(parent, s), expansions
        closed.add(s)
        expansions += 1
        for a in actions:
            if applicable(s, a):
                t = progress(s, a)
                gt = g[s] + 1
                if gt < g.get(t, math.inf):
                    g[t] = gt
                    parent[t] = (s, a.name)
                    ht = h(t, goal, actions)
                    if ht < math.inf:
                        heapq.heappush(frontier, (ht if greedy else gt + w * ht, next(counter), t))
    return None, expansions


def _extract(parent, s) -> list:
    plan = []
    while parent[s] is not None:
        s, name = parent[s]
        plan.append(name)
    return plan[::-1]
