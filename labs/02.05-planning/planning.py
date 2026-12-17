"""Lab 02.05: logic and planning.

Part 1: propositional resolution - deciding entailment by refutation.
Part 2: first-order unification and Datalog-style forward chaining.
Part 3: STRIPS planning in blocks world - the domain, progression, plan validation, the delete-relaxation
        heuristics h_max, h_add, and h_FF, and forward state-space search.

Clauses are collections of nonzero ints (v is variable v, -v its negation). First-order terms: a variable
is a string starting with "?", a constant is any other string, and a compound term or atom is a tuple
(functor, arg1, ..., argk). Planning facts are strings such as "on(a,b)".

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/02.05-planning
"""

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
    """All resolvents of clauses c1 and c2 (frozensets): for each literal l in c1 with -l in c2, the union of
    c1 without l and c2 without -l. Skip resolvents containing a complementary pair (tautologies).
    """
    raise NotImplementedError  # TODO


def entails(kb, query: int, max_clauses: int = 100_000) -> bool:
    """Whether kb (a list of clauses) entails the literal `query`, by refutation: start from kb plus the clause
    [-query], repeatedly add every resolvent of every pair of clauses, and return True as soon as the empty
    clause appears, False when a full round adds nothing new. Raise RuntimeError if the set grows past
    max_clauses.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: first-order unification and forward chaining
# ---------------------------------------------------------------------------
# Terms: a variable is a string starting with "?"; a constant is any other string; a compound term or
# atom is a tuple (functor, arg1, ..., argk).


def is_var(t) -> bool:
    return isinstance(t, str) and t.startswith("?")


def substitute(t, s: dict):
    """Apply substitution s (a dict from variables to terms) to term t, following chains of bindings."""
    raise NotImplementedError  # TODO


def occurs(v: str, t, s: dict) -> bool:
    """Whether variable v occurs in term t after applying s."""
    raise NotImplementedError  # TODO


def unify(x, y, s: dict | None = None):
    """The most general unifier of x and y that extends s (a new dict; do not modify s), or None. Apply s to
    both sides first; bind a variable to the other side unless the occurs check fails; unify tuples of
    equal length argument by argument; anything else unifies only if equal.
    """
    raise NotImplementedError  # TODO


def forward_chain(facts, rules):
    """Datalog forward chaining. Each rule is (body, head): a list of atoms and an atom. Repeatedly, for each
    rule, find every substitution that unifies all body atoms with known facts (join the body atoms one at
    a time) and add the substituted head. Stop when a full pass adds nothing. Return the set of all facts.
    """
    raise NotImplementedError  # TODO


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
    """All ground blocks-world actions for the given block names (strings), in this order: for each x,
    pickup(x) and putdown(x), then for each y != x, stack(x,y) and unstack(x,y).
      pickup(x):    pre {clear(x), ontable(x), handempty}; add {holding(x)}; delete the preconditions.
      putdown(x):   pre {holding(x)}; add {clear(x), ontable(x), handempty}; delete {holding(x)}.
      stack(x,y):   pre {holding(x), clear(y)}; add {on(x,y), clear(x), handempty}; delete the preconditions.
      unstack(x,y): pre {on(x,y), clear(x), handempty}; add {holding(x), clear(y)}; delete the preconditions.
    Fact strings have no spaces, e.g. "on(a,b)".
    """
    raise NotImplementedError  # TODO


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
    """Whether all of a's preconditions hold in state."""
    raise NotImplementedError  # TODO


def progress(state: frozenset, a: Action) -> frozenset:
    """The state after applying a: (state - delete) | add."""
    raise NotImplementedError  # TODO


def validate(plan, init: frozenset, goal: frozenset, actions) -> bool:
    """Whether the plan (a list of action names) is applicable step by step from init and ends in a state
    containing every goal fact.
    """
    raise NotImplementedError  # TODO


def h_max_add(state: frozenset, goal: frozenset, actions, combine) -> float:
    """Delete-relaxation heuristic. Facts in `state` cost 0. Repeatedly, for every action whose preconditions
    all have a cost, the action costs 1 + combine(costs of its preconditions) (just 1 with no
    preconditions), and each fact it adds gets that cost if it is lower than the fact's current cost. Stop
    when nothing changes. Return combine(costs of the goal facts), or inf if some goal fact has no cost.
    """
    raise NotImplementedError  # TODO


def h_max(state, goal, actions) -> float:
    return h_max_add(state, goal, actions, max)


def h_add(state, goal, actions) -> float:
    return h_max_add(state, goal, actions, sum)


def h_ff(state: frozenset, goal: frozenset, actions) -> float:
    """FF's heuristic. Build the relaxed planning graph: layer 0 is the state's facts; layer t adds every fact
    added by an action whose preconditions are all in layers < t, recording that action as the fact's
    achiever (the first such action in list order) and t as its level. Stop when all goal facts are present
    (inf if a layer adds nothing). Then extract a relaxed plan backward: put each goal fact at its level;
    for t from the last layer down to 1, for each fact at level t, add its achiever to the plan (once) and
    put the achiever's preconditions at their levels. Return the number of distinct actions in the plan.
    """
    raise NotImplementedError  # TODO


def search_plan(init: frozenset, goal: frozenset, actions, h=None, w: float = 1.0, greedy: bool = False):
    """Forward search from init to any state containing goal. With h=None: breadth-first search (count an
    expansion per dequeued non-goal state). Otherwise best-first search with priority g + w * h, or h alone
    if greedy, with a closed set; states with infinite h are not pushed; break ties in insertion order.
    Returns (plan as a list of action names, expansions), or (None, expansions).
    """
    raise NotImplementedError  # TODO


def _extract(parent, s) -> list:
    plan = []
    while parent[s] is not None:
        s, name = parent[s]
        plan.append(name)
    return plan[::-1]
