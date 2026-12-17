import math

import numpy as np
import pytest

import planning as P

# --- Part 1 --------------------------------------------------------------------


def test_resolve():
    assert P.resolve(frozenset({1, 2}), frozenset({-1, 3})) == [frozenset({2, 3})]
    assert P.resolve(frozenset({1}), frozenset({-1})) == [frozenset()]
    assert P.resolve(frozenset({1, 2}), frozenset({-1, -2})) == []  # both resolvents are tautologies
    assert P.resolve(frozenset({1, 2}), frozenset({3})) == []


def test_entails():
    kb = [[-1, 2], [-2, 3], [1]]  # P -> Q, Q -> R, P
    assert P.entails(kb, 3)
    assert not P.entails(kb[:2], 3)
    assert not P.entails(kb, -3)
    # Proof by cases: (A or B), A -> C, B -> C entail C.
    assert P.entails([[1, 2], [-1, 3], [-2, 3]], 3)


# --- Part 2 --------------------------------------------------------------------


def test_unify():
    s = P.unify(("knows", "john", "?x"), ("knows", "?y", ("mother", "?y")))
    assert P.substitute(("knows", "?y", "?x"), s) == ("knows", "john", ("mother", "john"))
    assert P.unify(("knows", "john", "?x"), ("knows", "?x", "elizabeth")) is None
    assert P.unify("?x", ("f", "?x")) is None  # occurs check
    assert P.unify(("p", "?x", "?y"), ("p", "?y", "a")) is not None
    s0 = {"?z": "b"}
    s = P.unify(("q", "?z"), ("q", "?w"), s0)
    assert s0 == {"?z": "b"} and P.substitute("?w", s) == "b"
    assert P.unify(("p", "a"), ("p", "a", "b")) is None


def test_forward_chain():
    facts = {("parent", "a", "b"), ("parent", "b", "c"), ("parent", "c", "d")}
    rules = [
        ([("parent", "?x", "?y")], ("ancestor", "?x", "?y")),
        ([("parent", "?x", "?y"), ("ancestor", "?y", "?z")], ("ancestor", "?x", "?z")),
    ]
    known = P.forward_chain(facts, rules)
    anc = {f for f in known if f[0] == "ancestor"}
    assert len(anc) == 6 and ("ancestor", "a", "d") in anc


# --- Part 3 --------------------------------------------------------------------

SUSSMAN_INIT = [["a", "c"], ["b"]]  # c sits on a; b on the table
SUSSMAN_GOAL = frozenset({"on(a,b)", "on(b,c)"})


def test_domain():
    acts = P.blocks_world_actions(["a", "b", "c", "d"])
    assert len(acts) == 2 * 4 + 2 * 4 * 3
    by = {a.name: a for a in acts}
    assert by["stack(a,b)"].pre == frozenset({"holding(a)", "clear(b)"})
    assert by["unstack(a,b)"].add == frozenset({"holding(a)", "clear(b)"})
    s = P.blocks_state(SUSSMAN_INIT)
    assert P.applicable(s, by["unstack(c,a)"]) and not P.applicable(s, by["pickup(a)"])
    t = P.progress(s, by["unstack(c,a)"])
    assert "holding(c)" in t and "clear(a)" in t and "handempty" not in t and "on(c,a)" not in t


def test_sussman_anomaly():
    acts = P.blocks_world_actions(["a", "b", "c"])
    init = P.blocks_state(SUSSMAN_INIT)
    plan, _ = P.search_plan(init, SUSSMAN_GOAL, acts)
    assert len(plan) == 6 and P.validate(plan, init, SUSSMAN_GOAL, acts)
    assert not P.validate(plan[1:], init, SUSSMAN_GOAL, acts)
    assert (P.h_max(init, SUSSMAN_GOAL, acts), P.h_add(init, SUSSMAN_GOAL, acts), P.h_ff(init, SUSSMAN_GOAL, acts)) == (3, 5, 5)


def random_problem(blocks, rng):
    def towers():
        perm = list(rng.permutation(blocks))
        out = []
        while perm:
            k = int(rng.integers(1, len(perm) + 1))
            out.append([str(b) for b in perm[:k]])
            perm = perm[k:]
        return out

    return P.blocks_state(towers()), frozenset(f for f in P.blocks_state(towers()) if f.startswith("on"))


def test_heuristic_properties():
    rng = np.random.default_rng(0)
    blocks = list("abcde")
    acts = P.blocks_world_actions(blocks)
    add_over = 0
    for _ in range(25):
        init, goal = random_problem(blocks, rng)
        opt = len(P.search_plan(init, goal, acts)[0])
        hm, ha = P.h_max(init, goal, acts), P.h_add(init, goal, acts)
        assert hm <= opt  # h_max is admissible
        assert hm <= ha
        add_over += ha > opt
    assert add_over > 5  # h_add is not
    assert P.h_ff(P.blocks_state([["a"]]), frozenset({"on(a,b)"}), P.blocks_world_actions(["a"])) == math.inf


def test_search_strategies():
    rng = np.random.default_rng(1)
    blocks = list("abcdef")
    acts = P.blocks_world_actions(blocks)
    bfs_ex = astar_ex = ff_ex = 0
    for _ in range(3):
        init, goal = random_problem(blocks, rng)
        p_bfs, e_bfs = P.search_plan(init, goal, acts)
        p_astar, e_astar = P.search_plan(init, goal, acts, h=P.h_max)
        p_ff, e_ff = P.search_plan(init, goal, acts, h=P.h_ff, greedy=True)
        assert len(p_bfs) == len(p_astar)  # both optimal
        assert P.validate(p_ff, init, goal, acts) and len(p_ff) >= len(p_bfs)
        bfs_ex, astar_ex, ff_ex = bfs_ex + e_bfs, astar_ex + e_astar, ff_ex + e_ff
    assert astar_ex < bfs_ex / 2 and ff_ex < astar_ex / 5
