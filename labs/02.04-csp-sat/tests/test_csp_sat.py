import itertools

import numpy as np
import pytest

import csp_sat as S

# Original puzzles, each with a unique solution: (clues, solution).
PUZZLES = [
    (".3..2.69...9.8......13.65.871.6...8.4....871.5.......41.7..985..4685..71....71.69", "834125697659784132271396548713642985492538716568917324127469853946853271385271469"),
    (".9...3..4..2.85...7..4....31.76.4.........6..4...5.8....69.7.5...31.87..9...26...", "698213574342785961751469283187694325235871649469352817816937452523148796974526138"),
    (".81...7.....4..26.7...5........74....1..6...3.....9.1.1.52.....23..4...6..9..53..", "681932754593417268724856139356174982912568473847329615165293847238741596479685321"),
    (".49..32..8...26...5.2..4..8.1.......6...753.29.7......2...4.7.......1..6..8......", "749813265831526947562794138315462879684975312927138654256349781473281596198657423"),
]


def as_string(assignment):
    return "".join(str(assignment[(i // 9, i % 9)]) for i in range(81))


# --- Part 1 --------------------------------------------------------------------


def test_revise_and_ac3():
    csp = S.CSP({"x": {1, 2, 3}, "y": {1, 2, 3}}, {"x": {"y"}, "y": {"x"}}, lambda a, va, b, vb: va < vb if a == "x" else va > vb)
    d = {k: set(v) for k, v in csp.domains.items()}
    assert S.revise(csp, d, "x", "y") and d["x"] == {1, 2}
    assert not S.revise(csp, d, "x", "y")
    d = {k: set(v) for k, v in csp.domains.items()}
    assert S.ac3(csp, d) and d == {"x": {1, 2}, "y": {2, 3}}


def test_ac3_on_sudoku():
    csp = S.sudoku_csp(PUZZLES[0][0])
    assert len(csp.neighbors[(4, 4)]) == 20
    d = {k: set(v) for k, v in csp.domains.items()}
    assert S.ac3(csp, d)
    assert all(len(v) == 1 for v in d.values())  # this easy puzzle falls to arc consistency alone
    assert "".join(str(next(iter(d[(i // 9, i % 9)]))) for i in range(81)) == PUZZLES[0][1]
    hard = S.sudoku_csp(PUZZLES[2][0])
    d = {k: set(v) for k, v in hard.domains.items()}
    assert S.ac3(hard, d)
    assert sum(len(v) == 1 for v in d.values()) < 81  # a harder one does not
    bad = "11" + "." * 79
    d = {k: set(v) for k, v in S.sudoku_csp(bad).domains.items()}
    assert not S.ac3(S.sudoku_csp(bad), d)


@pytest.mark.parametrize("k", range(4))
def test_backtracking_solves_sudoku(k):
    grid, solution = PUZZLES[k]
    for inference in ("fc", "mac"):
        stats = {}
        assert as_string(S.backtrack(S.sudoku_csp(grid), True, inference, stats)) == solution
        assert stats["nodes"] < 1000


def test_heuristics_matter():
    csp = S.sudoku_csp(PUZZLES[3][0])
    static, mrv, mac = {}, {}, {}
    S.backtrack(csp, False, "fc", static)
    S.backtrack(csp, True, "fc", mrv)
    S.backtrack(csp, True, "mac", mac)
    assert static["nodes"] > 50 * mrv["nodes"] and mac["nodes"] <= mrv["nodes"]
    with pytest.raises(S.SearchLimit):  # without inference, clues are only checked once reached
        S.backtrack(S.sudoku_csp(PUZZLES[0][0]), False, "none", max_nodes=50_000)


def test_queens():
    for inference, mrv in (("none", False), ("fc", False), ("fc", True), ("mac", True)):
        stats = {}
        sol = S.backtrack(S.queens_csp(12), mrv, inference, stats)
        cols = [sol[r] for r in range(12)]
        assert len(set(cols)) == 12 and all(abs(cols[i] - cols[j]) != j - i for i in range(12) for j in range(i + 1, 12))
    assert S.backtrack(S.queens_csp(3)) is None


# --- Part 2 --------------------------------------------------------------------


def brute_force_sat(clauses, n):
    for bits in itertools.product([False, True], repeat=n):
        if S.check_model(clauses, [False, *bits]):
            return True
    return False


def test_check_model_and_luby():
    assert S.check_model([[1, -2], [2, 3]], [False, True, True, False])
    assert not S.check_model([[1, -2], [2, 3]], [False, False, True, False])
    assert [S.luby(i) for i in range(1, 16)] == [1, 1, 2, 1, 1, 2, 4, 1, 1, 2, 1, 1, 2, 4, 8]


def test_solvers_agree_with_brute_force():
    rng = np.random.default_rng(0)
    for _ in range(40):
        clauses = S.random_3sat(10, 43, rng)
        truth = brute_force_sat(clauses, 10)
        for solver in (S.dpll, S.cdcl):
            model = solver(clauses, 10)
            assert (model is not None) == truth
            if model is not None:
                assert len(model) == 11 and S.check_model(clauses, model)


def test_edge_cases():
    for solver in (S.dpll, S.cdcl):
        assert solver([[1], [-1]], 1) is None
        assert solver([[1, -1]], 1) is not None
        assert solver([[1, 2], [-1, 2], [1, -2], [-1, -2]], 2) is None
        m = solver([[1], [-1, 2], [-2, 3], [-3, -4]], 4)
        assert m[1:] == [True, True, True, False]


def test_cdcl_learns():
    rng = np.random.default_rng(1)
    conflicts, decisions = [], []
    for _ in range(8):
        clauses = S.random_3sat(80, 341, rng)  # at the satisfiability threshold
        st_d, st_c = {}, {}
        m_d, m_c = S.dpll(clauses, 80, st_d), S.cdcl(clauses, 80, st_c)
        assert (m_d is None) == (m_c is None)
        if m_c is not None:
            assert S.check_model(clauses, m_c)
        conflicts.append(st_c["conflicts"])
        decisions.append(st_d["decisions"])
    assert np.median(conflicts) < 0.5 * np.median(decisions)


# --- Part 3 --------------------------------------------------------------------


def test_pigeonhole():
    php = S.pigeonhole(3)
    assert len(php) == 4 + 3 * 6 and php[0] == [1, 2, 3]
    for k in (4, 5, 6):
        assert S.dpll(S.pigeonhole(k), k * (k + 1)) is None
        assert S.cdcl(S.pigeonhole(k), k * (k + 1)) is None


def test_exactly_one():
    cl = S.exactly_one([1, 2, 3, 4])
    assert cl[0] == [1, 2, 3, 4] and len(cl) == 1 + 6
    for bits in itertools.product([False, True], repeat=4):
        assert S.check_model(cl, [False, *bits]) == (sum(bits) == 1)


@pytest.mark.parametrize("k", range(4))
def test_sudoku_by_sat(k):
    grid, solution = PUZZLES[k]
    clauses, n = S.sudoku_cnf(grid)
    assert n == 729
    model = S.cdcl(clauses, n)
    assert S.decode_sudoku(model) == solution
