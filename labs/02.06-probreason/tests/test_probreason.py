import itertools

import numpy as np
import pytest

import probreason as R


def sprinkler():
    # Cloudy -> Sprinkler, Cloudy -> Rain, (Sprinkler, Rain) -> WetGrass
    return R.BayesNet({
        "C": ([], np.array([0.5, 0.5])),
        "S": (["C"], np.array([[0.5, 0.5], [0.9, 0.1]])),
        "R": (["C"], np.array([[0.8, 0.2], [0.2, 0.8]])),
        "W": (["S", "R"], np.array([[[1.0, 0.0], [0.1, 0.9]], [[0.1, 0.9], [0.01, 0.99]]])),
    })


# --- Part 1 --------------------------------------------------------------------


def test_factor_ops():
    f = R.Factor(("A", "B"), np.array([[1.0, 2.0], [3.0, 4.0]]))
    g = R.Factor(("B", "C"), np.array([[1.0, 10.0], [100.0, 1000.0]]))
    h = R.multiply(f, g)
    assert h.vars == ("A", "B", "C") and h.table.shape == (2, 2, 2)
    assert h.table[1, 1, 0] == 4.0 * 100.0
    s = R.sum_out(h, "B")
    assert s.vars == ("A", "C") and np.isclose(s.table[0, 1], 1 * 10 + 2 * 1000)
    r = R.reduce(h, {"B": 0, "Z": 1})
    assert r.vars == ("A", "C") and np.allclose(r.table, h.table[:, 0, :])


def test_variable_elimination_matches_joint():
    net = sprinkler()
    for q, ev in [("R", {"W": 1}), ("C", {"W": 1}), ("S", {"W": 1, "R": 1}), ("W", {}), ("C", {"S": 0, "W": 1})]:
        assert np.allclose(R.variable_elimination(net, q, ev), R.joint_query(net, q, ev))


def test_explaining_away():
    net = sprinkler()
    p_s = R.variable_elimination(net, "S", {"W": 1})[1]
    p_s_given_rain = R.variable_elimination(net, "S", {"W": 1, "R": 1})[1]
    assert np.isclose(p_s, 0.4297636, atol=1e-6) and np.isclose(p_s_given_rain, 0.1944990, atol=1e-6)


def ladder(L=12, seed=0):
    rng = np.random.default_rng(seed)
    nodes = {}
    for i in range(L):
        for r in (0, 1):
            ps = ([f"x{r}_{i-1}"] if i > 0 else []) + ([f"x0_{i}"] if r == 1 else [])
            nodes[f"x{r}_{i}"] = (ps, rng.dirichlet([1, 1], size=tuple([2] * len(ps))))
    return R.BayesNet(nodes), L


def test_elimination_order_matters():
    net, L = ladder()
    good, bad = {}, {}
    a = R.variable_elimination(net, "x1_11", {"x0_0": 1}, stats=good)
    order = [f"x0_{i}" for i in range(L)] + [f"x1_{i}" for i in range(L)]
    b = R.variable_elimination(net, "x1_11", {"x0_0": 1}, order=order, stats=bad)
    assert np.allclose(a, b)
    assert good["max_factor"] <= 8 and bad["max_factor"] >= 1000


def test_d_separation():
    net = sprinkler()
    assert R.d_separated(net, "S", "R", ["C"])  # common cause blocked
    assert not R.d_separated(net, "S", "R", [])  # common cause open
    assert not R.d_separated(net, "S", "R", ["C", "W"])  # collider activated
    assert R.d_separated(net, "C", "W", ["S", "R"])  # both chains blocked
    assert not R.d_separated(net, "C", "W", ["S"])
    # A collider activated by a descendant: A -> C <- B, C -> D.
    p = np.array([0.5, 0.5])
    t = np.full((2, 2), 0.5)
    t2 = np.full((2, 2, 2), 0.5)
    v = R.BayesNet({"A": ([], p), "B": ([], p), "C": (["A", "B"], t2), "D": (["C"], t)})
    assert R.d_separated(v, "A", "B", [])
    assert not R.d_separated(v, "A", "B", ["D"])


def test_sampling():
    net = sprinkler()
    exact = R.variable_elimination(net, "S", {"W": 1})
    rng = np.random.default_rng(0)
    est, kept = R.rejection_sampling(net, "S", {"W": 1}, 5000, rng)
    assert abs(kept - 5000 * 0.6471) < 150 and np.allclose(est, exact, atol=0.03)
    est, ess = R.likelihood_weighting(net, "S", {"W": 1}, 5000, rng)
    assert np.allclose(est, exact, atol=0.03) and 2000 < ess < 5000


def test_rare_evidence():
    net = R.BayesNet({"A": ([], np.array([0.99, 0.01])), "B": (["A"], np.array([[0.999, 0.001], [0.2, 0.8]]))})
    rng = np.random.default_rng(1)
    _, kept = R.rejection_sampling(net, "A", {"B": 1}, 20000, rng)
    assert kept < 300  # P(B = 1) is about 0.009: almost every sample is wasted


# --- Part 2 --------------------------------------------------------------------

PI = np.array([0.6, 0.4])
A = np.array([[0.7, 0.3], [0.2, 0.8]])
B = np.array([[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]])
OBS = np.array([0, 2, 1, 2, 2, 0])


def brute_paths():
    out = {}
    for xs in itertools.product(range(2), repeat=len(OBS)):
        p = PI[xs[0]] * B[xs[0], OBS[0]]
        for t in range(1, len(OBS)):
            p *= A[xs[t - 1], xs[t]] * B[xs[t], OBS[t]]
        out[xs] = p
    return out


def test_forward_and_smoothing():
    paths = brute_paths()
    total = sum(paths.values())
    alpha, c = R.forward(PI, A, B, OBS)
    assert np.isclose(np.log(c).sum(), np.log(total))
    assert np.allclose(alpha.sum(axis=1), 1)
    gamma = R.smooth(PI, A, B, OBS)
    for t in range(len(OBS)):
        p1 = sum(p for xs, p in paths.items() if xs[t] == 1) / total
        assert np.isclose(gamma[t, 1], p1)
    # The filtered marginal at the last step equals the smoothed one.
    assert np.allclose(alpha[-1], gamma[-1])


def test_viterbi():
    paths = brute_paths()
    best = max(paths, key=paths.get)
    assert tuple(R.viterbi(PI, A, B, OBS)) == best


def test_casino():
    pi = np.array([0.5, 0.5])
    a = np.array([[0.95, 0.05], [0.1, 0.9]])
    b = np.array([[1 / 6] * 6, [0.1] * 5 + [0.5]])
    states, obs = R.sample_hmm(pi, a, b, 3000, np.random.default_rng(0))
    alpha, c = R.forward(pi, a, b, obs)
    assert np.isfinite(np.log(c).sum())  # no underflow over 3000 steps
    filt = np.mean(alpha.argmax(1) == states)
    sm = np.mean(R.smooth(pi, a, b, obs).argmax(1) == states)
    vit = np.mean(R.viterbi(pi, a, b, obs) == states)
    assert sm > filt and sm > 0.75 and vit > 0.7


def test_baum_welch():
    pi = np.array([0.5, 0.5])
    a = np.array([[0.95, 0.05], [0.1, 0.9]])
    b = np.array([[1 / 6] * 6, [0.1] * 5 + [0.5]])
    _, obs = R.sample_hmm(pi, a, b, 4000, np.random.default_rng(2))
    rng = np.random.default_rng(3)
    pi0, A0, B0 = np.array([0.5, 0.5]), np.array([[0.8, 0.2], [0.2, 0.8]]), rng.dirichlet(np.ones(6), size=2)
    B0_copy = B0.copy()
    p1, A1, B1, hist = R.baum_welch(obs, pi0, A0, B0, 60)
    assert np.array_equal(B0, B0_copy)
    assert np.all(np.diff(hist) > -1e-6)  # EM never decreases the likelihood
    assert hist[-1] > hist[0] + 50
    assert np.allclose(A1.sum(1), 1) and np.allclose(B1.sum(1), 1) and np.isclose(p1.sum(), 1)
    loaded = int(np.argmax(B1[:, 5]))
    assert B1[loaded, 5] > 0.35


# --- Part 3 --------------------------------------------------------------------

F = np.array([[1.0, 1.0], [0.0, 1.0]])
H = np.array([[1.0, 0.0]])
Q = np.diag([0.01, 0.01])
RM = np.array([[4.0]])


def test_kalman_scalar_step():
    m, P = R.kalman_filter(np.array([[3.0]]), np.eye(1), np.eye(1), np.eye(1) * 1.0, np.eye(1) * 2.0, np.zeros(1), np.eye(1) * 3.0)
    # Predicted variance 4, measurement variance 2: gain 2/3.
    assert np.isclose(m[0, 0], 2.0) and np.isclose(P[0, 0, 0], 4.0 / 3.0)


def test_kalman_tracking():
    xs, zs = R.simulate_lgssm(F, H, Q, RM, [0.0, 0.5], 200, np.random.default_rng(0))
    means, covs = R.kalman_filter(zs, F, H, Q, RM, np.zeros(2), np.eye(2) * 10)
    raw = np.sqrt(np.mean((zs[:, 0] - xs[:, 0]) ** 2))
    kf = np.sqrt(np.mean((means[:, 0] - xs[:, 0]) ** 2))
    assert kf < 0.65 * raw
    assert np.all(np.linalg.eigvalsh(covs[-1]) > 0)


def test_systematic_resample():
    rng = np.random.default_rng(0)
    assert np.all(R.systematic_resample(np.array([0.0, 1.0, 0.0]), rng) == 1)
    w = np.array([0.1, 0.2, 0.3, 0.4])
    idx = R.systematic_resample(np.repeat(w, 25) / 25, rng)
    counts = np.bincount(idx // 25, minlength=4)
    assert np.all(np.abs(counts - 100 * w) <= 1)  # systematic resampling is almost deterministic


def test_particle_filter_matches_kalman():
    xs, zs = R.simulate_lgssm(F, H, Q, RM, [0.0, 0.5], 200, np.random.default_rng(0))
    km, _ = R.kalman_filter(zs, F, H, Q, RM, np.zeros(2), np.eye(2) * 10)
    pm, ess = R.particle_filter(zs, F, H, Q, RM, np.zeros(2), np.eye(2) * 10, 3000, np.random.default_rng(1))
    assert np.sqrt(np.mean((pm[:, 0] - km[:, 0]) ** 2)) < 0.2
    assert np.all(ess <= 3000 + 1e-6) and ess.mean() > 1000
