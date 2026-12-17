import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.stats
import torch

import harness as H

# --- Part 1 --------------------------------------------------------------------


def draws():
    return random.random(), float(np.random.rand()), float(torch.rand(1))


def test_seed_everything():
    g1 = H.seed_everything(123)
    a = draws() + (float(g1.random()),)
    g2 = H.seed_everything(123)
    b = draws() + (float(g2.random()),)
    assert a == b
    H.seed_everything(124)
    assert draws() != a[:3]


def test_parse_overrides_types():
    cfg = H.parse_overrides(H.Config(), ["lr=0.003", "hidden=64", "dropout=TRUE", "name=big"])
    assert cfg == H.Config(lr=0.003, hidden=64, dropout=True, name="big")
    assert isinstance(cfg.hidden, int) and isinstance(cfg.lr, float)
    assert H.parse_overrides(cfg, ["dropout=false"]).dropout is False
    assert H.parse_overrides(H.Config(), []) == H.Config()


@pytest.mark.parametrize("arg", ["lr", "learning_rate=0.1", "steps=1.5", "lr=fast", "dropout=yes"])
def test_parse_overrides_errors(arg):
    with pytest.raises(ValueError):
        H.parse_overrides(H.Config(), [arg])


def test_config_hash_stable_and_sensitive():
    h = H.config_hash(H.Config())
    assert len(h) == 8 and int(h, 16) >= 0
    assert H.config_hash(H.Config()) == h
    for change in ({"seed": 1}, {"lr": 0.0100001}, {"dropout": True}, {"name": "x"}):
        assert H.config_hash(H.Config(**change)) != h, change


def test_config_hash_same_in_a_fresh_process():
    code = "import harness; print(harness.config_hash(harness.Config()))"
    lab_dir = Path(H.__file__).parent
    out = subprocess.run([sys.executable, "-c", code], cwd=lab_dir, capture_output=True, text=True, check=True)
    assert out.stdout.strip() == H.config_hash(H.Config())


# --- Part 2 --------------------------------------------------------------------


def test_git_state_outside_repo(tmp_path):
    assert H.git_state(tmp_path) == {"commit": None, "dirty": None}


def test_git_state_inside_repo(tmp_path):
    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "f.txt").write_text("a")
    git("add", "f.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x")
    state = H.git_state(tmp_path)
    assert len(state["commit"]) == 40 and state["dirty"] is False
    (tmp_path / "f.txt").write_text("b")
    assert H.git_state(tmp_path)["dirty"] is True


def test_run_logger(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cfg = H.Config(seed=3)
    logger = H.RunLogger(tmp_path / "runs", cfg)
    run_dir = tmp_path / "runs" / f"spirals-{H.config_hash(cfg)}"
    assert run_dir.is_dir()
    assert json.loads((run_dir / "config.json").read_text())["seed"] == 3
    assert json.loads((run_dir / "meta.json").read_text()) == {"commit": None, "dirty": None}
    logger.log(0, loss=np.float32(2.5), acc=torch.tensor(0.25))
    # Flushed immediately: readable before close().
    assert H.read_metrics(run_dir) == [{"step": 0, "loss": 2.5, "acc": 0.25}]
    logger.log(10, loss=1.0)
    logger.close()
    rows = H.read_metrics(run_dir)
    assert [r["step"] for r in rows] == [0, 10]
    assert all(type(v) in (int, float) for r in rows for v in r.values())


def test_run_logger_refuses_to_overwrite(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    H.RunLogger(tmp_path, H.Config()).close()
    with pytest.raises(FileExistsError):
        H.RunLogger(tmp_path, H.Config())
    H.RunLogger(tmp_path, H.Config(seed=1)).close()  # a different config is fine


def test_read_metrics_skips_blank_lines(tmp_path):
    (tmp_path / "metrics.jsonl").write_text('{"step": 1, "loss": 0.5}\n\n')
    assert H.read_metrics(tmp_path) == [{"step": 1, "loss": 0.5}]


# --- Part 3 --------------------------------------------------------------------


def test_mean_ci_matches_scipy():
    xs = [0.947, 0.768, 0.653, 0.906, 0.906, 0.753, 0.897, 0.904, 0.856, 0.9]
    mean, lo, hi = H.mean_ci(xs)
    elo, ehi = scipy.stats.t.interval(0.95, df=len(xs) - 1, loc=np.mean(xs), scale=scipy.stats.sem(xs))
    assert mean == pytest.approx(np.mean(xs))
    assert (lo, hi) == pytest.approx((elo, ehi))
    _, lo90, hi90 = H.mean_ci(xs, conf=0.9)
    assert lo < lo90 < hi90 < hi


def test_mean_ci_needs_two_values():
    with pytest.raises(ValueError):
        H.mean_ci([1.0])


def test_mean_ci_coverage():
    rng = np.random.default_rng(0)
    hits = 0
    for _ in range(2000):
        _, lo, hi = H.mean_ci(rng.normal(1.0, 2.0, size=5))
        hits += lo <= 1.0 <= hi
    assert 0.93 < hits / 2000 < 0.97, "a 95% interval should contain the true mean about 95% of the time"


def test_bootstrap_ci():
    xs = np.random.default_rng(1).normal(0.0, 1.0, size=200)
    lo, hi = H.bootstrap_ci(xs, seed=5)
    assert (lo, hi) == H.bootstrap_ci(xs, seed=5), "must be reproducible for a fixed seed"
    assert lo < xs.mean() < hi
    _, tlo, thi = H.mean_ci(xs)
    assert abs((hi - lo) - (thi - tlo)) < 0.05, "for 200 normal samples it should be close to the t interval"
    mlo, mhi = H.bootstrap_ci(xs, stat=np.median, seed=5)
    assert mlo < np.median(xs) < mhi


def test_iqm():
    xs = [100.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, -50.0]
    assert H.iqm(xs) == pytest.approx(scipy.stats.trim_mean(xs, 0.25))
    assert H.iqm(xs) == pytest.approx(3.5)
    for n in (4, 5, 9, 13):
        ys = np.random.default_rng(n).normal(size=n)
        assert H.iqm(ys) == pytest.approx(scipy.stats.trim_mean(ys, 0.25))


def test_prob_improvement():
    assert H.prob_improvement([3, 4], [1, 2]) == 1.0
    assert H.prob_improvement([1, 2], [3, 4]) == 0.0
    assert H.prob_improvement([1, 2], [1, 2]) == 0.5
    assert H.prob_improvement([2, 0], [1]) == 0.5
    a, b = [0.9, 0.8, 0.7], [0.85, 0.75, 0.6]
    assert H.prob_improvement(a, b) == pytest.approx(6 / 9)
    assert H.prob_improvement(a, b) + H.prob_improvement(b, a) == pytest.approx(1.0)
