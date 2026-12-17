"""Reference solution for lab 00.06."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.stats
import torch

# ---------------------------------------------------------------------------
# Part 1: seeds and configs
# ---------------------------------------------------------------------------


def seed_everything(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    return np.random.default_rng(seed)


@dataclass(frozen=True)
class Config:
    """Hyperparameters for one run. (Given.)"""

    name: str = "spirals"
    seed: int = 0
    lr: float = 1e-2
    hidden: int = 32
    steps: int = 800
    dropout: bool = False


def parse_overrides(cfg: Config, args: list[str]) -> Config:
    fields = {f.name: f for f in dataclasses.fields(cfg)}
    changes = {}
    for arg in args:
        key, sep, raw = arg.partition("=")
        if not sep or key not in fields:
            raise ValueError(f"bad override {arg!r}; expected key=value with key in {sorted(fields)}")
        kind = type(getattr(cfg, key))
        if kind is bool:
            if raw.lower() not in ("true", "false"):
                raise ValueError(f"{key} must be true or false, got {raw!r}")
            changes[key] = raw.lower() == "true"
        else:
            changes[key] = kind(raw)  # int("1.5") and float("abc") raise ValueError
    return dataclasses.replace(cfg, **changes)


def config_hash(cfg: Config) -> str:
    text = json.dumps(dataclasses.asdict(cfg), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:8]


# ---------------------------------------------------------------------------
# Part 2: logging runs
# ---------------------------------------------------------------------------


def git_state(cwd: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {"commit": None, "dirty": None}


class RunLogger:
    def __init__(self, root: Path, cfg: Config):
        self.dir = Path(root) / f"{cfg.name}-{config_hash(cfg)}"
        self.dir.mkdir(parents=True, exist_ok=False)
        (self.dir / "config.json").write_text(json.dumps(dataclasses.asdict(cfg), indent=2, sort_keys=True))
        (self.dir / "meta.json").write_text(json.dumps(git_state(Path.cwd()), indent=2))
        self._file = open(self.dir / "metrics.jsonl", "a", encoding="utf-8")

    def log(self, step: int, **metrics: float) -> None:
        record = {"step": step, **{k: float(v) for k, v in metrics.items()}}
        self._file.write(json.dumps(record) + "\n")
        self._file.flush()

    def close(self) -> None:
        self._file.close()


def read_metrics(run_dir: Path) -> list[dict]:
    lines = (Path(run_dir) / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# ---------------------------------------------------------------------------
# Part 3: statistics for comparing runs
# ---------------------------------------------------------------------------


def mean_ci(xs, conf: float = 0.95) -> tuple[float, float, float]:
    xs = np.asarray(xs, dtype=np.float64)
    n = len(xs)
    if n < 2:
        raise ValueError("need at least two values")
    mean = xs.mean()
    sem = xs.std(ddof=1) / np.sqrt(n)
    half = scipy.stats.t.ppf((1 + conf) / 2, df=n - 1) * sem
    return float(mean), float(mean - half), float(mean + half)


def bootstrap_ci(xs, stat=np.mean, n_boot: int = 10_000, conf: float = 0.95, seed: int = 0) -> tuple[float, float]:
    xs = np.asarray(xs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = xs[rng.integers(0, len(xs), size=(n_boot, len(xs)))]
    stats = np.apply_along_axis(stat, 1, samples) if stat is not np.mean else samples.mean(axis=1)
    alpha = (1 - conf) / 2
    return float(np.quantile(stats, alpha)), float(np.quantile(stats, 1 - alpha))


def iqm(xs) -> float:
    xs = np.sort(np.asarray(xs, dtype=np.float64))
    n = len(xs)
    cut = n // 4
    return float(xs[cut : n - cut].mean())


def prob_improvement(a, b) -> float:
    a = np.asarray(a, dtype=np.float64)[:, None]
    b = np.asarray(b, dtype=np.float64)[None, :]
    return float(np.mean(a > b) + 0.5 * np.mean(a == b))
