"""Lab 00.06: a small experiment harness.

Part 1: seeding every random number generator, configs with command-line overrides, and a
        stable hash that names each configuration.
Part 2: a run logger that records the config, the code version, and metrics as JSON lines.
Part 3: statistics for comparing runs across seeds: t confidence intervals, bootstrap
        intervals, the interquartile mean, and the probability of improvement.

Fill in every function marked TODO. Run the tests with:
    uv run pytest workspace/labs/00.06-harness
"""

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
    """Seed Python's `random`, NumPy's global generator, and PyTorch's generator with `seed`,
    and return a fresh np.random.default_rng(seed) for code that uses the Generator API."""
    raise NotImplementedError  # TODO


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
    """Return a copy of cfg with command-line style overrides applied, such as ["lr=0.003", "dropout=true"].

    Convert each value to the type of the field's current value (str, int, float, or bool).
    bools accept "true" or "false" in any capitalization. Raise ValueError for a malformed
    argument (no "="), an unknown key, or a value that does not convert (for example "steps=1.5").
    Config is frozen: use dataclasses.replace.
    """
    raise NotImplementedError  # TODO


def config_hash(cfg: Config) -> str:
    """An 8-character hex string that identifies a configuration.

    Equal configs must give equal hashes, on any machine and in any Python process (so do not
    use Python's built-in hash(), which is randomized per process). Any change to any field
    must change it. Hint: json.dumps(..., sort_keys=True), then hashlib.sha256.
    """
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 2: logging runs
# ---------------------------------------------------------------------------


def git_state(cwd: Path) -> dict:
    """{"commit": <HEAD commit hash>, "dirty": <True if there are uncommitted changes>} for the git
    repository containing cwd, or {"commit": None, "dirty": None} if cwd is not in a repository
    (or git is not installed). Use subprocess.run with ["git", "rev-parse", "HEAD"] and
    ["git", "status", "--porcelain"]."""
    raise NotImplementedError  # TODO


class RunLogger:
    """Records one run in its own directory: root / f"{cfg.name}-{config_hash(cfg)}".

    On creation: make the directory (raise FileExistsError if it already exists, so a run can
    never silently overwrite another), write config.json (the config as a dict) and meta.json
    (git_state of the current working directory).
    log(step, **metrics) appends one line to metrics.jsonl, a JSON object with "step" and every
    metric converted to a Python float, and flushes it immediately, so that a crash loses at
    most the line being written.
    """

    def __init__(self, root: Path, cfg: Config):
        raise NotImplementedError  # TODO

    def log(self, step: int, **metrics: float) -> None:
        raise NotImplementedError  # TODO

    def close(self) -> None:
        raise NotImplementedError  # TODO


def read_metrics(run_dir: Path) -> list[dict]:
    """Read metrics.jsonl back as a list of dicts, skipping blank lines."""
    raise NotImplementedError  # TODO


# ---------------------------------------------------------------------------
# Part 3: statistics for comparing runs
# ---------------------------------------------------------------------------


def mean_ci(xs, conf: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high): the sample mean and a Student-t confidence interval for the true mean.

    half-width = t_{(1 + conf) / 2, n - 1} * s / sqrt(n), with s the sample standard deviation
    (ddof=1). scipy.stats.t.ppf gives the t quantile. Raise ValueError if fewer than 2 values.
    """
    raise NotImplementedError  # TODO


def bootstrap_ci(xs, stat=np.mean, n_boot: int = 10_000, conf: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """A percentile bootstrap confidence interval for stat(xs).

    Draw n_boot resamples of xs (same size, with replacement) using np.random.default_rng(seed),
    compute stat on each, and return the (1 - conf) / 2 and (1 + conf) / 2 quantiles.
    """
    raise NotImplementedError  # TODO


def iqm(xs) -> float:
    """Interquartile mean: sort, drop floor(n / 4) values from each end, and average the rest."""
    raise NotImplementedError  # TODO


def prob_improvement(a, b) -> float:
    """P(A > B) for a random run A from a and a random run B from b, counting ties as one half.

    Average over all len(a) * len(b) pairs. 0.5 means "no evidence either way".
    """
    raise NotImplementedError  # TODO
