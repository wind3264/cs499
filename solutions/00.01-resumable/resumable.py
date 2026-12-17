"""Lab 00.01: a training job that survives being killed.

Free GPU notebooks (Colab, Kaggle) end sessions without warning. A job that can
resume from its last checkpoint, and produce exactly the same result as if it had
never been interrupted, turns those interruptions into minor annoyances.

Fill in every function marked TODO. The tests in tests/ are the spec.
Run them with:  uv run pytest workspace/labs/00.01-resumable
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

CKPT_PREFIX = "step_"
CKPT_SUFFIX = ".pkl"


# ---------------------------------------------------------------------------
# Part 1: atomic writes
# ---------------------------------------------------------------------------


def atomic_save(obj: object, path: Path) -> None:
    """Pickle `obj` to `path` so that `path` is never left half-written.

    If the process dies at any moment during this call, then afterwards `path`
    either does not exist, or holds its previous complete contents, or holds
    the new complete contents. Never a partial file.

    Recipe: write to a temporary file in the SAME directory (name it
    `path.name + ".tmp"`) using `pickle.dump(obj, f)`, flush and fsync it, then
    `os.replace` it onto `path`.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Part 2: checkpoint files
# ---------------------------------------------------------------------------


def checkpoint_path(ckpt_dir: Path, step: int) -> Path:
    """The file name for the checkpoint taken after `step` steps, e.g. step_00000030.pkl."""
    return Path(ckpt_dir) / f"{CKPT_PREFIX}{step:08d}{CKPT_SUFFIX}"


def save_checkpoint(ckpt_dir: Path, step: int, state: dict, keep_last: int = 3) -> Path:
    """Atomically save `state` as the checkpoint for `step`, then delete old checkpoints.

    Creates `ckpt_dir` if needed. After saving, only the `keep_last` most recent
    checkpoints (by step) remain; older ones are deleted. Returns the new file's path.
    """
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(ckpt_dir, step)
    atomic_save(state, path)
    for old in sorted(_checkpoints(ckpt_dir))[:-keep_last]:
        old[1].unlink()
    return path


def _checkpoints(ckpt_dir: Path) -> list[tuple[int, Path]]:
    """(step, path) for every complete checkpoint file in ckpt_dir."""
    found = []
    for p in ckpt_dir.glob(f"{CKPT_PREFIX}*{CKPT_SUFFIX}"):
        digits = p.name[len(CKPT_PREFIX) : -len(CKPT_SUFFIX)]
        if digits.isdigit():
            found.append((int(digits), p))
    return found


def latest_checkpoint(ckpt_dir: Path) -> Path | None:
    """The complete checkpoint with the highest step in `ckpt_dir`, or None.

    Ignores leftover temporary files and anything that is not a checkpoint.
    Returns None if the directory does not exist or has no checkpoints.
    """
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.is_dir():
        return None
    found = _checkpoints(ckpt_dir)
    return max(found)[1] if found else None


# ---------------------------------------------------------------------------
# Part 3: a resumable training loop
# ---------------------------------------------------------------------------
# The "model" is linear regression trained with minibatch SGD on synthetic data,
# small enough to run in milliseconds but with the same moving parts as a real job:
# parameters, a step counter, a random number generator, and a metrics history.
# These helpers are complete; you do not need to change them.


def make_dataset(seed: int, n: int = 512, d: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """A fixed synthetic dataset: y = X @ w_true + noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w_true = rng.normal(size=d)
    y = X @ w_true + 0.1 * rng.normal(size=n)
    return X, y


def sgd_step(w: np.ndarray, X: np.ndarray, y: np.ndarray, rng: np.random.Generator, batch_size: int, lr: float) -> tuple[np.ndarray, float]:
    """One minibatch SGD step on mean squared error. Returns (new_w, batch_loss).

    Note that it draws the minibatch indices from `rng`, so the result depends on
    the generator's internal state, not just on `w`.
    """
    idx = rng.integers(0, len(X), size=batch_size)
    Xb, yb = X[idx], y[idx]
    err = Xb @ w - yb
    loss = float(np.mean(err**2))
    grad = 2.0 * Xb.T @ err / batch_size
    return w - lr * grad, loss


def train(config: dict, ckpt_dir: Path, stop_after: int | None = None) -> dict:
    """Train for config["steps"] SGD steps, checkpointing every config["ckpt_every"] steps.

    config keys: "seed", "steps", "ckpt_every", "batch_size", "lr".

    - If `ckpt_dir` has a checkpoint, resume from the latest one instead of starting over.
    - `stop_after` simulates the session being killed: if it is not None, return
      after executing that many steps in THIS call (without saving anything extra).
    - Returns the training state: {"step": int, "w": ndarray, "losses": list[float], ...}.

    The key requirement: training straight through, and training with any number of
    interruptions and resumes, must give bit-for-bit identical "w" and "losses".
    Think carefully about everything the next step depends on.

    Start from: X, y = make_dataset(config["seed"]); w = zeros; the SGD generator is
    np.random.default_rng(config["seed"] + 1).
    """
    X, y = make_dataset(config["seed"])
    rng = np.random.default_rng(config["seed"] + 1)
    latest = latest_checkpoint(ckpt_dir)
    if latest is None:
        state = {"step": 0, "w": np.zeros(X.shape[1]), "losses": []}
    else:
        with open(latest, "rb") as f:
            state = pickle.load(f)
        # The minibatch sampler's position is part of the state, just like w.
        rng.bit_generator.state = state["rng"]

    executed = 0
    while state["step"] < config["steps"]:
        if stop_after is not None and executed == stop_after:
            return state
        w, loss = sgd_step(state["w"], X, y, rng, config["batch_size"], config["lr"])
        state = {"step": state["step"] + 1, "w": w, "losses": state["losses"] + [loss]}
        executed += 1
        if state["step"] % config["ckpt_every"] == 0 or state["step"] == config["steps"]:
            save_checkpoint(ckpt_dir, state["step"], {**state, "rng": rng.bit_generator.state})
    return state
