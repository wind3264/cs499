import pickle

import numpy as np
import pytest

import resumable
from resumable import atomic_save, checkpoint_path, latest_checkpoint, save_checkpoint, train

CONFIG = {"seed": 0, "steps": 100, "ckpt_every": 10, "batch_size": 16, "lr": 0.05}


# --- Part 1: atomic_save -----------------------------------------------------


def test_atomic_save_roundtrip(tmp_path):
    path = tmp_path / "obj.pkl"
    atomic_save({"a": 1, "b": [1, 2, 3]}, path)
    with open(path, "rb") as f:
        assert pickle.load(f) == {"a": 1, "b": [1, 2, 3]}


def test_atomic_save_leaves_no_temp_file(tmp_path):
    atomic_save(123, tmp_path / "obj.pkl")
    assert [p.name for p in tmp_path.iterdir()] == ["obj.pkl"]


def test_crash_mid_write_keeps_old_contents(tmp_path, monkeypatch):
    path = tmp_path / "obj.pkl"
    atomic_save("old", path)

    def dying_dump(obj, f, *args, **kwargs):
        f.write(b"\x80\x05partial")  # some bytes hit the disk, then the process "dies"
        raise KeyboardInterrupt

    monkeypatch.setattr(resumable.pickle, "dump", dying_dump)
    with pytest.raises(KeyboardInterrupt):
        atomic_save("new", path)
    monkeypatch.undo()
    with open(path, "rb") as f:
        assert pickle.load(f) == "old"


def test_atomic_save_overwrites(tmp_path):
    path = tmp_path / "obj.pkl"
    atomic_save("old", path)
    atomic_save("new", path)
    with open(path, "rb") as f:
        assert pickle.load(f) == "new"


# --- Part 2: checkpoint files --------------------------------------------------


def test_latest_checkpoint_missing_dir(tmp_path):
    assert latest_checkpoint(tmp_path / "nope") is None


def test_latest_checkpoint_empty_dir(tmp_path):
    assert latest_checkpoint(tmp_path) is None


def test_latest_checkpoint_picks_highest_step_not_newest_file(tmp_path):
    for step in [30, 100, 20]:  # written out of order on purpose
        save_checkpoint(tmp_path, step, {"step": step}, keep_last=10)
    assert latest_checkpoint(tmp_path) == checkpoint_path(tmp_path, 100)


def test_latest_checkpoint_ignores_temp_and_junk(tmp_path):
    save_checkpoint(tmp_path, 10, {"step": 10})
    (tmp_path / "step_00000020.pkl.tmp").write_bytes(b"half a checkpoint")
    (tmp_path / "notes.txt").write_text("hello")
    (tmp_path / "step_abc.pkl").write_text("not a step number")
    assert latest_checkpoint(tmp_path) == checkpoint_path(tmp_path, 10)


def test_save_checkpoint_creates_dir_and_returns_path(tmp_path):
    ckpt_dir = tmp_path / "a" / "b"
    path = save_checkpoint(ckpt_dir, 5, {"step": 5})
    assert path == checkpoint_path(ckpt_dir, 5)
    with open(path, "rb") as f:
        assert pickle.load(f) == {"step": 5}


def test_keep_last(tmp_path):
    for step in range(10, 70, 10):
        save_checkpoint(tmp_path, step, {"step": step}, keep_last=2)
    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["step_00000050.pkl", "step_00000060.pkl"]


# --- Part 3: resumable training --------------------------------------------------


def test_training_learns(tmp_path):
    state = train(CONFIG, tmp_path)
    assert state["step"] == 100
    assert state["losses"][-1] < 0.1 * state["losses"][0]


def test_writes_checkpoints(tmp_path):
    train(CONFIG, tmp_path)
    assert latest_checkpoint(tmp_path) == checkpoint_path(tmp_path, 100)


def test_stop_after_runs_exactly_that_many_steps(tmp_path):
    state = train(CONFIG, tmp_path, stop_after=37)
    assert state["step"] == 37
    assert len(state["losses"]) == 37
    # The last checkpoint is from step 30; steps 31-37 were never saved.
    assert latest_checkpoint(tmp_path) == checkpoint_path(tmp_path, 30)


def test_finished_run_does_not_train_further(tmp_path):
    first = train(CONFIG, tmp_path)
    again = train(CONFIG, tmp_path)
    assert again["step"] == 100
    np.testing.assert_array_equal(first["w"], again["w"])


@pytest.mark.parametrize("stops", [[37], [10, 10, 10], [1, 50, 3, 99], [9, 11, 9, 11, 9, 11]])
def test_resume_is_bit_identical(tmp_path, stops):
    straight = train(CONFIG, tmp_path / "straight")

    ckpt_dir = tmp_path / "interrupted"
    for n in stops:
        train(CONFIG, ckpt_dir, stop_after=n)
    resumed = train(CONFIG, ckpt_dir)

    assert resumed["step"] == 100
    np.testing.assert_array_equal(resumed["w"], straight["w"])
    assert resumed["losses"] == straight["losses"]
