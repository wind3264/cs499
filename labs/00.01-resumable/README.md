# Lab 00.01: A training job that survives being killed

Free GPU sessions on Colab and Kaggle end without warning: idle timeouts, the 12-hour cap, or a lost connection.
In this lab you make a training loop that checkpoints itself and, after any number of interruptions, finishes with **exactly** the same result as a run that was never interrupted.
Every training script in the rest of the course will use this pattern.

Read lesson 00.01 first; the section "Surviving preemption" explains the ideas.

## What to build

Everything is in `resumable.py`.

1. `atomic_save(obj, path)`: write a pickle so the file is never left half-written, even if the process dies mid-write.
2. `save_checkpoint(ckpt_dir, step, state, keep_last)` and `latest_checkpoint(ckpt_dir)`: numbered checkpoint files, keeping only the most recent few, and finding the newest complete one.
3. `train(config, ckpt_dir, stop_after)`: SGD on a small linear regression problem that resumes from the latest checkpoint and is bit-for-bit reproducible across interruptions.

The data generator and SGD step are written for you.

## Running the tests

```sh
uv run pytest workspace/labs/00.01-resumable
```

Work through the parts in order; the tests are grouped the same way.
Add `-x` to stop at the first failure, and `-k resume` to run only tests whose names contain "resume".

## Hints

- `os.replace(src, dst)` renames a file, replacing `dst` if it exists.
  On Linux and macOS the rename is atomic (POSIX requires it) when both paths are on the same filesystem.
  On Windows with NTFS it behaves atomically in practice for files on the same drive, though Windows does not formally promise it.
- A NumPy `Generator`'s full internal state is `rng.bit_generator.state` (a dict), and you can assign to it to restore the state.
- If resumed runs come out *almost* identical but not exactly, ask yourself what else the next step depends on besides `w`.

## Stretch goals

- Make `latest_checkpoint` robust to a checkpoint file that exists but is corrupt (for example, truncated by a full disk): fall back to the previous one.
- Real training jobs on Colab save checkpoints to Google Drive, which is a network filesystem.
  Find out whether `os.replace` is still atomic there, and what you would do if it is not.
- Add a wall-clock budget: stop cleanly and checkpoint when the session is about to hit its time limit.
