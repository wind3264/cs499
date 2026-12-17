# Lab 00.06: an experiment harness

Every later lab that trains something produces numbers you will compare.
This lab builds the small toolkit that makes those comparisons trustworthy.

**Part 1:** seed every random number generator, apply command-line overrides to a config dataclass with proper type checking, and give every configuration a stable short hash.

**Part 2:** a run logger that gives each run its own directory, records the exact config and code version (git commit and whether there were uncommitted changes), and appends metrics as JSON lines that survive a crash.

**Part 3:** the statistics for comparing methods across seeds: Student-t and bootstrap confidence intervals, the interquartile mean, and the probability of improvement.

Read lesson 00.06 first.

## Running the tests

```sh
uv run pytest workspace/labs/00.06-harness
```

The git tests create throwaway repositories in temporary directories, so they need `git` on your PATH (you have it).

## Hints

- `dataclasses.fields(cfg)` lists the fields; `type(getattr(cfg, name))` tells you what to convert to.
  `bool("false")` is `True` in Python, so handle bools yourself.
- `subprocess.run(..., capture_output=True, text=True, check=True)` raises `CalledProcessError` when git fails (for example, outside a repository).
- Open the metrics file once, in append mode, and call `flush()` after every line.
- For the bootstrap, draw all resample indices at once: `rng.integers(0, n, size=(n_boot, n))`.
- `prob_improvement` is one broadcasting comparison: `a[:, None] > b[None, :]`.

## Stretch goals

- Write `uv run python workspace/labs/00.06-harness/experiment.py lr=0.003`, a script that trains the spirals MLP from lab 00.04 (or 00.05) for seeds 0 to 9 with your `RunLogger`, then prints each configuration's mean accuracy with a 95% confidence interval and the probability that one learning rate beats another.
- Plot accuracy against training step for every seed of two configurations on one figure, then plot the mean with a shaded 95% interval. Which plot tells you more?
- Estimate how many seeds you would need for the 95% interval half-width to be below one accuracy point, given the spread you measured.
