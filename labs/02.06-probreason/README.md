# Lab 02.06: probabilistic reasoning

**Part 1** is about Bayesian networks.
You will write the three factor operations (product, marginalization, conditioning) and build exact inference by variable elimination on them.
You will check it against the brute-force joint, and watch "explaining away" happen.
Then you will measure how much the elimination order matters, implement d-separation, and compare rejection sampling with likelihood weighting.

**Part 2** covers hidden Markov models: the scaled forward and backward algorithms, smoothing, Viterbi decoding, and Baum-Welch.
On the "occasionally dishonest casino", you will see smoothing beat filtering, and EM recover which die is loaded from nothing but the rolls.

**Part 3** tracks a moving object from noisy position readings, first with a Kalman filter and then with a bootstrap particle filter.
You will check that the particle filter converges to the exact Kalman answer as the number of particles grows.

Read lesson 02.06 first.

## Running the tests

```sh
uv run pytest workspace/labs/02.06-probreason
```

The suite takes a few seconds.

## Hints

- `_expand` (given) does the broadcasting for `multiply`: transpose and reshape each table so that both line up with the result's variable list, then multiply.
- In `reduce`, index the table with the evidence value on evidence axes and `slice(None)` elsewhere.
- In `forward`, normalize at every step and keep the normalizers: unnormalized forward messages underflow to zero after a few hundred steps.
- In `viterbi`, work with log probabilities; `np.log(0)` is `-inf`, which is fine (silence the warning with `np.errstate`).
- In `baum_welch`, build `xi` with broadcasting as an array of shape (T - 1, K, K); the expected emission counts are `gamma.T @ onehot(obs)`.
- In `particle_filter`, subtract the largest log weight before exponentiating, or every weight can underflow to zero.

## Stretch goals

- Implement Gibbs sampling for the sprinkler network and compare its convergence with likelihood weighting.
- Implement the min-fill heuristic for choosing an elimination order, and run it on the ladder network.
- Add a nonlinear observation (range and bearing to a beacon) and compare the particle filter with an extended Kalman filter.
