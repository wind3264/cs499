# Lab 01.06: information theory

**Part 1** implements the basic quantities: entropy, cross-entropy, KL and Jensen-Shannon divergences, and mutual information.
It also implements the three per-sample KL estimators used to penalize a policy for drifting from a reference model in RLHF (Unit 14), and the one-dimensional Wasserstein distance.

**Part 2** demonstrates that compression is prediction.
You will build an adaptive byte-level context model with about 30 lines of code, measure its ideal code length on English text, and then build a real arithmetic coder that turns its predictions into a compressed file within about 2% of that ideal.
The result beats `zlib` on the same text.

Read lesson 01.06 first.

## Running the tests

```sh
uv run pytest workspace/labs/01.06-information
```

## Hints

- Mask out zero probabilities before taking logarithms; `p * np.log(p)` at `p = 0` gives `nan`.
- For `BackoffModel.probs`, walk from the shortest context to the longest. Each level mixes its own counts with the previous level's distribution, so a context seen many times trusts its counts, while a new one leans on shorter contexts.
- In `arithmetic_encode`, the interval is `[low, high]` with 32-bit integers. For byte `b` with cumulative frequencies `cum`, the new interval is `high = low + span * cum[b + 1] // TOTAL - 1` and `low = low + span * cum[b] // TOTAL`, with `span = high - low + 1` computed first.
- Renormalization has three cases: the interval is in the lower half (emit 0), in the upper half (emit 1, subtract `HALF`), or in the middle half (record a pending bit, subtract `QUARTER`). After each case, double `low` and set `high = 2 * high + 1`. A pending bit is emitted as the opposite of the next real bit.
- The decoder mirrors the encoder exactly. It reads the first 32 bits into `value`, finds the byte whose sub-interval contains `value` (`np.searchsorted` on `cum`), and applies the same interval updates, shifting a new bit into `value` whenever it doubles.
- Debug the coder with `max_order = 0` on short inputs before trying text.

## Stretch goals

- Plot bits per byte against `max_order` and `beta` on 100 KB of the text, and compare with `zlib`, `bz2`, and `lzma`.
- Replace the fixed `beta` with a per-context escape estimate, as in the PPM family of compressors.
- Train the bigram or small MLP language model from Unit 4 on the same text, and compute its bits per byte on held-out text. How does a learned model compare with counting?
