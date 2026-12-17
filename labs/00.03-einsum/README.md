# Lab 00.03: build einsum and rearrange yourself

You will implement `einsum` three times, each teaching something different, and then a small version of `einops.rearrange`.

**Part 1** parses einsum specs (including implicit mode) and implements einsum straight from its definition with loops.
This slow version is your reference: it is obviously correct.

**Part 2** builds two fast versions.
`einsum` aligns every operand to a common list of indices, multiplies them with broadcasting, and sums; repeated indices within an operand (as in a trace, `"ii->"`) become diagonals, which you build as zero-copy views with a stride trick from lesson 00.02.
`contract_pair` handles the two-operand case the way real libraries do: it sorts every index into batch, contracted, and free groups, and turns the whole contraction into one batched matrix multiplication.

**Part 3** implements `rearrange`, the einops operation for splitting, merging, and reordering axes with a readable pattern such as `"b c (h p) (w q) -> b (h w) (p q c)"`.

You may not use `np.einsum`, `np.tensordot`, or einops in your code; the tests check.
The tests do use them to check your answers.
Read lesson 00.03 first.

## Running the tests

```sh
uv run pytest workspace/labs/00.03-einsum
```

`-x` stops at the first failure, and `-k rearrange` runs only the tests with "rearrange" in their names.

## Hints

- Write `parse` and `index_sizes` first: every other function uses them.
- In `einsum_loops`, loop over `itertools.product` of the ranges of all distinct letters, and build each operand's index tuple from a dictionary mapping letters to values.
- `take_diagonal`: moving one step along the diagonal moves one step along **both** axes, so what is its stride?
- In `einsum`, after `take_diagonal` removes a repeated letter, remove it from that operand's term too, then repeat until no letter repeats.
- To insert size-1 axes, reshape after transposing: a reshape that only adds axes of size 1 never needs to copy.
- In `contract_pair`, write the four letter groups out by hand for `"bij,bjk->bik"` and for `"bhqd,bhkd->bhqk"` before writing code.
  When a group is empty, its size is the empty product, 1.
- In `rearrange`, a C-order reshape splits an axis of size $h \cdot w$ into `(h, w)` with `h` as the outer index, which is exactly what the group `(h w)` means.

## Stretch goals

- Support `...` (ellipsis) in einsum specs, which stands for "all remaining axes, broadcast between operands", as in `"...ij,...jk->...ik"`.
- Write `einsum_chain(spec, *operands)` for three or more operands that contracts them pairwise with `contract_pair`, choosing at each step the pair whose contraction costs the fewest multiplications (a greedy contraction order).
  Compare its speed to `np.einsum(..., optimize=False)` on `"ij,jk,k->i"` with $n = 400$.
- Add einops-style `reduce(x, "b c h w -> b c", "mean")` on top of your rearrange.
