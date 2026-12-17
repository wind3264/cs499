# Lab 02.02: game-tree search with chance

**Part 1** implements minimax and alpha-beta on random game trees and confirms the Knuth-Moore theorem: with the best move always searched first, alpha-beta visits exactly $b^{\lceil d/2 \rceil} + b^{\lfloor d/2 \rfloor} - 1$ leaves instead of $b^d$.

**Part 2** solves tic-tac-toe.
You will count its full game tree (549,946 nodes) and solve it with negamax.
Then you will add Zobrist hashing and a transposition table, which cut the search to a few thousand nodes.
The table must store whether each value is exact or only a bound, a detail that is easy to get wrong; the tests reuse one table across 1,500 searches to catch it.

**Part 3** adds chance nodes: expectiminimax and Ballard's Star1 pruning, which works only because leaf values are bounded.

**Part 4** solves the dice game Pig exactly.
Its positions can repeat (a turn that ends with nothing banked returns to an earlier position), so recursion does not terminate, and you will use value iteration instead, a preview of Unit 11.

Read lesson 02.02 first.

## Running the tests

```sh
uv run pytest workspace/labs/02.02-games
```

The suite takes under 10 seconds.

## Hints

- `alphabeta` should be fail-soft: return the best value found, even when it lies outside the window. Star1 and the transposition table both rely on returned values being valid bounds.
- In `negamax_tt`, remember the original alpha before tightening it from the table; the flag of the stored result is decided relative to the original window.
- In `pig_value_iteration`, index the arrays with the meshgrid arrays `i, j, k` (fancy indexing) and clip indices that fall outside the board with `np.minimum`; a `np.where` then discards those entries.

## Stretch goals

- Implement Star2, which first probes one child of each successor to get cheap bounds, and measure how many more leaves it prunes than Star1 on the trees of Part 3.
- Solve Pig to 100 points (it takes under a minute with vectorized value iteration) and check that the first player wins about 53.06% of the time under optimal play, as Neller and Presser found. Plot the boundary between rolling and holding.
- Extend Part 2 to 4×4 tic-tac-toe with four in a row, which is also a draw, and add iterative deepening with the transposition table's best move searched first.
