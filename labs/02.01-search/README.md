# Lab 02.01: heuristic and local search

**Part 1** implements A* once, generically: with a zero heuristic it is uniform-cost search (Dijkstra's algorithm), with weight $w > 1$ it is weighted A*.
It must reopen states when it finds a cheaper path, so it stays optimal even with admissible heuristics that are not consistent.

**Part 2** builds a ladder of admissible heuristics for the 8-puzzle and the 15-puzzle (misplaced tiles, Manhattan distance, linear conflicts, and additive pattern databases) and measures how many nodes A* expands with each.
The tests check admissibility against exact distances for every 8-puzzle state, computed by breadth-first search.

**Part 3** implements IDA*, which finds optimal 15-puzzle solutions with memory proportional only to the solution length, and checks that weighted A* is within a factor $w$ of optimal.

**Part 4** turns to local search: 2-opt hill climbing and simulated annealing for random traveling salesman instances, and min-conflicts, which solves 1,000-queens in a few hundred moves.

Read lesson 02.01 first.

## Running the tests

```sh
uv run pytest workspace/labs/02.01-search
```

The suite takes a few seconds with a correct solution; a slow `astar` or `linear_conflict` makes it much longer.

## Hints

- In `astar`, push `(g + w * h, -g, counter, state)` onto a `heapq`; the counter breaks remaining ties and keeps states (which may not be comparable) out of comparisons.
- A popped entry is stale if its $g$ is larger than the best $g$ recorded for that state.
- For `linear_conflict`, the tiles that may stay in a line are exactly a longest subsequence already in goal order, so the number that must leave is the line's count minus the longest increasing subsequence.
- For `build_pdb`, 0-1 BFS pushes zero-cost moves to the front of the deque and unit-cost moves to the back, so states are popped in order of distance, like Dijkstra's algorithm without a heap.
- In `ida_star`, have the recursive search return either "found" or the smallest $f$ that exceeded the bound.

## Stretch goals

- Solve the 50 hardest 8-puzzle states (distance 31) with every heuristic and plot expansions against the mean heuristic value.
- Build a 5-5-5 additive pattern database for the 15-puzzle (in NumPy, or in C), and measure how much it speeds up IDA* over linear conflicts on instances scrambled with 100 random moves.
- Add an Or-opt move (moving a segment of 1-3 cities elsewhere) to the TSP hill climber, and compare against the Concorde-optimal length on a TSPLIB instance.
