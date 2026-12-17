# Lab 02.04: constraint satisfaction and SAT

**Part 1** solves sudoku and $n$-queens as binary constraint satisfaction problems.
You will implement AC-3 (which alone solves easy sudoku) and backtracking with a choice of variable ordering and inference.
Then you will measure how much minimum-remaining-values ordering, forward checking, and maintained arc consistency cut the search.

**Part 2** builds two SAT solvers.
DPLL is backtracking with unit propagation.
CDCL is the architecture of every modern solver: two watched literals, first-UIP clause learning, non-chronological backjumping, activity-based branching, phase saving, and Luby restarts.
At the random 3-SAT threshold it needs far fewer conflicts than DPLL needs decisions.

**Part 3** encodes problems in CNF: the pigeonhole principle, which is famously hard for every solver based on resolution, and sudoku, which unit propagation alone nearly solves.

Read lesson 02.04 first.

## Running the tests

```sh
uv run pytest workspace/labs/02.04-csp-sat
```

The suite takes about 10 seconds with a correct solution.

## Hints

- Copy domains (`{v: set(d) for v, d in domains.items()}`) before inference in `backtrack`, so that undoing a choice is just returning.
- In `cdcl`, write small inner functions (`value`, `assign`, `propagate`, `analyze`, `backjump`) that share the solver state through closures, as the docstring's steps suggest.
- First-UIP analysis: start with the conflict clause; count the literals assigned at the current level; walk the trail backward to the most recent such literal, replace it by the other literals of its reason clause, and stop when exactly one current-level literal is left. That literal is the UIP.
- In the watched-literal loop, removing a watch from the list you are iterating over is easiest by swapping it with the last element and popping, without advancing the index.
- Test `cdcl` on tiny hand-made formulas first; `test_edge_cases` contains a few.

## Stretch goals

- Plot the fraction of satisfiable random 3-SAT instances and DPLL's work against the clause-to-variable ratio for $n = 40, 60, 80$, and watch the transition sharpen around 4.27.
- Add learned-clause deletion (keep clauses with low literal block distance, as Glucose does) and measure how much faster `cdcl` solves pigeonhole with 8 holes.
- Install Z3 (`uv add z3-solver`) and solve a scheduling or bit-vector puzzle with it; compare how you would encode the same problem in pure CNF.
