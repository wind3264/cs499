# Lab 02.05: logic and planning

**Part 1** decides propositional entailment by resolution refutation: add the negated query and derive clauses until the empty clause appears.

**Part 2** moves to first-order logic.
You will write unification with the occurs check, and a forward-chaining engine for Datalog rules, which derives every ancestor from a list of parents.

**Part 3** is classical planning in blocks world.
You will encode the four STRIPS action schemas, apply and validate plans, and solve the Sussman anomaly optimally.
Then you will implement the three classic delete-relaxation heuristics:
- $h_{\max}$, which is admissible.
- $h_{\text{add}}$, which is informative but overestimates.
- FF's relaxed-plan heuristic.

With them you will measure how much each speeds up forward search.

Read lesson 02.05 first.

## Running the tests

```sh
uv run pytest workspace/labs/02.05-planning
```

The suite takes a few seconds; the slowest part is A* with $h_{\max}$, which is expensive to evaluate.

## Hints

- In `unify`, apply the current substitution to both sides before comparing, and return a new dict rather than modifying the one passed in; that makes backtracking in `forward_chain` free.
- In `forward_chain`, keep a list of partial substitutions and extend it one body atom at a time: for each substitution and each known fact, try to unify the (substituted) atom with the fact.
- `h_max_add` is a Bellman-Ford-style fixed point over facts; it terminates because costs only decrease and are bounded below by 0.
- In `h_ff`, a fact's level is the first layer where it appears; extracting the relaxed plan backward from the goals, one achiever per fact, is what makes the plan short.

## Stretch goals

- Write a small PDDL parser for the blocks-world domain file and a problem file, and ground the schemas automatically.
- Add the "helpful actions" pruning of FF (only expand actions that appear in the relaxed plan's first layer) and measure the speedup on 15 blocks.
- Implement Graphplan's mutex propagation and compare the level at which the goals first appear non-mutex with $h_{\max}$.
