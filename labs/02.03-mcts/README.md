# Lab 02.03: Monte Carlo tree search

**Part 1** compares three strategies for the multi-armed bandit problem, the decision MCTS faces at every node.
Epsilon-greedy keeps exploring forever, so its regret grows linearly.
UCB1's regret grows logarithmically, within the bound of Auer et al.
Thompson sampling usually does better still.

**Part 2** implements UCT, the original MCTS algorithm, with its four phases: selection, expansion, random rollouts, and backpropagation.
You will check it on tic-tac-toe: it finds immediate wins and blocks, and with a few thousand iterations per move it holds a perfect player to a draw.

**Part 3** implements PUCT, the selection rule of AlphaZero.
It replaces rollouts with a value function and biases search with prior probabilities over moves.
With an exact value function, 16 simulations per move find a correct move in nearly every tic-tac-toe position where a mistake is possible.
Random rollouts do noticeably worse with the same budget.

**Part 4** handles a continuous action with progressive widening, which adds new actions only as fast as the visit count's square root.

Read lesson 02.03 first.

## Running the tests

```sh
uv run pytest workspace/labs/02.03-mcts
```

The suite takes a few seconds; most of it is the games against the perfect player.

## Hints

- Keep the sign convention of `Node` straight: `W` is from the point of view of the player who moved **into** the node. Then every parent simply maximizes its children's `W / N`, and `backpropagate` alternates signs as it walks up.
- In `uct_select`, all children have been visited at least once, because a node's children are only selected after all its moves have been expanded.
- `rng.beta(wins, losses)` draws one sample per arm when given arrays.

## Stretch goals

- Plot the root's value estimate `max Q` over 50,000 UCT iterations on the empty board. Random rollouts make X look like a big favorite at first; watch the estimate drift toward the true value, a draw, as the tree grows.
- Add a learned prior: fit a tiny softmax policy to the perfect moves of tic-tac-toe, use it as `prior_fn`, and measure how many simulations PUCT then needs.
- Write MCTS for Pig (lesson 02.02) with explicit chance nodes for the die, and compare its decisions with the exact policy from value iteration.
