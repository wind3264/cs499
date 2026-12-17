# Lab 04.01: neural networks from scratch

**Part 1** is the perceptron.
You will check its mistake bound on separable data at several margins, and watch it cycle forever on XOR.

**Part 2** builds a small layer library in the style of the original Torch and Caffe: each layer has a `forward` that saves what it needs and a `backward` that turns the gradient of its output into the gradient of its input.
You will write Linear, ReLU, and Tanh layers, a Sequential container, the softmax cross-entropy and squared losses, SGD with momentum, and a finite-difference gradient checker.
Then you will train a network on the three spirals.
Lab 01.02 recorded operations on a tape; here the network itself is the tape, which is how most deep learning code is organized.

**Part 3** makes universal approximation concrete: a one-hidden-layer ReLU network whose weights you set by hand to interpolate any points, with error that falls like $1/m^2$ in the number of units.

**Part 4** shows what depth buys.
A network two units wide and $k$ layers deep computes a sawtooth with $2^k$ linear pieces; a network with one hidden layer would need $2^k - 1$ units.
You will also write a tool that counts the linear pieces of any one-dimensional ReLU network.

Read lesson 04.01 first.

## Running the tests

```sh
uv run pytest workspace/labs/04.01-mlp
```

The suite takes a few seconds.

## Hints

- In `Linear.backward`, write the shapes down: `x` is `(n, d_in)`, `g` is `(n, d_out)`, and each gradient has the shape of the thing it is the gradient of.
- `softmax_cross_entropy` must survive a logit of 1000: subtract each row's maximum before exponentiating.
- `gradcheck` should restore every parameter entry after perturbing it, or later entries are checked at the wrong point.
- For `relu_interpolant`, the output at $x$ is $v_0 + \sum_i c_i\,\mathrm{relu}(x - k_i)$. Between knots $k_j$ and $k_{j+1}$ its slope is $c_0 + \cdots + c_j$, which must equal the slope of segment $j$.
- For `sawtooth_net`, the first layer computes $h = (\mathrm{relu}(x), \mathrm{relu}(x - 1/2))$, so $t(x) = 2h_1 - 4h_2$. Every later layer must compute the same two units from $t$, which is a linear function of the previous layer's $h$.

## Stretch goals

- Train networks of one and two hidden layers on the sawtooth with $k = 6$, and compare how close each gets for the same number of parameters.
- Count the linear pieces of a network during training: does the count grow as the network fits the spirals?
- Add an `Adam` optimizer with the same interface as `SGD` (lesson 01.08) and compare the training curves.
