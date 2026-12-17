# Lab 04.02: activations and initialization

This is the first lab built on PyTorch.
You will use `nn.Linear`, `nn.Sequential`, forward hooks, and autograd, and write everything else yourself.

**Part 1** implements GELU (exact and with the tanh approximation), SiLU, and the SwiGLU feed-forward block used in Llama-style transformers, checked against PyTorch's own versions.

**Part 2** writes the standard initializers from scratch: LeCun, He, Xavier/Glorot, and orthogonal, including the sign correction that makes a QR-based orthogonal matrix truly uniformly random.

**Part 3** measures signal propagation through 40-layer networks with forward hooks: how the scale of the activations evolves with depth under each initialization, the gradient norm of every layer, and the fraction of ReLU units that are dead.
Then it trains a 20-layer network from three initializations that differ only by a constant factor: one trains, one never moves, and one blows up.

**Part 4** computes the infinite-width theory of signal propagation: the variance map, its fixed point, and the factor $\chi$ by which each layer multiplies squared gradients.
You will check that $\chi^{L}$ predicts the gradient growth of a real 30-layer tanh network.

Read lesson 04.02 first.

## Running the tests

```sh
uv run pytest workspace/labs/04.02-init
```

The suite takes about 20 seconds; the training test is the slow one.

## Hints

- `nn.Linear(fan_in, fan_out).weight` has shape `(fan_out, fan_in)`: the fan-in is `w.shape[1]`.
- Initializers modify a parameter in place, so wrap the copy in `torch.no_grad()` and use `w.copy_(...)`.
- A forward hook has the signature `hook(module, inputs, output)`; if it returns a value, that value replaces the output, so return nothing. `register_forward_hook` returns a handle with a `remove()` method.
- `np.polynomial.hermite_e.hermegauss(n)` gives nodes and weights for the weight function $e^{-x^2/2}$; dividing by $\sqrt{2\pi}$ turns the weighted sum into an expectation under $\mathcal{N}(0, 1)$.
- To read a gradient with respect to an intermediate activation, call `out.retain_grad()` on it in a hook before running `backward`.

## Stretch goals

- Repeat Part 3 with GELU and SiLU networks. What gain plays the role of He's $\sqrt 2$ for each? Compute it with `gauss_expect`.
- Find the edge of chaos for tanh networks as a curve in the $(\sigma_w^2, \sigma_b^2)$ plane, and check a few points against real networks.
- Train the 20-layer network of Part 3 with Adam instead of SGD. Does Adam rescue the badly scaled initializations? Explain what you see using lesson 01.08.
