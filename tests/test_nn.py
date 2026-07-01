"""Sanity checks for the network layers: shapes, parameter collection, and that
gradients flow through a stacked MLP (respecting the mask)."""

import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy
from nn import Linear, ReLU, Sequential


def _net(rng):
    return Sequential(
        Linear(2, 8, rng=rng),
        ReLU(),
        Linear(8, 3, rng=rng),
    )


def test_forward_shape():
    rng = np.random.default_rng(0)
    net = _net(rng)
    x = Tensor(rng.standard_normal((10, 2)))
    out = net(x)
    assert out.shape == (10, 3)


def test_parameters_collected():
    rng = np.random.default_rng(0)
    net = _net(rng)
    # two Linear layers -> W + b each -> 4 parameter tensors
    assert len(net.parameters()) == 4


def test_gradients_flow_and_respect_mask():
    rng = np.random.default_rng(0)
    net = _net(rng)
    x = Tensor(rng.standard_normal((10, 2)))
    targets = rng.integers(0, 3, size=10)

    # prune half of the first layer's weights
    first = net.linear_layers()[0]
    first.mask[:, :4] = 0.0

    net.zero_grad()
    loss = softmax_cross_entropy(net(x), targets)
    loss.backward()

    # pruned weights get zero gradient; live weights are learning
    assert np.all(first.W.grad[first.mask == 0] == 0.0)
    assert np.any(np.abs(first.W.grad[first.mask == 1]) > 0)
