"""Tests for RigL-style regrowth (Step 7 bonus).

Regrowth must: revive dead connections using the DENSE gradient, keep sparsity
constant when swapping, and revive weights at zero with fresh optimizer state.
"""

import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy
from nn import Linear, ReLU, Sequential
from optim import Adam
from prune import Pruner


def _prepared_pruner():
    """A net with populated gradients and half of layer-0 manually pruned."""
    rng = np.random.default_rng(0)
    net = Sequential(Linear(6, 6, rng=rng), ReLU(), Linear(6, 3, rng=rng))
    opt = Adam(net.parameters(), lr=1e-2)
    pruner = Pruner(net, opt, final_sparsity=0.5, start_step=1, end_step=100,
                    prune_every=1, criterion="saliency",
                    allow_regrow=True, regrow_fraction=0.5)

    # prune half of layer 0 BEFORE the backward, so the mask is in effect
    layer0 = net.linear_layers()[0]
    layer0.mask[:3, :] = 0.0   # prune scattered connections (neurons stay alive)
    layer0.W.data[layer0.mask == 0] = 0.0

    X = rng.standard_normal((16, 6))
    y = rng.integers(0, 3, size=16)
    opt.zero_grad()
    loss = softmax_cross_entropy(net(Tensor(X)), y)
    loss.backward()   # W.grad respects the mask; dense_grad does not
    return net, opt, pruner


def test_dense_grad_is_nonzero_at_pruned_positions():
    """The regrow signal exists even where W.grad is forced to zero."""
    net, opt, pruner = _prepared_pruner()
    layer0 = net.linear_layers()[0]
    # W.grad is masked to zero at pruned spots...
    assert np.all(layer0.W.grad[layer0.mask == 0] == 0.0)
    # ...but the dense gradient is not, so we can rank dead connections.
    assert np.any(np.abs(layer0.dense_grad()[layer0.mask == 0]) > 0)


def test_grow_revives_dead_connections_at_zero():
    net, opt, pruner = _prepared_pruner()
    layer0 = net.linear_layers()[0]
    dead_before = (layer0.mask == 0).copy()

    pruner._grow_highest(3)

    revived = dead_before & (layer0.mask == 1)
    assert revived.sum() >= 1
    assert np.all(layer0.W.data[revived] == 0.0)   # revived at zero


def test_swap_keeps_sparsity_constant():
    net, opt, pruner = _prepared_pruner()
    active_before = pruner.active_params()
    dropped = pruner._drop_lowest(3)
    pruner._grow_highest(dropped)
    assert pruner.active_params() == active_before   # net count unchanged
