"""The Part 1 correctness requirement (the trap).

A masked (pruned) weight must:
  1. contribute exactly zero to the forward pass, and
  2. receive exactly zero gradient  -- so the optimizer never moves it off zero.

We model a masked layer as W_eff = W * mask. Because the mask flows through the
graph, the chain rule gives  dL/dW = (dL/dW_eff) * mask, which is 0 wherever the
mask is 0. We verify that analytically AND by finite differences (perturbing a
masked weight cannot change the loss).

NOTE: the optimizer-state half of this requirement (Adam moments for a
pruned-then-revived connection) is tested in tests/test_optim.py once the Adam
optimizer exists in Step 4.
"""

import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy


def test_masked_weight_has_zero_gradient():
    g = np.random.default_rng(0)
    x = Tensor(g.standard_normal((5, 4)))
    W = Tensor(g.standard_normal((4, 3)))
    mask = np.array(
        [[1, 0, 1],
         [0, 1, 1],
         [1, 1, 0],
         [0, 0, 1]], dtype=np.float64
    )
    targets = np.array([0, 2, 1, 0, 2])

    W_eff = W * Tensor(mask)          # pruned weights become real zeros
    logits = x @ W_eff
    loss = softmax_cross_entropy(logits, targets)
    loss.backward()

    # Every masked position must have exactly zero gradient.
    assert np.all(W.grad[mask == 0] == 0.0)
    # And live positions should actually be learning (non-trivial gradient).
    assert np.any(np.abs(W.grad[mask == 1]) > 0)


def test_masked_weight_does_not_affect_forward():
    """Finite-difference confirmation: nudging a masked weight changes nothing."""
    g = np.random.default_rng(1)
    x = g.standard_normal((5, 4))
    W = g.standard_normal((4, 3))
    mask = np.zeros((4, 3))
    mask[0, 0] = 1.0  # only ONE live connection; everything else pruned
    targets = np.array([0, 2, 1, 0, 2])

    def loss_at(Wmat):
        logits = Tensor(x) @ (Tensor(Wmat) * Tensor(mask))
        return float(softmax_cross_entropy(logits, targets).data)

    base = loss_at(W)
    W2 = W.copy()
    W2[2, 1] += 10.0  # a masked position -- huge nudge
    assert loss_at(W2) == base  # loss is completely unchanged
