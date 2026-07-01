"""Optimizer tests, including the second half of the Part 1 correctness
requirement: optimizer state must not corrupt a pruned/revived connection.

The trap: after you prune a weight, its gradient is zero -- but leftover Adam
momentum (m, v) will keep nudging the raw weight off zero anyway. When that
connection is later revived, it comes back as garbage instead of a clean value.
The fix is to reset the optimizer state on prune. These tests demonstrate both
the correct behavior and the bug it prevents.
"""

import numpy as np

from engine.tensor import Tensor
from optim import Adam


def test_adam_minimizes_quadratic():
    """Basic correctness: Adam should drive w toward the minimum of (w-3)^2."""
    w = Tensor([5.0])
    opt = Adam([w], lr=0.1)
    for _ in range(500):
        opt.zero_grad()
        w.grad = 2.0 * (w.data - 3.0)   # gradient of (w-3)^2
        opt.step()
    assert abs(w.data[0] - 3.0) < 1e-2


def _build_momentum(W, opt):
    """Run a few steps with a constant gradient to accumulate m and v."""
    for _ in range(3):
        opt.zero_grad()
        W.grad = np.ones_like(W.data)
        opt.step()


def test_pruned_weight_stays_frozen_with_state_reset():
    W = Tensor(np.ones((2, 2)))
    opt = Adam([W], lr=0.1)
    _build_momentum(W, opt)

    # prune position (0,0): zero the weight AND reset its optimizer state
    pruned = np.zeros((2, 2), dtype=bool)
    pruned[0, 0] = True
    W.data[pruned] = 0.0
    opt.reset_state(W, pruned)

    # from now on the pruned position gets zero gradient (masked in forward)
    for _ in range(20):
        opt.zero_grad()
        g = np.ones((2, 2))
        g[pruned] = 0.0
        W.grad = g
        opt.step()

    assert W.data[0, 0] == 0.0   # frozen exactly at zero -- correct


def test_naive_without_reset_corrupts():
    """Same setup but we 'forget' to reset state -> stale momentum drifts the
    weight off zero. This is the bug most quick implementations ship."""
    W = Tensor(np.ones((2, 2)))
    opt = Adam([W], lr=0.1)
    _build_momentum(W, opt)

    pruned = np.zeros((2, 2), dtype=bool)
    pruned[0, 0] = True
    W.data[pruned] = 0.0
    # (deliberately NOT calling opt.reset_state)

    for _ in range(20):
        opt.zero_grad()
        g = np.ones((2, 2))
        g[pruned] = 0.0
        W.grad = g
        opt.step()

    assert W.data[0, 0] != 0.0   # drifted -> would corrupt on revive
