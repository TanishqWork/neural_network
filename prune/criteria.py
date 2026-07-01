"""Importance criteria: how a connection earns the right to survive.

We score each weight by how much removing it would hurt. Setting weight w_i to
zero is a perturbation dw_i = -w_i. A first-order Taylor expansion of the loss:

    dL_i  =  L(w + dw) - L(w)  ~=  g_i * dw_i  =  -g_i * w_i

so the estimated loss increase from removing connection i is |g_i * w_i|. That
is the `weight_times_grad` (saliency) criterion below. `magnitude` (|w|) is the
trivial baseline: it assumes every gradient is equal, which ignores that a small
weight on a highly sensitive path can matter more than a large idle one. Full
derivation (incl. why the first-order term is the right one DURING training,
where g != 0) is in DESIGN.md.
"""

import numpy as np


def magnitude(W, g):
    """|w| -- trivial baseline."""
    return np.abs(W)


def weight_times_grad(W, g):
    """|w * g| -- first-order estimate of the loss increase if removed."""
    return np.abs(W * g)


CRITERIA = {
    "magnitude": magnitude,
    "saliency": weight_times_grad,
}
