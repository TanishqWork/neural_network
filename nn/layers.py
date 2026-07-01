"""Neural-network layers as composable Modules.

Everything here is built only from the Tensor engine, so backward() and the
pruning mask work automatically.

Key design decision for Part 3: every Linear layer owns a `mask` (a NumPy array
the same shape as its weight). The forward pass uses W_eff = W * mask, and
because that multiply is a graph op, a pruned (mask=0) weight is a *real zero*
in the forward pass AND receives exactly zero gradient. This is what makes the
pruning "honest" and keeps the optimizer from ever moving a pruned weight.
"""

import numpy as np

from engine.tensor import Tensor


class Module:
    """Base class: something callable that can list its trainable parameters."""

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        raise NotImplementedError

    def parameters(self):
        return []

    def zero_grad(self):
        for p in self.parameters():
            p.zero_grad()


class Linear(Module):
    """Fully connected layer: y = x @ (W * mask) + b.

    Weight init: He/Kaiming normal, std = sqrt(2 / fan_in). The factor 2
    compensates for ReLU zeroing roughly half the activations, which keeps the
    activation variance stable across layers and prevents vanishing/exploding
    signals (and the NaNs that come with them). Bias starts at zero. See
    DESIGN.md for the full justification.
    """

    def __init__(self, in_features, out_features, rng=None):
        rng = rng if rng is not None else np.random.default_rng()
        std = np.sqrt(2.0 / in_features)
        self.W = Tensor(rng.standard_normal((in_features, out_features)) * std)
        self.b = Tensor(np.zeros(out_features))
        # mask[i, j] == 0 means connection i->j is pruned. Starts fully dense.
        self.mask = np.ones((in_features, out_features))
        self._W_eff = None   # last effective weight node, kept for regrowth

    def forward(self, x):
        self._W_eff = self.W * Tensor(self.mask)   # pruned weights -> real zeros
        return x @ self._W_eff + self.b

    def parameters(self):
        return [self.W, self.b]

    def dense_grad(self):
        """Gradient w.r.t. the *effective* weight, dL/d(W*mask).

        This is the DENSE gradient: it is non-zero even at pruned positions,
        unlike self.W.grad (which the mask forces to zero). Two different
        gradients for two different jobs -- W.grad drives weight *updates*
        (masked, so pruned weights never move), while this drives regrowth
        *decisions* (which dead connection would help most if revived). See
        DESIGN.md.
        """
        return self._W_eff.grad


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()


class Sequential(Module):
    """Chains layers front to back and gathers all their parameters."""

    def __init__(self, *layers):
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def parameters(self):
        return [p for layer in self.layers for p in layer.parameters()]

    def linear_layers(self):
        """The prunable layers (those that carry a weight mask)."""
        return [l for l in self.layers if isinstance(l, Linear)]
