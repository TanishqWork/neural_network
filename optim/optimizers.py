"""Adam and SGD, written from scratch on top of the Tensor engine.

Both expose a `reset_state(param, where)` hook. This is the other half of the
Part 1 correctness requirement: when the pruner kills (or revives) a connection,
its optimizer state must be wiped, or stale momentum will keep pushing a weight
that should be frozen. See tests/test_optim.py for the demonstration.
"""

import numpy as np


class Adam:
    """Adam with bias correction.

        m = b1*m + (1-b1)*g
        v = b2*v + (1-b2)*g^2
        m_hat = m / (1 - b1^t)      <- bias correction (easy to forget)
        v_hat = v / (1 - b2^t)
        theta -= lr * m_hat / (sqrt(v_hat) + eps)
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.t = 0
        self.m = {id(p): np.zeros_like(p.data) for p in self.params}
        self.v = {id(p): np.zeros_like(p.data) for p in self.params}

    def step(self):
        self.t += 1
        bc1 = 1.0 - self.b1 ** self.t
        bc2 = 1.0 - self.b2 ** self.t
        for p in self.params:
            g = p.grad
            m = self.m[id(p)]
            v = self.v[id(p)]
            m[:] = self.b1 * m + (1.0 - self.b1) * g
            v[:] = self.b2 * v + (1.0 - self.b2) * (g * g)
            p.data -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def reset_state(self, param, where):
        """Zero the moments for `param` at the boolean positions `where`.

        Called on prune/revive so a connection cannot inherit stale momentum.
        A revived weight then re-enters training from a clean m=v=0 state and
        moves gently, instead of taking a wild step from a decayed v.
        """
        self.m[id(param)][where] = 0.0
        self.v[id(param)][where] = 0.0


class SGD:
    """SGD with momentum (the minimum-acceptable optimizer)."""

    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.v = {id(p): np.zeros_like(p.data) for p in self.params}

    def step(self):
        for p in self.params:
            v = self.v[id(p)]
            v[:] = self.momentum * v + p.grad
            p.data -= self.lr * v

    def zero_grad(self):
        for p in self.params:
            p.grad = np.zeros_like(p.data)

    def reset_state(self, param, where):
        self.v[id(param)][where] = 0.0
