"""Gradient checking: compare our analytic gradients to finite differences.

For every op we build a scalar loss, run the engine's backward(), then perturb
each input entry by +/- eps and estimate the gradient numerically. If our math
is right, the two agree to ~1e-5.
"""

import numpy as np

from engine.tensor import Tensor, softmax_cross_entropy

EPS = 1e-6
TOL = 1e-5


def grad_check(fn, arrays):
    """fn takes a list of Tensors and returns a scalar-loss Tensor."""
    arrays = [a.astype(np.float64) for a in arrays]

    # analytic gradients from the engine
    tensors = [Tensor(a.copy()) for a in arrays]
    loss = fn(tensors)
    loss.backward()
    analytic = [t.grad.copy() for t in tensors]

    # numeric gradients via central differences
    def loss_at(arrs):
        return float(fn([Tensor(a.copy()) for a in arrs]).data)

    for k in range(len(arrays)):
        num = np.zeros_like(arrays[k])
        it = np.nditer(arrays[k], flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = arrays[k][idx]
            arrays[k][idx] = orig + EPS
            lp = loss_at(arrays)
            arrays[k][idx] = orig - EPS
            lm = loss_at(arrays)
            arrays[k][idx] = orig
            num[idx] = (lp - lm) / (2 * EPS)
            it.iternext()
        err = np.max(np.abs(analytic[k] - num))
        assert err < TOL, f"arg{k}: max grad error {err:.2e} exceeds {TOL:.0e}"


def _rng():
    return np.random.default_rng(0)


def test_add():
    g = _rng()
    grad_check(lambda t: (t[0] + t[1]).sum(), [g.standard_normal((4, 3)),
                                               g.standard_normal((4, 3))])


def test_sub():
    g = _rng()
    grad_check(lambda t: (t[0] - t[1]).sum(), [g.standard_normal((4, 3)),
                                               g.standard_normal((4, 3))])


def test_mul():
    g = _rng()
    grad_check(lambda t: (t[0] * t[1]).sum(), [g.standard_normal((4, 3)),
                                               g.standard_normal((4, 3))])


def test_div():
    g = _rng()
    # +2 keeps the denominator safely away from zero
    grad_check(lambda t: (t[0] / t[1]).sum(), [g.standard_normal((4, 3)),
                                               g.standard_normal((4, 3)) + 2.0])


def test_matmul():
    g = _rng()
    grad_check(lambda t: (t[0] @ t[1]).sum(), [g.standard_normal((4, 3)),
                                               g.standard_normal((3, 2))])


def test_broadcast_add():
    """The required (N, D) + (D,) case."""
    g = _rng()
    grad_check(lambda t: (t[0] + t[1]).sum(), [g.standard_normal((5, 4)),
                                               g.standard_normal((4,))])


def test_sum_axis():
    g = _rng()
    grad_check(lambda t: t[0].sum(axis=1).sum(), [g.standard_normal((4, 3))])


def test_mean():
    g = _rng()
    grad_check(lambda t: t[0].mean(), [g.standard_normal((4, 3))])


def test_relu():
    g = _rng()
    grad_check(lambda t: t[0].relu().sum(), [g.standard_normal((4, 3))])


def test_tanh():
    g = _rng()
    grad_check(lambda t: t[0].tanh().sum(), [g.standard_normal((4, 3))])


def test_reused_node_accumulates():
    """c = a*b + a  uses `a` twice; gradients from both paths must add."""
    g = _rng()
    grad_check(lambda t: (t[0] * t[1] + t[0]).sum(), [g.standard_normal((4, 3)),
                                                      g.standard_normal((4, 3))])


def test_softmax_cross_entropy():
    g = _rng()
    logits = g.standard_normal((6, 4))
    targets = np.array([0, 3, 1, 2, 0, 3])
    grad_check(lambda t: softmax_cross_entropy(t[0], targets), [logits])
