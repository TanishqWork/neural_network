"""A tiny reverse-mode automatic differentiation engine.

Design choice: this is a *tensor-level* engine (each node wraps a whole NumPy
array), not a scalar engine (one node per number). NumPy does the heavy math in
C, so this is fast enough to run the Part 4 sparsity sweep. See DESIGN.md.

Each Tensor remembers:
  - data      : the NumPy array (its value)
  - grad      : dL/d(this tensor), same shape, accumulated during backward()
  - _prev     : the parent Tensors it was computed from
  - _backward : a closure that pushes grad from this node to its parents
"""

import numpy as np


def _unbroadcast(grad, shape):
    """Sum `grad` back down to `shape`, undoing NumPy broadcasting.

    Forward, NumPy stretches a (D,) bias across (N, D) for free. Backward, the
    bias must receive the *sum* of the gradient over the stretched axis. This
    is the single most common autodiff bug; every binary op routes through here.
    """
    # 1. Remove any leading axes that broadcasting added (e.g. (N, D) -> (D,)).
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    # 2. Sum over axes that were size-1 in the original and got stretched.
    for i, dim in enumerate(shape):
        if dim == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


class Tensor:
    def __init__(self, data, _children=(), _op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self._backward = lambda: None
        self._prev = set(_children)
        self._op = _op  # label, for debugging / graph inspection

    # ---- helpers -----------------------------------------------------------
    def _ensure(self, other):
        return other if isinstance(other, Tensor) else Tensor(other)

    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op={self._op!r})"

    # ---- element-wise binary ops (all broadcasting-aware) ------------------
    def __add__(self, other):
        other = self._ensure(other)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __sub__(self, other):
        other = self._ensure(other)
        out = Tensor(self.data - other.data, (self, other), "-")

        def _backward():
            self.grad += _unbroadcast(out.grad, self.data.shape)
            other.grad += _unbroadcast(-out.grad, other.data.shape)

        out._backward = _backward
        return out

    def __mul__(self, other):
        other = self._ensure(other)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += _unbroadcast(out.grad * other.data, self.data.shape)
            other.grad += _unbroadcast(out.grad * self.data, other.data.shape)

        out._backward = _backward
        return out

    def __truediv__(self, other):
        other = self._ensure(other)
        out = Tensor(self.data / other.data, (self, other), "/")

        def _backward():
            self.grad += _unbroadcast(out.grad / other.data, self.data.shape)
            other.grad += _unbroadcast(
                out.grad * (-self.data / (other.data ** 2)), other.data.shape
            )

        out._backward = _backward
        return out

    # ---- matrix multiply ---------------------------------------------------
    def __matmul__(self, other):
        other = self._ensure(other)
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self.grad += out.grad @ other.data.T
            other.grad += self.data.T @ out.grad

        out._backward = _backward
        return out

    # ---- reductions --------------------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.ones_like(self.data) * g

        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        out = Tensor(self.data.mean(axis=axis, keepdims=keepdims), (self,), "mean")
        n = self.data.size if axis is None else self.data.shape[axis]

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self.grad += np.ones_like(self.data) * g / n

        out._backward = _backward
        return out

    # ---- non-linearities ---------------------------------------------------
    def relu(self):
        out = Tensor(np.maximum(0.0, self.data), (self,), "relu")

        def _backward():
            self.grad += (self.data > 0) * out.grad

        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _backward():
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    # ---- reflected / unary ops ---------------------------------------------
    def __neg__(self):
        return self * -1.0

    __radd__ = __add__
    __rmul__ = __mul__

    def __rsub__(self, other):
        return self._ensure(other) - self

    def __rtruediv__(self, other):
        return self._ensure(other) / self

    # ---- the reverse pass --------------------------------------------------
    def backward(self):
        """Topologically order the graph, then push gradients from self back."""
        topo = []
        visited = set()

        def build(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build(child)
                topo.append(v)

        build(self)
        self.grad = np.ones_like(self.data)  # seed dL/dL = 1
        for v in reversed(topo):
            v._backward()

    def zero_grad(self):
        self.grad = np.zeros_like(self.data)


def softmax_cross_entropy(logits, targets):
    """Numerically stable softmax + cross-entropy, fused into one op.

    logits  : Tensor of shape (N, C)
    targets : integer NumPy array of shape (N,) with class labels

    Stability: subtract the row-max before exp (log-sum-exp trick) so exp never
    overflows. The fused backward simplifies to (softmax - onehot) / N.
    """
    z = logits.data
    z = z - z.max(axis=1, keepdims=True)          # shift for stability
    exp = np.exp(z)
    log_sm = z - np.log(exp.sum(axis=1, keepdims=True))  # log softmax
    sm = np.exp(log_sm)                                  # softmax probabilities

    n = z.shape[0]
    loss_val = -log_sm[np.arange(n), targets].mean()
    out = Tensor(loss_val, (logits,), "softmax_ce")

    def _backward():
        grad = sm.copy()
        grad[np.arange(n), targets] -= 1.0   # softmax - onehot
        grad /= n
        logits.grad += grad * out.grad

    out._backward = _backward
    return out
