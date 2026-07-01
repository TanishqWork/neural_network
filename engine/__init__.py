"""Minimal reverse-mode autodiff engine, built on NumPy only.

Public API:
    Tensor                  - the differentiable array type
    softmax_cross_entropy   - numerically stable classification loss
"""

from .tensor import Tensor, softmax_cross_entropy

__all__ = ["Tensor", "softmax_cross_entropy"]
