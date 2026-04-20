"""Tensor primitive, implemented in Rust and exposed through ``tinytorch.core.tensor``.

The ``Tensor`` class satisfies the contract defined by TinyTorch Module 01:
``Tensor(data)`` accepts Python lists, nested lists, NumPy arrays, and
scalars, defaults to ``np.float32`` internal storage, and supports element-
wise arithmetic (``+``, ``*``), matrix multiplication (``@``), and shape
manipulation (``reshape``).
"""

from tinytorch._rust import Tensor

__all__ = ["Tensor"]
