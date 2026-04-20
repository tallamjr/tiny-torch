"""Rust-backed implementation of the TinyTorch educational ML framework.

The public Python API is contracted to match ``tinytorch`` as defined in the
upstream educational materials at https://mlsysbook.ai/tinytorch. Every
symbol exposed here is implemented in Rust via PyO3 and re-exported through
the ``tinytorch.core`` namespace so that upstream tests and notebooks resolve
unchanged.
"""

from tinytorch import core

__all__ = ["core"]
