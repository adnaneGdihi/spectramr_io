"""Clean-up of acquired images: bias field and Gibbs ringing.

Volumes are ``(X, Y, Z)``. Every function runs on the device of its tensor, on the CPU and on CUDA.
None is differentiable.
"""

from spectramr_io.cleanup.gibbs import unring
from spectramr_io.cleanup.n4 import BiasCorrection, n4

__all__ = ["BiasCorrection", "n4", "unring"]
