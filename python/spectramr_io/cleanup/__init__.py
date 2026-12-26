"""Clean-up of acquired images: bias field, Gibbs ringing, defacing, susceptibility distortion, and
motion in a diffusion series.

Volumes are ``(X, Y, Z)``. Every function runs on the device of its tensor, on the CPU and on CUDA.
None is differentiable.
"""

from spectramr_io.cleanup.deface import Defaced, deface
from spectramr_io.cleanup.diffusion import DiffusionCorrection, correct_diffusion, rotate_bvecs
from spectramr_io.cleanup.gibbs import unring
from spectramr_io.cleanup.n4 import BiasCorrection, n4
from spectramr_io.cleanup.susceptibility import Unwarped, estimate_susceptibility, unwarp

__all__ = [
    "BiasCorrection",
    "Defaced",
    "DiffusionCorrection",
    "Unwarped",
    "correct_diffusion",
    "deface",
    "estimate_susceptibility",
    "n4",
    "rotate_bvecs",
    "unring",
    "unwarp",
]
