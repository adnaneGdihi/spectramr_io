"""Gradient-free MRI reconstruction: named methods on CPU and CUDA tensors, one algorithm source.

``solve("cg_sense", kspace, mask=mask, maps=maps, mu=0.01)`` returns a :class:`SolveResult`. The
tensors' device picks the backend; both run the same Rust algorithm (``crates/.../src/solvers``)
over a host or a CUDA vector space, so they agree to rounding. ``list_solvers()`` names the
methods, ``solver_meta(name)`` describes one (domains, layout, what it requires, parameters with
defaults, citation) and ``check(name, ...)`` holds a call against that description without solving.

Shapes: k-space ``(..., C, H, W)`` complex64; the leading dims are separate problems, each with its
own step sizes, stopping and relative weights, so an item's result does not depend on its batch.
Maps are ``(..., C, H, W)`` and the mask ``(..., H, W)``, 0 or 1, their leading dims 1 or k-space's.
Every method minimises ``1/2 ||A x - y||^2 + R(x)`` with ``A = M F S``, ``F`` the centred
orthonormal DFT; ``y`` where the mask is 0 is never read.

``steps(name, ...)`` begins a method whose prox is the caller's denoiser and hands it each image.

A missing requirement raises, naming the method. A property that only makes the image worse (an
incoherent method on a regular mask) is measured, returned in ``info["quality"]`` and logged;
``strict=True`` raises on it instead.
"""

from spectramr_io.solvers.api import SOLVE, check, list_solvers, solve, solver_meta, steps
from spectramr_io.solvers.graph import graph_laplacian
from spectramr_io.solvers.replica import pseudo_replica
from spectramr_io.solvers.result import STATUS, SolveResult
from spectramr_io.solvers.stepped import STEPS, Steps
from spectramr_io.solvers.temporal import temporal_calibration

__all__ = [
    "SOLVE",
    "STATUS",
    "STEPS",
    "SolveResult",
    "Steps",
    "check",
    "graph_laplacian",
    "list_solvers",
    "pseudo_replica",
    "solve",
    "solver_meta",
    "steps",
    "temporal_calibration",
]
