"""Head motion and eddy-current correction of a diffusion series: one transform per volume to a
reference volume, with the gradient directions turned by its rotation (Leemans and Jones, Magn.
Reson. Med. 2009).

This is volume-wise affine registration. It is not FSL ``eddy`` (Andersson and Sotiropoulos, 2016),
which predicts each volume with a Gaussian process and models the eddy field, motion within a
volume, outliers and the susceptibility field.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.register import LEVELS as WIDE
from spectramr_io.spatial.register import Level, register
from spectramr_io.spatial.resample import resample_to

__all__ = ["DiffusionCorrection", "correct_diffusion", "rotate_bvecs"]

#: A scan cuts the head, and without the margin the cut stretched a volume that lay still by 0.7 to
#: 2 mm (now 0.4 to 0.7).
LEVELS = tuple(replace(level, margin_mm=12.0) for level in WIDE)


@dataclass(frozen=True)
class DiffusionCorrection:
    """The series on the reference volume's positions, the turned directions ``(N, 3)`` and the
    ``(N, 4, 4)`` transforms from reference to volume."""

    series: Any
    bvecs: np.ndarray
    matrices: np.ndarray


def rotate_bvecs(bvecs: Any, matrices: Any) -> np.ndarray:
    """Directions ``(N, 3)`` in LPS carried from each volume back to the reference: ``R^T g``, with
    ``R`` the rotation of the polar decomposition of the transform from reference to volume."""
    g = np.asarray(bvecs, dtype=np.float64)
    m = np.asarray(matrices, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != 3 or m.shape != (len(g), 4, 4):
        raise ValueError(f"need (N, 3) directions and (N, 4, 4) matrices, got {g.shape}, {m.shape}")
    u, _, vt = np.linalg.svd(m[:, :3, :3])
    return np.einsum("nji,nj->ni", u @ vt, g)


def correct_diffusion(
    series: Any,
    grid: Grid,
    bvals: Any,
    bvecs: Any,
    *,
    reference: int | None = None,
    kind: str = "affine",
    interpolation: str = "linear",
    levels: tuple[Level, ...] = LEVELS,
) -> DiffusionCorrection:
    """Lays every volume of ``series`` ``(N, X, Y, Z)`` over volume ``reference`` (the first with a
    b-value of at most 50 when left out) by mutual information.

    ``bvecs`` ``(N, 3)`` are directions in LPS patient axes, not in voxel axes as FSL writes them.
    ``kind`` is ``affine`` (motion and the linear part of eddy distortion, started from a rigid fit)
    or ``rigid`` (motion only). Intensities are interpolated, not scaled by the transform's Jacobian.
    """
    if series.ndim != 4 or not series.is_floating_point():
        raise ValueError("series must be real floating-point (N, X, Y, Z)")
    grid.check(series, "series")
    n = len(series)
    b = np.asarray(bvals, dtype=np.float64)
    g = np.asarray(bvecs, dtype=np.float64)
    if b.shape != (n,) or g.shape != (n, 3):
        raise ValueError(
            f"{n} volumes need bvals ({n},) and bvecs ({n}, 3), got {b.shape}, {g.shape}"
        )
    if kind not in ("rigid", "affine"):
        raise ValueError(f"kind must be 'rigid' or 'affine', got {kind!r}")
    if reference is None:
        low = np.flatnonzero(b <= 50)
        if not len(low):
            raise ValueError("no volume has a b-value of at most 50; give reference=")
        reference = int(low[0])
    if not 0 <= reference < n:
        raise ValueError(f"reference must be in [0, {n}), got {reference}")
    fixed = series[reference]
    matrices = np.tile(np.eye(4), (n, 1, 1))
    out = series.clone()
    for i in range(n):
        if i == reference:
            continue

        def fit(how: str, start: Any, moving: Any = series[i]) -> np.ndarray:
            return register(
                fixed, grid, moving, grid, kind=how, initial=start, levels=levels
            ).matrix

        matrix = fit("rigid", np.eye(4))
        if kind == "affine":
            matrix = fit("affine", matrix)
        matrices[i] = matrix
        out[i] = resample_to(series[i], grid, grid, matrix, interpolation=interpolation)
    return DiffusionCorrection(out, rotate_bvecs(g, matrices), matrices)
