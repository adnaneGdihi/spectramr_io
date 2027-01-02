"""Head motion of a functional series: one rigid transform per volume to a reference volume.

A volume is treated as one instant. Motion between the slices of a volume, the change of the
susceptibility distortion with the head's position and the effect of past positions on the steady
state all remain (Friston et al., Magn. Reson. Med. 1996).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.register import Level, register
from spectramr_io.spatial.resample import resample_to

__all__ = ["MotionCorrection", "correct_motion", "motion_parameters"]

#: Consecutive volumes are close, so the wide search of ``register`` is left out. The last level stays
#: blurred: a last level without blur was less accurate on 3 mm voxels. A scan cuts the head, and without
#: the margin the cut moved the fit by up to 0.5 mm.
LEVELS = (Level(4.0, 20_000, 15, 2.0, 12.0), Level(2.0, 60_000, 20, 0.5, 12.0))


@dataclass(frozen=True)
class MotionCorrection:
    """``series`` on the reference volume's positions; ``matrices (T, 4, 4)`` from reference to
    volume, in LPS mm; their ``parameters (T, 6)``, see :func:`motion_parameters`; and
    ``covered (X, Y, Z)``, the voxels that every volume holds (the others were filled with 0 at some
    time: leave them out of the analysis)."""

    series: Any
    matrices: np.ndarray
    parameters: Any
    covered: Any


def motion_parameters(matrices: Any, grid: Grid) -> np.ndarray:
    """``(T, 6)``, ``tx ty tz rx ry rz``: how far each rigid transform moves the centre of ``grid``
    along the LPS axes (mm), and its rotation vector (rad), as ``framewise_displacement`` takes
    them."""
    m = np.asarray(matrices, dtype=np.float64)
    if m.ndim != 3 or m.shape[1:] != (4, 4) or not np.isfinite(m).all():
        raise ValueError(f"matrices must be finite (T, 4, 4), got shape {m.shape}")
    r = m[:, :3, :3]
    if (
        not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-6)
        or (np.linalg.det(r) < 0).any()
    ):
        raise ValueError("matrices must be rigid")
    axis = (
        np.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], 1) / 2
    )
    sine = np.linalg.norm(axis, axis=1)
    angle = np.arctan2(sine, (np.trace(r, axis1=1, axis2=2) - 1) / 2)
    if (angle > 3).any():
        raise ValueError("a rotation of more than 170 degrees has no stable rotation vector")
    turn = axis * np.divide(angle, sine, out=np.ones_like(angle), where=sine > 1e-12)[:, None]
    return np.concatenate((r @ grid.centre + m[:, :3, 3] - grid.centre, turn), 1)


def correct_motion(
    series: Any,
    grid: Grid,
    *,
    reference: int | None = None,
    metric: str = "correlation",
    interpolation: str = "bspline",
    levels: tuple[Level, ...] = LEVELS,
) -> MotionCorrection:
    """Lays every volume of ``series (X, Y, Z, T)`` over volume ``reference`` (the middle one when
    left out). The fits run outwards from it, each started from its neighbour's result, so a jump of
    several mm between two volumes needs ``levels`` with a coarser start.

    ``metric`` is one of ``register``'s. The volumes share one contrast, where ``correlation`` is
    highest at the true position; mutual information can be higher at a small false turn.

    Neither order of slice timing and motion correction is exact when the head moves.
    """
    import torch

    if series.ndim != 4 or not series.is_floating_point():
        raise ValueError("series must be real floating-point (X, Y, Z, T)")
    volumes = series.movedim(-1, 0).contiguous()
    grid.check(volumes, "series")
    n = len(volumes)
    middle = n // 2 if reference is None else reference
    if not 0 <= middle < n:
        raise ValueError(f"reference must be in [0, {n}), got {reference}")
    matrices = np.tile(np.eye(4), (n, 1, 1))
    out = series.clone()
    ones = torch.ones_like(volumes[middle])
    covered = torch.ones_like(ones, dtype=torch.bool)
    for back, order in ((-1, range(middle + 1, n)), (1, range(middle - 1, -1, -1))):
        for i in order:
            matrices[i] = register(
                volumes[middle], grid, volumes[i], grid, kind="rigid", metric=metric,
                initial=matrices[i + back], levels=levels,
            ).matrix  # fmt: skip
            pair = torch.stack((volumes[i], ones))
            moved, inside = resample_to(pair, grid, grid, matrices[i], interpolation=interpolation)
            out[..., i] = moved
            covered &= inside > 0.5
    parameters = torch.as_tensor(motion_parameters(matrices, grid), device=series.device)
    return MotionCorrection(out, matrices, parameters, covered)
