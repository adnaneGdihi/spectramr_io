"""Defacing by a geometric rule: what lies in front of and below the brain is removed.

A plane with its normal pointing forward and down is laid against the brain mask and moved out by a
margin; every voxel beyond it is cleared. No atlas and no registration are used. It is not a
certified anonymisation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io import dispatch
from spectramr_io.dispatch import exact_products
from spectramr_io.spatial.brain import brain_mask
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.sampling import voxel_points

__all__ = ["DEFACE", "Defaced", "deface", "deface_run"]

#: The op's row in ``coverage.TENSOR_OPS``.
DEFACE = "cleanup:deface"


@dataclass(frozen=True)
class Defaced:
    """The volume with the face cleared, and the boolean ``(X, Y, Z)`` mask of what was cleared."""

    image: Any
    removed: Any


def deface_run(
    volume: Any, brain: Any, *, grid: Grid, margin_mm: float, angle_deg: float, fill: float,
    frame: tuple[int, int] | None = None,
) -> Defaced:  # fmt: skip
    """The entry of ``cleanup:deface`` on both backends: torch on the volume's device."""
    import torch

    angle = math.radians(angle_deg)
    # LPS: forward is -y and down is -z.
    normal = torch.tensor(
        [0.0, -math.cos(angle), -math.sin(angle)], dtype=torch.float32, device=volume.device
    )
    with exact_products(volume):
        height = voxel_points(grid, volume, grid.centre) @ normal
    reach = torch.where(brain, height, -torch.inf).max()
    if not torch.isfinite(reach):  # one host read
        raise ValueError(f"{DEFACE}: the brain mask is empty")
    removed = (height > reach + margin_mm) & ~brain
    return Defaced(torch.where(removed, fill, volume.detach()).to(volume.dtype), removed)


def deface(
    volume: Any,
    grid: Grid,
    brain: Any = None,
    *,
    margin_mm: float = 5.0,
    angle_deg: float = 20.0,
    fill: float = 0.0,
) -> Defaced:
    """Removes the face of a head volume ``(..., X, Y, Z)`` with ``brain``, a boolean ``(X, Y, Z)``
    mask (``spatial.brain_mask`` of a 3-D volume when left out).

    The plane's normal points forward, tilted ``angle_deg`` downwards, in the patient directions of
    ``grid``: the header must be right and the head roughly upright. It touches the mask and is moved
    ``margin_mm`` further out, so no voxel of the mask is removed. Ears and the back of the head are
    left, and a face can often still be recognised in what remains: this is not a certified
    anonymisation, so look at the result before sharing it.
    """
    grid.check(volume, "volume")
    if brain is None:
        if volume.ndim != 3:
            raise ValueError("give brain= for a volume with leading axes")
        brain = brain_mask(volume, grid)
    if brain.dtype.is_floating_point or tuple(brain.shape) != grid.size:
        raise ValueError(f"brain must be a boolean volume of shape {grid.size}")
    if brain.device != volume.device:
        raise ValueError(f"brain on {brain.device} for a volume on {volume.device}")
    if not (margin_mm >= 0 and 0 <= angle_deg < 90):
        raise ValueError("margin_mm must be >= 0 and angle_deg in [0, 90)")
    return dispatch.op(
        DEFACE, volume, brain.bool(), grid=grid, margin_mm=float(margin_mm),
        angle_deg=float(angle_deg), fill=float(fill),
    )  # fmt: skip
