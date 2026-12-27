"""Linear and nearest samples of a volume at any positions, with ITK's rule for the border: a point
up to half a voxel outside the outer voxel centres takes the border value, a point beyond it is
outside. In torch operations, on the device of the volume."""

from __future__ import annotations

from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.exact_gradient import exactly
from spectramr_io.spatial.grid import Grid

__all__ = ["index_points", "sample", "to_index", "voxel_points", "warp_field"]


def _tensor(a: np.ndarray, like: Any) -> Any:
    import torch

    return torch.as_tensor(np.array(a), dtype=torch.float32, device=like.device)


def sample(volume: Any, index: Any, *, mode: str = "linear") -> tuple[Any, Any]:
    """``(values, inside)`` of ``volume`` ``(C, X, Y, Z)`` at voxel positions ``index``
    ``(..., 3)``: values ``(C, ...)`` and a boolean ``(...)``."""
    import torch
    import torch.nn.functional as F

    if mode not in ("linear", "nearest"):
        raise ValueError(f"interpolation at free positions is 'linear' or 'nearest', got {mode!r}")
    size = torch.tensor(volume.shape[1:], dtype=index.dtype, device=index.device)
    inside = ((index >= -0.5) & (index < size - 0.5)).all(-1)
    at = (2 * index / (size - 1).clamp(min=1) - 1).flip(-1).reshape(1, 1, 1, -1, 3)
    values = F.grid_sample(
        volume[None], at.to(volume.dtype), {"linear": "bilinear"}.get(mode, mode), "border", True
    )
    return values.reshape(volume.shape[0], *index.shape[:-1]), inside


def index_points(grid: Grid, like: Any) -> Any:
    """Every voxel index of ``grid`` as float32 ``(X, Y, Z, 3)``."""
    import torch

    axes = [torch.arange(n, dtype=torch.float32, device=like.device) for n in grid.size]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)


def voxel_points(grid: Grid, like: Any, centre: np.ndarray) -> Any:
    """LPS mm of every voxel relative to ``centre``, float32 ``(X, Y, Z, 3)``."""
    m = grid.matrix
    turn, shift = _tensor(m[:3, :3].T, like), _tensor(m[:3, 3] - centre, like)
    with exact_products(like):
        return index_points(grid, like) @ turn + shift


def to_index(points: Any, grid: Grid, transform: np.ndarray, centre: np.ndarray) -> Any:
    """Voxel positions in ``grid`` of ``transform`` applied to ``points`` ``(..., 3)`` given
    relative to ``centre``. The matrices are combined in float64."""
    m = np.linalg.inv(grid.matrix) @ transform
    shift = m[:3, :3] @ centre + m[:3, 3]
    turn = _tensor(m[:3, :3].T, points)
    return exactly(lambda x: x @ turn, points) + _tensor(shift, points)


def warp_field(
    image: Any, grid: Grid, reference: Grid, transform: np.ndarray, displacement: Any,
    *, interpolation: str, default: float,
) -> Any:  # fmt: skip
    """``image`` ``(C, X, Y, Z)`` sampled at ``transform(x + displacement(x))`` for each voxel ``x``
    of ``reference``."""
    import torch

    if tuple(displacement.shape) != (3, *reference.size):
        raise ValueError(
            f"displacement must be (3, {', '.join(map(str, reference.size))}), "
            f"got {tuple(displacement.shape)}"
        )
    if displacement.device != image.device:
        raise ValueError(f"displacement on {displacement.device} for an image on {image.device}")
    c = reference.centre
    points = voxel_points(reference, image, c) + displacement.movedim(0, -1).float()
    values, inside = sample(image, to_index(points, grid, transform, c), mode=interpolation)
    return torch.where(inside, values, torch.as_tensor(default, dtype=values.dtype))
