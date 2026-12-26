"""Where the voxels of a volume are: size, origin, spacing and axes in LPS millimetres."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = ["Grid"]

_FLIP = np.diag([-1.0, -1.0, 1.0, 1.0])  # RAS <-> LPS


@dataclass(frozen=True)
class Grid:
    """``size`` voxels ``(X, Y, Z)`` and the ``4x4`` ``matrix`` from voxel index to LPS mm."""

    size: tuple[int, int, int]
    matrix: np.ndarray

    def __post_init__(self) -> None:
        m = np.array(self.matrix, dtype=np.float64)
        if len(self.size) != 3 or min(self.size) < 1:
            raise ValueError(f"size must be three positive integers, got {tuple(self.size)}")
        if m.shape != (4, 4) or not np.isfinite(m).all() or abs(np.linalg.det(m[:3, :3])) < 1e-12:
            raise ValueError("matrix must be a finite, invertible 4x4 matrix")
        m.setflags(write=False)
        object.__setattr__(self, "size", tuple(int(n) for n in self.size))
        object.__setattr__(self, "matrix", m)

    @classmethod
    def from_affine(cls, affine: Any, size: Sequence[int]) -> Grid:
        """The grid of a NIfTI volume of shape ``size`` with the RAS ``affine``."""
        return cls(tuple(size)[:3], _FLIP @ np.asarray(affine, dtype=np.float64))

    @property
    def affine(self) -> np.ndarray:
        """The RAS affine a NIfTI header holds."""
        return _FLIP @ self.matrix

    @property
    def spacing(self) -> np.ndarray:
        return np.linalg.norm(self.matrix[:3, :3], axis=0)

    @property
    def centre(self) -> np.ndarray:
        """The LPS point in the middle of the volume."""
        return self.points((np.array(self.size) - 1) / 2)

    def points(self, index: Any) -> np.ndarray:
        """LPS positions of voxel indices ``(..., 3)``."""
        return np.asarray(index) @ self.matrix[:3, :3].T + self.matrix[:3, 3]

    def with_spacing(self, spacing: float | Sequence[float]) -> Grid:
        """The same field of view, about the same centre, with voxels of ``spacing`` mm. An axis of
        one voxel is kept."""
        new = np.broadcast_to(np.asarray(spacing, dtype=np.float64), 3)
        if not (np.isfinite(new).all() and (new > 0).all()):
            raise ValueError(f"spacing must be positive, got {spacing}")
        old = self.spacing
        n = np.array(self.size)
        new = np.where(n == 1, old, new)
        size = np.maximum(np.floor(n * old / new + 1e-6), 1)
        m = self.matrix.copy()
        m[:3, :3] = m[:3, :3] / old * new
        m[:3, 3] = self.centre - m[:3, :3] @ ((size - 1) / 2)
        return Grid(tuple(int(v) for v in size), m)

    def floats(self, transform: Any = None) -> list[float]:
        """The 18 floats the resampling kernels take (size, origin, spacing, axes). ``transform``
        moves the grid: sampling an image on the moved grid is resampling it through
        ``transform``, on both backends."""
        m = self.matrix if transform is None else np.asarray(transform) @ self.matrix
        spacing = np.linalg.norm(m[:3, :3], axis=0)
        return [*map(float, self.size), *m[:3, 3], *spacing, *(m[:3, :3] / spacing).ravel()]

    def check(self, volume: Any, what: str, *, one: bool = False) -> None:
        """Raises unless ``volume`` is real, floating-point ``(..., X, Y, Z)`` of this grid's size;
        ``one`` allows no leading axes."""
        if not volume.is_floating_point() or (one and volume.ndim != 3):
            axes = "(X, Y, Z)" if one else "(..., X, Y, Z)"
            raise ValueError(f"{what} must be a real floating-point volume {axes}")
        if volume.ndim < 3 or tuple(volume.shape[-3:]) != self.size:
            raise ValueError(f"{what} has shape {tuple(volume.shape)}, its grid {self.size}")
