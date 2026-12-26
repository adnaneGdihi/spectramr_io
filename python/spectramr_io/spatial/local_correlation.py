"""Local normalised cross-correlation of two volumes and its slope with the second one (Avants et al.,
Medical Image Analysis 2008). The square is taken, so a contrast may be inverted."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

__all__ = ["local_correlation"]

#: Added to each local variance, for images in [0, 1]: windows of noise alone then score near zero.
_FLOOR = 3e-4


def local_correlation(fixed: Any, radius: int) -> Callable[[Any], tuple[Any, Any]]:
    """For ``fixed`` ``(X, Y, Z)`` in [0, 1], a function of the moving volume that returns the
    squared correlation in the cube of ``2 radius + 1`` voxels about each voxel, and the slope of
    its sum with each moving value."""
    import torch.nn.functional as F

    def mean(x: Any) -> Any:
        x = x[None, None]
        for axis in range(3):  # one axis at a time: the cube's mean for a third of the work
            size, pad = [1, 1, 1], [0, 0, 0]
            size[axis], pad[axis] = 2 * radius + 1, radius
            x = F.avg_pool3d(x, size, 1, pad, count_include_pad=False)
        return x[0, 0]

    mf = mean(fixed)
    vf = (mean(fixed * fixed) - mf * mf).clamp(min=0) + _FLOOR

    def measure(moving: Any) -> tuple[Any, Any]:
        mm = mean(moving)
        vm = (mean(moving * moving) - mm * mm).clamp(min=0) + _FLOOR
        cov = mean(fixed * moving) - mf * mm
        value = cov * cov / (vf * vm)
        a, b = 2 * cov / (vf * vm), 2 * value / vm
        slope = fixed * mean(a) - mean(a * mf) - moving * mean(b) + mean(b * mm)
        return value, slope

    return measure
