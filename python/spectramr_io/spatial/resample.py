"""One resampling call: an image, the grid it is on, the grid wanted and an optional transform."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io import dispatch
from spectramr_io.spatial.grid import Grid
from spectramr_io.spatial.matrices import as_matrix

__all__ = ["resample_to"]


def resample_to(
    image: Any,
    grid: Grid,
    reference: Grid,
    transform: Any = None,
    *,
    displacement: Any = None,
    interpolation: str = "linear",
    default: float = 0.0,
) -> Any:
    """``image`` ``(..., X, Y, Z)`` on ``grid``, resampled onto ``reference``.

    ``transform`` is the ``4x4`` matrix from a point of ``reference`` to a point of ``image``, as
    ``register`` returns it. ``displacement`` ``(3, *reference.size)`` in mm is added to the
    reference point first, as ``register_deformable`` returns it; it takes ``linear`` and
    ``nearest``. ``interpolation`` is ``linear``, ``nearest`` or ``bspline``; use ``nearest`` for
    labels. Points outside the image get ``default``. No smoothing is applied before a coarser
    grid is sampled.
    """
    grid.check(image, "image")
    if not math.isfinite(default):
        raise ValueError(f"default must be finite, got {default}")
    matrix = as_matrix(transform)
    flat = image.reshape(1, -1, *grid.size)
    if displacement is not None:
        from spectramr_io.spatial.sampling import warp_field

        out = warp_field(
            flat[0],
            grid,
            reference,
            matrix,
            displacement,
            interpolation=interpolation,
            default=default,
        )
    else:
        # The device kernels fill with zero only, so another value is moved to zero and back.
        shift = float(default) if image.device.type == "cuda" else 0.0
        out = dispatch.op(
            "resample:grid",
            flat - shift if shift else flat,
            src_grid=grid.floats(),
            dst_grid=reference.floats(matrix),
            interpolation=interpolation,
            default=float(default) - shift,
        )
        out = out + shift if shift else out
    return out.reshape(*image.shape[:-3], *reference.size)
