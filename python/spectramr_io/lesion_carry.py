"""A density of a resting patient read on the slices of that patient at any breathing or heartbeat
phase: the inverse of the displacement that moves the organ the lesion lies in.

The patient twin paints a moving organ from scratch at each phase, so it has no displacement field.
Each anatomy states here where a point of a phase was at rest, from the geometry its record holds at
rest (end-expiration, end-diastole) and at the phase: the liver and a womb move rigidly with their contents, the
wall of the left ventricle moves with its centre and keeps each point's share between the two walls
and its angle (the change of the walls' section towards the ventricle's ends is left out), and the
other anatomies do not move. SIMULATED. Runs on the device of its tensors.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

__all__ = ["REST_POINTS", "cell_positions", "rest_points", "sample_density"]


def cell_positions(cells: int, fov_mm: float, oversample: int, like: Any) -> Any:
    """Centres in mm of the ``cells`` object cells of one axis, as ``patient_twin`` places them."""
    import torch

    if cells % oversample:
        raise ValueError(f"cell_positions: {cells} cells are not {oversample} per pixel")
    matrix = cells // oversample
    pixel = fov_mm / matrix
    index = torch.arange(cells, device=like.device, dtype=torch.float32)
    return (index + 0.5) * (pixel / oversample) - (matrix // 2 + 0.5) * pixel


def _still(rest: Mapping, phase: Mapping, x: Any, y: Any, z: Any) -> tuple[Any, Any, Any]:
    return x, y, z


def _rigid(name: str) -> Callable:
    def move(rest: Mapping, phase: Mapping, x: Any, y: Any, z: Any) -> tuple[Any, Any, Any]:
        dx, dy, dz = (b - a for a, b in zip(rest[name], phase[name], strict=True))
        return x - dx, y - dy, z - dz

    return move


def _ventricle(rest: Mapping, phase: Mapping, x: Any, y: Any, z: Any) -> tuple[Any, Any, Any]:
    import torch

    (ax, ay, az), (bx, by, bz) = rest["lv_centre_mm"], phase["lv_centre_mm"]
    u, v = x - bx, y - by
    if "heart" in phase:
        from spectramr_io.heart_function import wall_radii

        u, v, dz = torch.broadcast_tensors(u, v, torch.as_tensor(z - bz, device=u.device))
        angle = torch.atan2(v, u)
        in0, out0 = wall_radii(phase["heart"], "rest", angle, dz)
        in1, out1 = wall_radii(phase["heart"], "now", angle, dz)
    else:
        (in0, out0), (in1, out1) = rest["lv_radii_mm"], phase["lv_radii_mm"]
    r = torch.sqrt(u * u + v * v)
    wall = in0 + (r - in1) * ((out0 - in0) / (out1 - in1))
    was = torch.where(r < in1, r * (in0 / in1), torch.where(r > out1, r + (out0 - out1), wall))
    scale = was / r.clamp_min(1e-9)
    return ax + u * scale, ay + v * scale, z + (az - bz)


#: anatomy to ``(rest record, phase record, x, y, z) -> where (x, y, z) was at rest``, mm.
REST_POINTS: dict[str, Callable] = {
    "abdomen": _rigid("liver_centre_mm"),
    "brain": _still,
    "breast": _still,
    "female_pelvis": _still,
    "fetus": _rigid("uterus_centre_mm"),
    "heart": _ventricle,
    "hip": _still,
    "lumbar_spine": _still,
    "neck": _still,
    "prostate": _still,
    "shoulder": _still,
    "thorax": _rigid("lv_centre_mm"),
}


def rest_points(rest: Mapping, phase: Mapping, x: Any, y: Any, z: Any) -> tuple[Any, Any, Any]:
    """Where the points ``(x, y, z)`` of the patient of the record ``phase`` were in that of the
    record ``rest``."""
    anatomy = rest["anatomy"]
    if anatomy not in REST_POINTS:
        raise ValueError(
            f"lesion_carry: no displacement of anatomy {anatomy!r}; known {sorted(REST_POINTS)}"
        )
    return REST_POINTS[anatomy](rest, phase, x, y, z)


def sample_density(
    density: Any, origin_mm: Sequence[float], spacing_mm: Sequence[float], x: Any, y: Any, z: Any
) -> Any:
    """``density`` ``(z, y, x)``, whose cell ``(0, 0, 0)`` is at ``origin_mm`` ``(z, y, x)``, linearly
    interpolated at ``(x, y, z)`` (broadcast together), and 0 outside it."""
    import torch

    if density.ndim != 3 or min(density.shape) < 2:
        raise ValueError(f"sample_density needs (z, y, x) of 2 or more, got {tuple(density.shape)}")
    x, y, z = torch.broadcast_tensors(x, y, z)
    at = [
        2 * (p - o) / (h * (n - 1)) - 1
        for p, o, h, n in zip((z, y, x), origin_mm, spacing_mm, density.shape, strict=True)
    ]
    grid = torch.stack([at[2], at[1], at[0]], -1).reshape(1, -1, 1, 1, 3)
    out = torch.nn.functional.grid_sample(
        density[None, None].float(), grid.float(), padding_mode="zeros", align_corners=True
    )
    return out.reshape(x.shape)
