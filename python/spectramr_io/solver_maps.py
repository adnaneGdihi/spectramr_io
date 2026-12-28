"""Coil maps of an electromagnetic solver, read from a file and checked, for fields above 1.5 T where
``scanner_fields.coil_maps`` stops and ``dielectric_maps`` is a cylinder. SIMULATED.

The file is an ``.npz`` (``numpy.savez``) without pickled objects:

============== ===================== ==========================================================
key            shape                 content
============== ===================== ==========================================================
frequency_mhz  scalar                the frequency that was solved for
x_mm y_mm z_mm ``(nx,)`` and so on   evenly spaced, rising; the scanner's axes, isocentre at 0
b1_minus       ``(coil, nz, ny, nx)``  complex receive field ``B_x - i B_y`` for B0 along z
b1_plus        ``(nz, ny, nx)``      optional, complex transmit field of the volume coil
============== ===================== ==========================================================

Every solver has its own export and phase convention, so the caller converts to this layout;
``conjugate=True`` is for fields computed with the time factor ``exp(-i w t)``.
"""

from __future__ import annotations

from os import PathLike
from typing import Any

from spectramr_io.nuclei import GAMMA_HZ_PER_T

__all__ = ["solver_maps"]

#: Relative distance from the proton frequency above which a file is of another field.
_OFF = 0.03
_AXES = ("z_mm", "y_mm", "x_mm")


def _axis(name: str, values: Any) -> Any:
    import numpy as np

    v = np.asarray(values, dtype=np.float64)
    if v.ndim != 1 or v.size < 2 or not np.isfinite(v).all():
        raise ValueError(f"solver_maps: {name} must hold at least two finite places")
    step = np.diff(v)
    if not (step > 0).all() or not np.allclose(step, step.mean(), rtol=1e-3):
        raise ValueError(f"solver_maps: {name} must rise in even steps; resample the export")
    return v


def _read(path: str | PathLike[str], field_t: float) -> tuple[list[Any], Any, Any]:
    import numpy as np

    with np.load(path, allow_pickle=False) as file:
        if missing := sorted({"frequency_mhz", "b1_minus", *_AXES} - set(file.files)):
            raise ValueError(f"solver_maps: the file has no {', '.join(missing)}")
        axes = [_axis(n, file[n]) for n in _AXES]
        frequency = float(file["frequency_mhz"])
        minus = file["b1_minus"]
        plus = file["b1_plus"] if "b1_plus" in file.files else None
    want = GAMMA_HZ_PER_T * 1e-6 * field_t
    if not abs(frequency - want) <= _OFF * want:
        raise ValueError(
            f"solver_maps: the file is of {frequency:.1f} MHz, protons at {field_t} T have {want:.1f}"
        )
    shape = tuple(len(v) for v in axes)
    if minus.ndim != 4 or minus.shape[1:] != shape or not len(minus):
        raise ValueError(f"solver_maps: b1_minus must be (coil, {shape}), got {minus.shape}")
    if plus is not None and plus.shape != shape:
        raise ValueError(f"solver_maps: b1_plus must be {shape}, got {plus.shape}")
    for name, field in (("b1_minus", minus), ("b1_plus", plus)):
        if field is not None and not (np.iscomplexobj(field) and np.isfinite(field).all()):
            raise ValueError(f"solver_maps: {name} must be complex and finite")
    return axes, minus, plus


def _sampled(field: Any, axes: list[Any], where: Any) -> Any:
    """``field`` ``(n, nz, ny, nx)`` trilinear at ``where`` ``(3, ...)`` mm: ``(n, ...)`` complex128."""
    import torch

    at = where.to(torch.float64).flatten(1).flip(0)
    unit = []
    for v, axis in zip(at, axes, strict=True):
        low, high = float(axis[0]), float(axis[-1])
        slack = 1e-6 * (high - low)
        if not bool(((v >= low - slack) & (v <= high + slack)).all()):
            raise ValueError(
                "solver_maps: the object grid reaches beyond the solved volume; solve a larger one"
            )
        unit.append(2.0 * (v - low) / (high - low) - 1.0)
    points = torch.stack(unit[::-1], -1)[None, None, None]
    parts = torch.view_as_real(torch.as_tensor(field, device=where.device).to(torch.complex128))
    out = torch.nn.functional.grid_sample(
        parts.movedim(-1, 1).flatten(0, 1)[None], points, mode="bilinear", padding_mode="border", align_corners=True,
    )  # fmt: skip
    out = out[0, :, 0, 0].unflatten(0, (-1, 2)).movedim(1, -1).contiguous()
    return torch.view_as_complex(out).view(-1, *where.shape[1:])


def solver_maps(
    path: str | PathLike[str], where: Any, *, field_t: float, conjugate: bool = False
) -> tuple[Any, Any]:
    """``(coil_maps, b1_scale)`` at ``where`` ``(3, ...)`` mm (``scanner_fields.positions``) on its device.

    ``coil_maps`` ``(coil, ...)`` complex64 have a root sum of squares of 1 in the mean over the grid, the
    level that ``scan`` and ``play`` assume, so solve the coils for equal currents. ``b1_scale``
    float32 is ``|b1_plus|`` over its mean over the grid, or None without it."""
    import torch

    axes, minus, plus = _read(path, float(field_t))
    maps = _sampled(minus, axes, where)
    level = maps.abs().square().sum(0).sqrt().mean()
    if not float(level) > 0:
        raise ValueError("solver_maps: b1_minus is 0 all over the object grid")
    maps = (maps.conj().resolve_conj() if conjugate else maps) / level
    if plus is None:
        return maps.to(torch.complex64), None
    size = _sampled(plus[None], axes, where)[0].abs()
    if not float(size.mean()) > 0:
        raise ValueError("solver_maps: b1_plus is 0 all over the object grid")
    return maps.to(torch.complex64), (size / size.mean()).to(torch.float32)
