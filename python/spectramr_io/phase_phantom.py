"""A phantom of known susceptibility: balls and tubes in a bath of water, and the field they make. SIMULATED.

The field of a ball and of an endless tube has a closed form, so the off-resonance is known in every cell without a
convolution (``patient_susceptibility.susceptibility_field`` is that of any other shape). With ``X`` the susceptibility
over water, ``a`` the radius and ``t`` the angle to the static field, the relative shift (sphere of Lorentz taken off) is

* ball: 0 inside, ``X / 3 (a / r)^3 (3 cos^2 t - 1)`` outside;
* tube along z, ``t`` the angle of B0 to z: ``X / 6 (3 cos^2 t - 1)`` inside, ``X / 2 (a / r)^2 sin^2 t cos 2p`` outside,
  ``p`` the angle about z from the part of B0 across it.

Shifts add up, which holds to first order in ``X``. The bath makes none: a ball of water has no field inside, and a real
container has one that the shim of the scanner mostly removes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.patient_field import carry_b0
from spectramr_io.patient_susceptibility import WATER_PPM
from spectramr_io.scanner_fields import positions
from spectramr_io.tissue_maps import TissueMaps
from spectramr_io.vial_phantom import Vial, vial_phantom

__all__ = ["AIR_OVER_WATER_PPM", "Inclusion", "draw_inclusions", "inclusion_field", "phase_phantom"]

#: Susceptibility of air over that of water.
AIR_OVER_WATER_PPM = -WATER_PPM
#: Part of the radius of the bath that inclusions keep clear at its rim, and tries to place one.
_RIM, _TRIES = 0.08, 200


@dataclass(frozen=True)
class Inclusion:
    """``vial`` is its disc in the slice, with its tissue values. A ball is cut through its centre."""

    vial: Vial
    chi_ppm: float
    shape: Literal["ball", "tube"] = "ball"

    def __post_init__(self) -> None:
        if self.shape not in ("ball", "tube"):
            raise ValueError(f"shape must be 'ball' or 'tube', got {self.shape!r}")
        if not math.isfinite(self.chi_ppm):
            raise ValueError(f"chi_ppm must be finite, got {self.chi_ppm}")


def inclusion_field(
    where_mm: Any, inclusions: Sequence[Inclusion], b0: Sequence[float] = (0.0, 0.0, 1.0)
) -> Any:
    """The shift in ppm at ``where_mm`` ``(3, ...)``, x, y, z with the slice of the inclusions at z = 0, float64.
    ``b0`` is the direction ``(x, y, z)`` of the static field."""
    import torch

    size = math.sqrt(math.sumprod(b0, b0))
    if len(b0) != 3 or not size > 0:
        raise ValueError(f"b0 must be a direction (x, y, z), got {b0!r}")
    bx, by, bz = (v / size for v in b0)
    x, y, z = where_mm.double()
    out = torch.zeros_like(x)
    for body in inclusions:
        (cy, cx), a2 = body.vial.centre_mm, body.vial.radius_mm**2
        dx, dy = x - cx, y - cy
        r2 = (dx * dx + dy * dy).clamp_min(1e-12)
        across = bx * dx + by * dy
        if body.shape == "ball":
            r2 = r2 + z * z
            near = a2 / r2
            cos2 = (across + bz * z).square() / r2
            outside = body.chi_ppm / 3.0 * near * near.sqrt() * (3.0 * cos2 - 1.0)
            inside = 0.0
        else:
            # sin^2 t cos 2p = 2 (n . r)^2 / r^2 - sin^2 t, n the part of B0 across the tube.
            turned = 2.0 * across.square() / r2 - (bx * bx + by * by)
            outside = body.chi_ppm / 2.0 * (a2 / r2) * turned
            inside = body.chi_ppm / 6.0 * (3.0 * bz * bz - 1.0)
        out += torch.where(r2 <= a2, inside, outside)
    return out


def phase_phantom(
    bath: Vial,
    inclusions: Sequence[Inclusion],
    *,
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    slice_mm: float,
    field_t: float,
    b0: Sequence[float] = (0.0, 0.0, 1.0),
    oversample: int = 2,
    device: Any = "cpu",
) -> TissueMaps:
    """The slice as ``TissueMaps`` whose ``b0_hz`` is the field of the ``inclusions``, which goes with it."""
    inclusions = list(inclusions)
    maps = vial_phantom(
        [bath, *(i.vial for i in inclusions)], matrix=matrix, fov_mm=fov_mm, slice_mm=slice_mm,
        field_t=field_t, oversample=oversample, device=device,
    )  # fmt: skip
    where = positions(tuple(maps.pd.shape), matrix, fov_mm, device=device)
    shift = inclusion_field(where, inclusions, b0) * (GAMMA_MHZ_T * float(field_t))
    maps.record["inclusions"] = [
        {"name": i.vial.name, "chi_ppm": i.chi_ppm, "shape": i.shape} for i in inclusions
    ]
    return carry_b0(maps, shift)


def draw_inclusions(
    seed: int,
    *,
    fov_mm: tuple[float, float],
    count: tuple[int, int] = (3, 9),
    chi_ppm: tuple[float, float] = (-1.0, 1.0),
    radius_mm: tuple[float, float] = (5.0, 14.0),
    air_share: float = 0.5,
    tube_share: float = 0.5,
) -> tuple[Vial, list[Inclusion]]:
    """A bath and inclusions that do not touch, all drawn from ``seed``. ``air_share`` is the chance of one bubble of air,
    ``tube_share`` that of an inclusion to be a tube. One that finds no room is left out. The ranges of T1, T2 and density
    (water doped to between 200 and 1800 ms) are assumptions."""
    for name, (low, high) in {"count": count, "radius_mm": radius_mm, "chi_ppm": chi_ppm}.items():
        if not low <= high or (name != "chi_ppm" and low < 0):
            raise ValueError(f"{name} must be an ordered range of at least 0, got {(low, high)}")
    if not (0.0 <= air_share <= 1.0 and 0.0 <= tube_share <= 1.0):
        raise ValueError(
            f"air_share and tube_share must lie in [0, 1], got {air_share}, {tube_share}"
        )
    gen = np.random.default_rng(seed)
    half = 0.5 * min(fov_mm)
    size = float(gen.uniform(0.65, 0.88)) * half
    centre = gen.uniform(-1.0, 1.0, 2) * 0.5 * (0.95 * half - size)
    bath = Vial("bath", (float(centre[0]), float(centre[1])), size, 1500.0, 150.0, 0.9)
    wanted = [
        (float(gen.uniform(*radius_mm)), False) for _ in range(gen.integers(count[0], count[1] + 1))
    ]
    if gen.random() < air_share:
        wanted.insert(0, (float(gen.uniform(0.5, 1.0)) * radius_mm[0], True))
    out: list[Inclusion] = []
    for k, (r, air) in enumerate(wanted):
        for _ in range(_TRIES):
            at = centre + gen.uniform(-size, size, 2)
            if math.dist(at, centre) + r > (1.0 - _RIM) * size:
                continue
            if all(math.dist(at, o.vial.centre_mm) > 1.1 * (r + o.vial.radius_mm) for o in out):
                break
        else:
            continue
        place, name = (float(at[0]), float(at[1])), "air" if air else f"vial_{k}"
        t1, t2, pd = gen.uniform((200.0, 40.0, 0.6), (1800.0, 150.0, 1.0)).tolist()
        shape, chi = "ball", AIR_OVER_WATER_PPM
        if air:
            pd = 0.0
        else:
            shape = "tube" if gen.random() < tube_share else "ball"
            chi = float(gen.uniform(*chi_ppm))
        out.append(Inclusion(Vial(name, place, r, t1, t2, pd), chi, shape))
    return bath, out
