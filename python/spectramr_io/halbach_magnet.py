"""The static field of a Halbach magnet for low field, and what its temperature does to it. SIMULATED.

A discrete Halbach array of the first order: rings of small magnets around a bore along z, each a
point dipole whose moment turns twice as fast as its place, so that the field in the bore points
across it. The map is ``gamma (|B| - B_centre)`` of the sum over all dipoles. Its shape comes from the
finite length, the finite number of magnets and the scatter of their strengths and directions; its
size is set by the field of the scanner, not by a remanence. ``shim`` is a passive one, of small magnets in the bore; the
shim coils are ``prescan``'s.

Cells beyond 0.85 of the radius of the (shim) magnets, where no patient lies, take the field at that radius.

Left out: the extension of a magnet, its permeability, iron, and temperatures that differ between
the magnets, which change the shape of the map and not only its size.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.passive_shim import PassiveShim, shim_dipoles
from spectramr_io.scanner_line_terms import FieldDrift

__all__ = ["NDFEB_PPM_PER_C", "SHIMMED_HEAD", "HalbachMagnet", "halbach_b0", "temperature_drift"]

#: Change of the field of neodymium magnets, ppm per degree. Status ``source``: Huang, Leong and Wu,
#: ISMRM 2022, abstract 4374, which gives -300 for samarium-cobalt.
NDFEB_PPM_PER_C = -1400.0
#: Share of ``radius_mm`` that is open; cells further out take the field at that radius.
_BORE = 0.85


@dataclass(frozen=True)
class HalbachMagnet:
    """``rings`` rings of ``magnets`` magnets at ``radius_mm``, evenly over ``length_mm``. ``strength_spread``
    is the relative standard deviation of the moments and ``angle_spread_deg`` that of their direction in the
    plane, drawn from ``seed``. ``shim`` puts the tray of a ``PassiveShim`` into the bore, fitted to this very magnet. The defaults
    are assumptions for a bore of a head."""

    radius_mm: float = 155.0
    length_mm: float = 500.0
    rings: int = 23
    magnets: int = 50
    strength_spread: float = 0.0
    angle_spread_deg: float = 0.0
    seed: int | None = None
    ppm_per_c: float = NDFEB_PPM_PER_C
    shim: PassiveShim | None = None

    def __post_init__(self) -> None:
        for name in ("radius_mm", "length_mm"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"HalbachMagnet.{name} must be positive, got {v!r}")
        if self.rings < 1 or self.magnets < 4:
            raise ValueError("HalbachMagnet needs a ring and at least 4 magnets in it")
        if not 0 <= self.strength_spread < 0.3 or not 0 <= self.angle_spread_deg < 30:
            raise ValueError(
                "HalbachMagnet: strength_spread must be in [0, 0.3), angle_spread_deg in [0, 30)"
            )
        if (self.strength_spread or self.angle_spread_deg) and self.seed is None:
            raise ValueError("HalbachMagnet: a spread of the magnets needs a seed")
        if self.shim is not None and not isinstance(self.shim, PassiveShim):
            raise TypeError(f"HalbachMagnet.shim must be a PassiveShim, got {self.shim!r}")
        if self.shim is not None and self.shim.radius_mm > 0.95 * self.radius_mm:
            raise ValueError("HalbachMagnet.shim must lie within 0.95 of radius_mm")
        if not math.isfinite(self.ppm_per_c):
            raise ValueError(f"HalbachMagnet.ppm_per_c must be finite, got {self.ppm_per_c!r}")


#: The array with magnets that scatter by 1 %, shimmed: 170 ppm over a ball of 160 mm where the default leaves 4600.
SHIMMED_HEAD = HalbachMagnet(strength_spread=0.01, seed=1, shim=PassiveShim())


def _dipoles(magnet: HalbachMagnet, b0_axis: str) -> tuple[Any, Any]:
    """Places in mm and moments of all magnets, ``(ring, magnet, 3)`` float64."""
    import numpy as np

    n, count = magnet.rings, magnet.magnets
    z = (np.arange(n) - 0.5 * (n - 1)) * (magnet.length_mm / max(n - 1, 1))
    angle = np.broadcast_to(2.0 * np.pi * np.arange(count) / count, (n, count))
    turn = 2.0 * angle - (0.0 if b0_axis == "x" else 0.5 * np.pi)
    size = np.ones((n, count))
    if magnet.seed is not None:
        rng = np.random.default_rng(magnet.seed)
        size = size + magnet.strength_spread * rng.standard_normal((n, count))
        turn = turn + math.radians(magnet.angle_spread_deg) * rng.standard_normal((n, count))
    at = [
        magnet.radius_mm * np.cos(angle),
        magnet.radius_mm * np.sin(angle),
        z[:, None] + 0 * angle,
    ]
    return np.stack(at, -1), np.stack([size * np.cos(turn), size * np.sin(turn), 0 * turn], -1)


def dipole_field(where: Any, magnet: HalbachMagnet, b0_axis: str) -> Any:
    """``(3, ...)`` field at ``where`` ``(3, ...)`` mm of moments of 1, in ``mu0 / 4 pi`` per mm^3."""
    import numpy as np
    import torch

    points = where.to(torch.float64).flatten(1).clone()
    size = points[:2].square().sum(0).sqrt()
    # The corners of an image reach the magnets, where a point dipole has no finite field.
    open_mm = _BORE * (magnet.radius_mm if magnet.shim is None else magnet.shim.radius_mm)
    points[:2] *= (open_mm / size.clamp_min(1e-9)).clamp(max=1.0)
    out = torch.zeros_like(points)
    array = _dipoles(magnet, b0_axis)
    rings = list(zip(*array, strict=True))
    if magnet.shim is not None:
        places, moments = (np.ascontiguousarray(v).tobytes() for v in array)
        tray = shim_dipoles(magnet.shim, (places, moments))
        rings += zip(*(np.split(v, magnet.shim.rings) for v in tray), strict=True)
    for places, moments in rings:
        p, m = (torch.as_tensor(v, device=points.device) for v in (places, moments))
        d = points[None] - p[:, :, None]
        r2 = d.square().sum(1, keepdim=True)
        along = (m[:, :, None] * d).sum(1, keepdim=True)
        out += ((3.0 * along * d / r2 - m[:, :, None]) / r2**1.5).sum(0)
    return out.view(where.shape)


def halbach_b0(
    where: Any, magnet: HalbachMagnet, *, field_t: float, b0_axis: str = "x", warmer_c: float = 0.0
) -> Any:
    """Off-resonance in Hz (float32) at ``where`` ``(3, ...)`` mm, for ``ScannerCondition.b0_hz`` with
    the same ``b0_axis``. It is 0 at the isocentre for a magnet at the temperature the scanner was
    tuned at; ``warmer_c`` degrees more scale the whole field by ``ppm_per_c``."""
    import torch

    if b0_axis not in ("x", "y"):
        raise ValueError(f"halbach: b0_axis must be 'x' or 'y', across the bore, got {b0_axis!r}")
    if not (math.isfinite(field_t) and field_t > 0 and math.isfinite(warmer_c)):
        raise ValueError(f"halbach: needs a positive field_t and a finite warmer_c, got {field_t}")
    centre = dipole_field(where.new_zeros((3, 1)), magnet, b0_axis).norm()
    relative = dipole_field(where, magnet, b0_axis).norm(dim=0) / centre
    warm = 1.0 + 1e-6 * magnet.ppm_per_c * warmer_c
    return (GAMMA_HZ_PER_T * float(field_t) * (warm * relative - 1.0)).to(torch.float32)


def temperature_drift(
    field_t: float, *, c_per_s: float = 0.0, settling_c: Sequence[tuple[float, float]] = (),
    ppm_per_c: float = NDFEB_PPM_PER_C,
) -> FieldDrift:  # fmt: skip
    """The ``FieldDrift`` of a magnet that warms by ``c_per_s`` degrees per second and by the terms
    ``(degrees, tau_s)`` of ``settling_c``, at the isocentre."""
    hz_per_c = GAMMA_HZ_PER_T * float(field_t) * ppm_per_c * 1e-6
    return FieldDrift(hz_per_c * c_per_s, tuple((hz_per_c * c, tau) for c, tau in settling_c))
