"""The passive shim of a Halbach magnet: a tray of small magnets that takes off what the array leaves. SIMULATED.

A discrete Halbach array of finite length is off by thousands of ppm over a head, mostly in the low orders. A built
magnet is measured and then shimmed with small magnets on a tray inside its bore. Here the moments of the tray, in the plane
across the bore, are the least-squares solution over a sphere, no larger than a magnet of the tray can be. The tray sits at a
distance, so it takes off what varies slowly and leaves the high orders; the result is again a field of dipoles.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

__all__ = ["PassiveShim"]

#: Points of the sphere along a diameter, and halvings of the search for the ridge.
_POINTS, _HALVINGS = 11, 40


@dataclass(frozen=True)
class PassiveShim:
    """``rings`` rings of ``magnets`` magnets at ``radius_mm`` inside the array, evenly over ``length_mm``, fitted over a sphere
    of ``sphere_mm`` about the isocentre. ``largest`` is the strongest of them, over a magnet of the array, and ``step`` the grading
    of their strengths (0: any strength). The defaults are assumptions but for ``largest``, which is set so that a linear shim
    leaves 170 ppm over a ball of 160 mm, what a map of a 49 mT scanner showed over a phantom of that size."""

    radius_mm: float = 135.0
    length_mm: float = 440.0
    rings: int = 9
    magnets: int = 24
    sphere_mm: float = 100.0
    largest: float = 0.5
    step: float = 0.0

    def __post_init__(self) -> None:
        for name in ("radius_mm", "length_mm", "sphere_mm", "largest"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0):
                raise ValueError(f"PassiveShim.{name} must be positive, got {v!r}")
        if self.sphere_mm > 0.85 * self.radius_mm:
            raise ValueError("PassiveShim.sphere_mm must stay within 0.85 of radius_mm")
        if self.rings < 1 or self.magnets < 4:
            raise ValueError("PassiveShim needs a ring and at least 4 magnets in it")
        if not 0 <= self.step <= self.largest:
            raise ValueError(f"PassiveShim.step must be in [0, largest], got {self.step!r}")

    def places(self) -> Any:
        """``(magnet, 3)`` mm."""
        z = (
            (np.arange(self.rings) - 0.5 * (self.rings - 1))
            * self.length_mm
            / max(self.rings - 1, 1)
        )
        angle = 2.0 * np.pi * np.arange(self.magnets) / self.magnets
        z, angle = (v.ravel() for v in np.meshgrid(z, angle, indexing="ij"))
        return np.stack([self.radius_mm * np.cos(angle), self.radius_mm * np.sin(angle), z], -1)


def _ball(radius_mm: float) -> Any:
    """``(point, 3)`` mm of a cubic grid in a sphere."""
    axis = np.linspace(-radius_mm, radius_mm, _POINTS)
    at = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    return at[np.square(at).sum(1) <= radius_mm**2 * (1.0 + 1e-9)]


def _field(at: Any, places: Any, moments: Any) -> Any:
    """``(point, 3)`` of dipoles, in ``mu0 / 4 pi`` per mm^3."""
    d = at[:, None] - places[None]
    r2 = np.square(d).sum(-1, keepdims=True)
    along = (moments * d).sum(-1, keepdims=True)
    return ((3.0 * along * d / r2 - moments) / r2**1.5).sum(1)


@lru_cache(maxsize=16)
def shim_dipoles(shim: PassiveShim, array: tuple[bytes, bytes]) -> tuple[Any, Any]:
    """Places ``(magnet, 3)`` in mm and moments, over those of the array, of the tray that ``shim`` puts into the magnets
    ``array``: their places and moments as the bytes of ``(magnet, 3)`` float64."""
    magnets, strengths = (np.frombuffer(v).reshape(-1, 3) for v in array)
    points, tray = _ball(shim.sphere_mm), shim.places()
    field = _field(points, magnets, strengths)
    size = np.linalg.norm(field.mean(0))
    axis = field.mean(0) / size
    # The part along the main field of moments along x, then along y.
    each = []
    for turn in np.eye(3)[:2]:
        d = points[:, None] - tray[None]
        r2 = np.square(d).sum(-1)
        each.append((3.0 * (d @ turn) * (d @ axis) / r2 - turn @ axis) / r2**1.5)
    rows, off = np.concatenate(each, 1) / size, (field @ axis) / size
    u, s, vt = np.linalg.svd(rows - rows.mean(0), full_matrices=False)
    seen = u.T @ (off - off.mean())

    def solved(ridge: float) -> Any:
        return -(vt.T * (s / (s**2 + (ridge * s[0]) ** 2))) @ seen

    low, high = 1e-6, 10.0
    for _ in range(_HALVINGS):
        middle = math.sqrt(low * high)
        fits = np.abs(solved(middle)).max() <= shim.largest
        low, high = (low, middle) if fits else (middle, high)
    found = solved(high)
    if shim.step:
        found = np.rint(found / shim.step) * shim.step
    x, y = found.reshape(2, -1)
    return tray, np.stack([x, y, 0.0 * x], -1)
