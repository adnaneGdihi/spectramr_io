"""Metal implants as solids: their shapes, their metals and a few simple devices.

A device is a handful of balls, rods and cups with the size of the real thing, not a product's
drawing. Every length is an assumption. Coordinates are those of the patient twin, in mm: x the column,
y the row, z the slice axis. SIMULATED; no statement about the safety of an implant in a scanner.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "IMPLANTS",
    "METALS",
    "TISSUE_PPM",
    "Ball",
    "Cup",
    "Implant",
    "Metal",
    "Rod",
    "implant",
]


@dataclass(frozen=True)
class Metal:
    """Volume susceptibility in ppm, taken as independent of the field, and where it is from."""

    ppm: float
    status: str
    reference: str = ""


_KESKIN = "Keskin 2025, doi:10.1002/mrm.70163"
#: Steel is that of a non-magnetic (austenitic) grade, which cold work makes several times larger; a
#: ferromagnetic steel is not described by a susceptibility and must not enter a scanner.
METALS = {
    "titanium": Metal(182.0, "source", _KESKIN),
    "cobalt_chromium": Metal(900.0, "source", _KESKIN),
    "stainless_steel": Metal(6000.0, "assumption"),
    "platinum": Metal(280.0, "assumption"),
}
#: Susceptibility of tissue and water (Keskin 2025), which the implant displaces.
TISSUE_PPM = -9.05

Point = tuple[float, float, float]


def _minus(where: Any, at: Point) -> Any:
    return where - where.new_tensor(at).reshape(3, *[1] * (where.ndim - 1))


def _dot(a: Any, v: Point) -> Any:
    return a[0] * v[0] + a[1] * v[1] + a[2] * v[2]


@dataclass(frozen=True)
class Ball:
    """``fill`` is the share of the volume that is metal, as in a packed coil."""

    metal: str
    centre: Point
    radius: float
    fill: float = 1.0

    def distance(self, where: Any) -> Any:
        """Signed distance in mm of the points ``(3, ...)`` to the surface, negative inside."""
        return _minus(where, self.centre).norm(dim=0) - self.radius

    def box(self) -> tuple[Point, float]:
        """A centre and the radius of a ball about it that holds the part."""
        return self.centre, self.radius


@dataclass(frozen=True)
class Rod:
    """From ``start`` to ``end`` with flat ends."""

    metal: str
    start: Point
    end: Point
    radius: float
    fill: float = 1.0

    def _axis(self) -> tuple[Point, float]:
        d = [b - a for a, b in zip(self.start, self.end, strict=True)]
        length = math.hypot(*d)
        return (d[0] / length, d[1] / length, d[2] / length), length

    def distance(self, where: Any) -> Any:
        import torch

        axis, length = self._axis()
        rel = _minus(where, self.start)
        along = _dot(rel, axis)
        across = ((rel**2).sum(0) - along**2).clamp_min(0).sqrt() - self.radius
        ends = (along - 0.5 * length).abs() - 0.5 * length
        outside = torch.hypot(across.clamp_min(0), ends.clamp_min(0))
        return outside + torch.maximum(across, ends).clamp_max(0)

    def box(self) -> tuple[Point, float]:
        x, y, z = (0.5 * (a + b) for a, b in zip(self.start, self.end, strict=True))
        return (x, y, z), math.hypot(0.5 * self._axis()[1], self.radius)


@dataclass(frozen=True)
class Cup:
    """The half of a hollow ball on the side of the unit vector ``towards``, ``wall`` thick."""

    metal: str
    centre: Point
    radius: float
    wall: float
    towards: Point
    fill: float = 1.0

    def distance(self, where: Any) -> Any:
        import torch

        rel = _minus(where, self.centre)
        r = rel.norm(dim=0)
        shell = torch.maximum(r - self.radius, self.radius - self.wall - r)
        return torch.maximum(shell, -_dot(rel, self.towards))

    def box(self) -> tuple[Point, float]:
        return self.centre, self.radius


Part = Ball | Rod | Cup


@dataclass(frozen=True)
class Implant:
    """Some ``parts`` in the coordinates of the patient. Where they overlap, the later one holds."""

    name: str
    parts: tuple[Part, ...]

    def __post_init__(self) -> None:
        if not self.parts:
            raise ValueError(f"implant {self.name!r} has no parts")
        for part in self.parts:
            if part.metal not in METALS:
                raise ValueError(f"no metal {part.metal!r}; known: {sorted(METALS)}")
            sizes = [part.radius, part.box()[1], getattr(part, "wall", 1.0)]
            if not all(math.isfinite(v) and v > 0 for v in sizes) or not 0 < part.fill <= 1:
                raise ValueError(f"implant {self.name!r}: a part has no size: {part}")

    def box(self) -> tuple[Point, float]:
        """A centre and the radius of a ball about it that holds the whole implant."""
        held = [p.box() for p in self.parts]
        low = [min(c[i] - r for c, r in held) for i in range(3)]
        high = [max(c[i] + r for c, r in held) for i in range(3)]
        x, y, z = (0.5 * (a + b) for a, b in zip(low, high, strict=True))
        return (x, y, z), max(math.dist((x, y, z), c) + r for c, r in held)


def _along(at: Point, *steps: float) -> Point:
    return at[0] + steps[0], at[1] + steps[1], at[2] + steps[2]


def _hip(at: Point, side: float) -> tuple[Part, ...]:
    neck = _along(at, side * 30.0, 0.0, -28.0)
    foot = _along(at, side * 40.0, 0.0, -165.0)
    middle = _along(at, side * 36.0, 0.0, -90.0)
    return (
        Cup("titanium", at, 27.0, 4.0, (-side * math.sqrt(0.5), 0.0, math.sqrt(0.5))),
        Rod("titanium", at, neck, 6.5),
        Rod("titanium", neck, middle, 9.0),
        Rod("titanium", middle, foot, 6.0),
        Ball("cobalt_chromium", at, 16.0),
    )


#: Each device at ``at``, on the patient's left (``side`` 1) or right (-1) where that matters.
IMPLANTS: dict[str, Callable[[Point, float], tuple[Part, ...]]] = {
    # The ball of the joint is at ``at``, the stem runs towards the feet.
    "hip": _hip,
    "screw": lambda at, side: (
        Rod("titanium", at, _along(at, side * 32.0, 0.0, 0.0), 2.2),
        Rod("titanium", _along(at, -side * 3.0, 0.0, 0.0), at, 4.2),
    ),
    # The blades meet at ``at``; the spring is a ring of a few millimetres, here a ball.
    "aneurysm_clip": lambda at, side: (
        Rod("titanium", at, _along(at, side * 9.0, 1.2, 0.0), 0.7),
        Rod("titanium", at, _along(at, side * 9.0, -1.2, 0.0), 0.7),
        Ball("titanium", _along(at, side * 12.0, 0.0, 0.0), 3.0, 0.4),
    ),
    "dental_crown": lambda at, side: (
        Rod("cobalt_chromium", at, _along(at, 0.0, 0.0, 6.0), 4.5),
    ),
    # Detachable platinum coils fill about a third of a sac.
    "aneurysm_coil": lambda at, side: (Ball("platinum", at, 3.0, 0.3),),
}  # fmt: skip


def implant(kind: str, at: Point, *, side: float = 1.0, metal: str | None = None) -> Implant:
    """The device ``kind`` of :data:`IMPLANTS` at ``at``, all of ``metal`` where one is given."""
    from dataclasses import replace

    if kind not in IMPLANTS:
        raise ValueError(f"no implant {kind!r}; known: {sorted(IMPLANTS)}, or build an Implant")
    if side not in (-1, 1):
        raise ValueError(f"side must be 1 or -1, got {side!r}")
    x, y, z = (float(v) for v in at)
    parts = IMPLANTS[kind]((x, y, z), float(side))
    if metal is not None:
        parts = tuple(replace(p, metal=metal) for p in parts)
    return Implant(kind, parts)
