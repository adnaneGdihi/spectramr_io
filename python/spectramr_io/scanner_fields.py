"""Fields of a scanner on an object grid: B0 patterns and the magnetic field of RF loops, for a
static field along any axis.

``b0_harmonics`` sums real solid harmonics, the patterns a shimmed magnet or a Halbach array
leaves. ``loop_field`` is the Biot-Savart field of circular loops and ``coil_maps`` its component
that rotates with the spins, so a loop facing along B0 is blind whatever the magnet. Both are
quasi-static: the wavelength in tissue must be long against the head, which :data:`MAX_FIELD_T`
bounds. Above it, pass maps of an electromagnetic solver to ``ScannerCondition``.

Axes: x is the readout (column) axis, y the row axis, z the slice axis; pixel ``n // 2`` is at 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HARMONICS",
    "MAX_FIELD_T",
    "Loop",
    "b0_harmonics",
    "coil_maps",
    "loop_field",
    "loop_ring",
    "positions",
    "solenoid",
]

#: Highest field at which the quasi-static loops are allowed. At 3 T the wavelength in tissue is
#: near 30 cm, about the size of the head, so 1.5 T is the last common field with a margin.
MAX_FIELD_T = 1.5

#: Real solid harmonics up to order 3 (each solves Laplace's equation), coordinates in units of
#: the reference radius.
HARMONICS = {
    "1": lambda x, y, z: x * 0 + 1,
    "x": lambda x, y, z: x,
    "y": lambda x, y, z: y,
    "z": lambda x, y, z: z,
    "xy": lambda x, y, z: x * y,
    "xz": lambda x, y, z: x * z,
    "yz": lambda x, y, z: y * z,
    "x2-y2": lambda x, y, z: x * x - y * y,
    "z2": lambda x, y, z: z * z - 0.5 * (x * x + y * y),
    "z3": lambda x, y, z: z**3 - 1.5 * z * (x * x + y * y),
    "xz2": lambda x, y, z: x * (z * z - 0.25 * (x * x + y * y)),
    "yz2": lambda x, y, z: y * (z * z - 0.25 * (x * x + y * y)),
    "x3-3xy2": lambda x, y, z: x**3 - 3 * x * y * y,
    "3x2y-y3": lambda x, y, z: 3 * x * x * y - y**3,
}


def positions(
    cells: tuple[int, int],
    matrix: tuple[int, int],
    fov_mm: tuple[float, float],
    *,
    offset_mm: float = 0.0,
    device: Any = "cpu",
) -> Any:
    """``(3, h, w)`` float64 x, y, z in mm of the object cells of an image of ``matrix``."""
    import torch

    (h, w), (ny, nx) = cells, matrix
    if h % ny or w % nx or h // ny != w // nx:
        raise ValueError(f"cells {cells} are not the matrix {matrix} times one oversampling")
    os = h // ny

    def axis(length: int, n: int, fov: float) -> Any:
        j = torch.arange(length, dtype=torch.float64, device=device)
        return ((j + 0.5) / os - n // 2 - 0.5) / n * fov

    y, x = torch.meshgrid(axis(h, ny, fov_mm[0]), axis(w, nx, fov_mm[1]), indexing="ij")
    return torch.stack([x, y, torch.full_like(x, float(offset_mm))])


def b0_harmonics(where: Any, coefficients: Mapping[str, float], *, radius_mm: float) -> Any:
    """Off-resonance in Hz (float32) at ``where``: ``coefficients`` are Hz at ``radius_mm``."""
    import torch

    unknown = sorted(set(coefficients) - set(HARMONICS))
    if unknown:
        raise ValueError(f"unknown harmonics {unknown}; known: {sorted(HARMONICS)}")
    if not radius_mm > 0:
        raise ValueError(f"radius_mm must be positive, got {radius_mm}")
    r = where / radius_mm
    out = torch.zeros_like(r[0])
    for name, value in coefficients.items():
        out = out + float(value) * HARMONICS[name](*r)
    return out.to(torch.float32)


@dataclass(frozen=True)
class Loop:
    """A circular loop; ``normal`` need not be a unit vector."""

    center_mm: tuple[float, float, float]
    normal: tuple[float, float, float]
    radius_mm: float


def loop_ring(n: int, *, array_radius_mm: float, loop_radius_mm: float) -> list[Loop]:
    """``n`` loops on a cylinder about z, each facing its axis."""
    if n < 1:
        raise ValueError(f"a ring needs at least one loop, got {n}")
    out = []
    for k in range(n):
        c, s = math.cos(2 * math.pi * k / n), math.sin(2 * math.pi * k / n)
        centre = (array_radius_mm * c, array_radius_mm * s, 0.0)
        out.append(Loop(centre, (-c, -s, 0.0), loop_radius_mm))
    return out


def solenoid(turns: int, *, length_mm: float, radius_mm: float) -> list[Loop]:
    """The turns of a solenoid about z: the coil a Halbach magnet allows. Sum their fields."""
    if turns < 1:
        raise ValueError(f"a solenoid needs at least one turn, got {turns}")
    step = length_mm / max(turns - 1, 1)
    at = [0.0] if turns == 1 else [k * step - length_mm / 2 for k in range(turns)]
    return [Loop((0.0, 0.0, z), (0.0, 0.0, 1.0), radius_mm) for z in at]


def loop_field(where: Any, loop: Loop, *, segments: int = 128) -> Any:
    """``(3, h, w)`` field of ``loop`` in microtesla per ampere at ``where`` (mm)."""
    import torch

    if not loop.radius_mm > 0 or segments < 8:
        raise ValueError("a loop needs a positive radius and at least 8 segments")
    kw = {"dtype": where.dtype, "device": where.device}
    n = torch.tensor(loop.normal, **kw)
    if not float(n.norm()) > 0:
        raise ValueError("a loop's normal must not be zero")
    n = n / n.norm()
    helper = torch.zeros(3, **kw)
    helper[int(n.abs().argmin())] = 1.0
    u = torch.linalg.cross(n, helper)
    u = u / u.norm()
    v = torch.linalg.cross(n, u)
    # Midpoint rule on the circle itself, which converges exponentially for a closed curve.
    a = (torch.arange(segments, **kw) + 0.5) * (2 * math.pi / segments)
    ring = torch.outer(a.cos(), u) + torch.outer(a.sin(), v)
    dl = (torch.outer(-a.sin(), u) + torch.outer(a.cos(), v)) * (
        loop.radius_mm * 2 * math.pi / segments
    )
    points = torch.tensor(loop.center_mm, **kw) + loop.radius_mm * ring
    d = where.movedim(0, -1)[..., None, :] - points
    size = d.norm(dim=-1, keepdim=True)
    if not bool((size > 1e-3 * loop.radius_mm).all()):
        raise ValueError("a grid point lies on the loop's wire")
    b = (torch.linalg.cross(dl.expand_as(d), d) / size**3).sum(-2)
    # mu0 / 4 pi = 0.1 uT m / A, and the sum is in 1/mm.
    return (100.0 * b).movedim(-1, 0)


def coil_maps(
    where: Any, coils: Sequence[Sequence[Loop]], *, field_t: float, b0_axis: str = "z"
) -> Any:
    """``(coil, h, w)`` complex64 sensitivities of ``coils``, each a list of loops in series.

    The component transverse to B0, ``B_u - i B_v`` with ``(u, v, b0)`` right-handed. Scaled so
    the root sum of squares averages to 1 over the grid, the level ``scan`` and ``play`` assume.
    """
    import torch

    if b0_axis not in ("x", "y", "z"):
        raise ValueError(f"b0_axis must be 'x', 'y' or 'z', got {b0_axis!r}")
    if not 0 < field_t <= MAX_FIELD_T:
        raise ValueError(
            f"quasi-static coil fields hold up to {MAX_FIELD_T} T, not at {field_t} T; pass maps "
            "of an electromagnetic solver instead"
        )
    if not coils:
        raise ValueError("at least one coil is needed")
    a = "xyz".index(b0_axis)
    u, v = (a + 1) % 3, (a + 2) % 3
    out = []
    for loops in coils:
        b = sum(loop_field(where, loop) for loop in loops)
        out.append(torch.complex(b[u], -b[v]))
    maps = torch.stack(out)
    level = maps.abs().square().sum(0).sqrt().mean()
    if not float(level) > 0:
        raise ValueError(f"no coil sees a magnetisation transverse to B0 along {b0_axis}")
    return (maps / level).to(torch.complex64)
