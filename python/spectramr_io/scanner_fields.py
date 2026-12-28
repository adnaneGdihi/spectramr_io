"""Fields of a scanner on an object grid: B0 patterns and the magnetic field of RF loops, for a
static field along any axis.

``b0_harmonics`` sums real solid harmonics, the patterns a shimmed magnet or a Halbach array
leaves. ``loop_field`` is the Biot-Savart field of circular loops and ``coil_maps`` its component
that rotates with the spins, so a loop facing along B0 is blind whatever the magnet. Both are
quasi-static: the wavelength in tissue must be long against the head, which :data:`MAX_FIELD_T`
bounds. Above it, pass maps of an electromagnetic solver to ``ScannerCondition``, or the SYNTHETIC
``dielectric_maps``.

``dielectric_maps`` is a model of the shading that the wavelength causes, not a solution of
Maxwell's equations for a head or a coil: an infinite homogeneous lossy cylinder about z, B0 along
z, fields uniform in z. Transmit is the ideal circularly polarised mode of a birdcage,
``|J0(k r)|``; each receive element is a pair of axial conductors, expanded in the cylinder's modes
``J_m(k r)``, which become the fields of the bare wires as ``k`` goes to 0. There are no
reflections at the surface, no coil current pattern, no layers of tissue and no shielding, and
cells outside the cylinder take the value at its surface.

Axes: x is the readout (column) axis, y the row axis, z the slice axis; pixel ``n // 2`` is at 0.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from spectramr_io.nuclei import GAMMA_HZ_PER_T

__all__ = [
    "HARMONICS",
    "MAX_FIELD_T",
    "Loop",
    "b0_harmonics",
    "coil_maps",
    "dielectric_maps",
    "loop_field",
    "loop_ring",
    "positions",
    "solenoid",
    "wavenumber",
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


#: ``(Hz, relative permittivity, S/m)`` of a mean of grey and white matter, rounded from recalled
#: values of Gabriel et al. (1996). Status ``assumption``: not checked against the source.
BRAIN_DIELECTRIC = (
    (64e6, 83.0, 0.40),
    (128e6, 63.0, 0.46),
    (298e6, 52.0, 0.55),
    (500e6, 49.0, 0.62),
)
#: Modes of the receive expansion and terms of each Bessel series.
_MODES, _TERMS = 40, 40


def wavenumber(
    field_t: float, *, eps_r: float | None = None, sigma_s_m: float | None = None
) -> complex:
    """``k`` in 1/m at the proton frequency of ``field_t``, with ``exp(+i w t)``, so the imaginary
    part is not positive. The defaults interpolate ``BRAIN_DIELECTRIC`` in log frequency."""
    import numpy as np

    f = GAMMA_HZ_PER_T * field_t
    table = np.asarray(BRAIN_DIELECTRIC)
    if eps_r is None:
        eps_r = float(np.interp(math.log(f), np.log(table[:, 0]), table[:, 1]))
    if sigma_s_m is None:
        sigma_s_m = float(np.interp(math.log(f), np.log(table[:, 0]), table[:, 2]))
    if not eps_r >= 1 or not sigma_s_m >= 0:
        raise ValueError(f"eps_r must be >= 1 and sigma_s_m >= 0, got {eps_r}, {sigma_s_m}")
    w, c, eps0 = 2 * math.pi * f, 299792458.0, 8.8541878128e-12
    return complex(w / c * np.sqrt(complex(eps_r, -sigma_s_m / (w * eps0))))


def _series(kr: Any, orders: int) -> Any:
    """``S_m = J_m(kr) m! (2 / kr)^m`` for ``m < orders``, ``(orders, h, w)``; 1 at ``k r = 0``."""
    import torch

    m = torch.arange(orders, dtype=torch.float64, device=kr.device)[:, None, None]
    step = -0.25 * kr * kr
    term = torch.ones((orders, *kr.shape), dtype=torch.complex128, device=kr.device)
    out = term.clone()
    for j in range(1, _TERMS):
        term = term * step / (j * (j + m))
        out += term
    return out


def _receive(
    where: Any, k: complex, pairs: Sequence[tuple[float, float]], rho: float, radius: float
) -> Any:
    """``(coil, h, w)`` complex128 ``B_x - i B_y`` of pairs of axial wires at ``rho`` (m) and the
    angles ``pairs``, with opposite currents, inside a medium of wavenumber ``k``."""
    import torch

    x, y = where[0] * 1e-3, where[1] * 1e-3
    r = torch.hypot(x, y).clamp(max=radius)
    theta = torch.atan2(y, x)
    s = _series(k * r, _MODES + 2)
    m = torch.arange(1, _MODES + 1, dtype=torch.float64, device=r.device)[:, None, None]
    # The two halves of the gradient of J_m(k r) cos(m (theta - psi)), per mode and source angle.
    near = r ** (m - 1) / rho**m * s[:_MODES]
    near = near * torch.exp(1j * (m - 1) * theta)
    far = (k / 2) ** 2 * r ** (m + 1) / (rho**m * m * (m + 1)) * s[2:]
    far = far * torch.exp(-1j * (m + 1) * theta)
    out = []
    for first, second in pairs:
        field = 0.0
        for psi, sign in ((first, 1.0), (second, -1.0)):
            at = torch.exp(1j * m * psi)
            field = field + sign * (near * at.conj() - far * at).sum(0)
        out.append(1j * field)
    return torch.stack(out)


def dielectric_maps(
    where: Any,
    n_coils: int,
    *,
    field_t: float,
    seed: int,
    radius_mm: float = 100.0,
    coil_radius_mm: float | None = None,
    eps_r: float | None = None,
    sigma_s_m: float | None = None,
) -> tuple[Any, Any]:
    """SYNTHETIC ``(coil_maps, b1_scale)`` at ``where`` above 1.5 T: ``(coil, h, w)`` complex64
    with a mean root sum of squares of 1, and ``(h, w)`` float32 transmit magnitude, 1 on the axis.

    ``seed`` sets the angle of the array and the phases of its channels. ``radius_mm`` is the head's
    cylinder and ``coil_radius_mm`` (1.3 times it) holds the elements. B0 is along z.
    """
    import numpy as np
    import torch

    if not MAX_FIELD_T < field_t <= 11.7:
        raise ValueError(
            f"dielectric_maps is for fields above {MAX_FIELD_T} T up to 11.7 T, got {field_t}; "
            "use coil_maps below"
        )
    rho = 1.3 * radius_mm if coil_radius_mm is None else coil_radius_mm
    if n_coils < 1 or not radius_mm > 0 or not rho >= 1.1 * radius_mm:
        raise ValueError("dielectric_maps needs a coil, a radius and elements outside 1.1 radius")
    k = wavenumber(field_t, eps_r=eps_r, sigma_s_m=sigma_s_m)
    rng = np.random.default_rng(seed)
    width = 2 * math.pi / n_coils
    turn = rng.uniform(0.0, width)
    half = 0.4 * min(width, math.pi / 2)
    pairs = [(turn + i * width + half, turn + i * width - half) for i in range(n_coils)]
    where = where.to(torch.float64)
    maps = _receive(where, k, pairs, rho * 1e-3, radius_mm * 1e-3)
    phase = torch.from_numpy(rng.uniform(0.0, 2 * math.pi, n_coils)).to(maps.device)
    maps = maps * torch.exp(1j * phase)[:, None, None]
    maps = maps / maps.abs().square().sum(0).sqrt().mean()
    r = torch.hypot(where[0], where[1]).clamp(max=radius_mm) * 1e-3
    b1 = _series(k * r, 1)[0].abs()
    return maps.to(torch.complex64), b1.to(torch.float32)
