"""B1 in a water phantom: a homogeneous sphere, solved. SYNTHETIC.

``scanner_fields.dielectric_maps`` takes the body for an endless cylinder, whose transmit field is ``J0(k r)``. In water at 3 T that
is 0 near the rim of a phantom, which no phantom shows: a real one has ends. A sphere is a body with ends for which the fields
have a closed form.

Each source has a magnetic field that is static outside, ``grad(r^l P_l)`` for the order ``l`` about its axis. Inside, the
field of that order is ``curl curl (r psi_l) / (l + 1)`` with ``psi_l = s_l(k r) r^l P_l`` and
``s_l(x) = (2 l + 1)!! j_l(x) / x^l``, a solution of Maxwell's equations. ``B`` is continuous at the surface, where the sphere
sends a field of the order ``r^-(l+1)`` back out; that gives each order the factor ``1 / s_(l-1)(k radius)``.

Assumed: the wavelength in air is long against the sphere (2.3 m at 3 T), currents of the coils are given, not driven by a
circuit, and each receive loop faces the centre. Transmit is a uniform rotating field, as of a large birdcage. Left out: the wall,
air bubbles, the shield and what the coils do to each other.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io.scanner_fields import Loop, wavenumber

__all__ = ["WATER_EPS_R", "sphere_maps"]

#: Relative permittivity of water near 25 C. Status ``assumption``.
WATER_EPS_R = 78.0
#: Terms of a series in ``(k r)^2`` up to ``k r = 8``, and the size at which the orders of a loop end.
_TERMS, _LAST = 40, 1e-7


def _s(order: int, x2: Any) -> Any:
    """``(2 l + 1)!! j_l(x) / x^l`` of ``x2 = x^2``, 1 at 0."""
    term = x2 * 0.0 + 1.0
    out = term
    for j in range(1, _TERMS):
        term = term * (-0.5 * x2) / (j * (2 * order + 2 * j + 1))
        out = out + term
    return out


def _orders(count: int, k: complex, r: Any, radius: float) -> list[tuple[Any, Any]]:
    """``(b_r, b_t)`` of the orders 1 to ``count`` at ``r``: the field of one is ``r^(l-1) (l b_r P_l r^ + b_t P_l' (a - u r^))``,
    both 1 as ``k`` goes to 0."""
    x2 = (k * r) ** 2
    s = [_s(order, x2) for order in range(1, count + 2)]
    out = []
    for order in range(1, count + 1):
        passed = 1.0 / _s(order - 1, complex(k * radius) ** 2)
        along = s[order - 1] - x2 * s[order] / ((2 * order + 3) * (order + 1))
        out.append((s[order - 1] * passed, along * passed))
    return out


def _wire(loop: Loop, radius: float) -> tuple[Any, float, float, float]:
    """``(axis, sign, wire radius, distance of the wire from the centre)`` of a loop, m, checked."""
    import numpy as np

    axis, normal = np.array(loop.center_mm) * 1e-3, np.array(loop.normal, dtype=np.float64)
    far = float(np.linalg.norm(axis))
    if not far > 0:
        raise ValueError("sphere_maps: a loop must lie off the centre")
    sign = math.sumprod(normal, axis) / float(np.linalg.norm(normal)) / far
    if abs(abs(sign) - 1.0) > 1e-9:
        raise ValueError("sphere_maps: a loop must face the centre of the sphere")
    edge = math.hypot(loop.radius_mm * 1e-3, far)
    if edge < 1.1 * radius:
        raise ValueError(
            f"sphere_maps: a wire {edge * 1e3:.0f} mm from the centre must be 1.1 radius from it or more"
        )
    return axis / far, sign, loop.radius_mm * 1e-3, edge


def _loop(at: Any, orders: Sequence[tuple[Any, Any]], loop: Loop, radius: float) -> Any:
    """``(3, n)`` complex128 field at ``at`` ``(3, n)`` m of ``loop``, in microtesla per ampere."""
    import torch

    axis, sign, a, edge = _wire(loop, radius)
    towards = torch.from_numpy(axis).to(at)[:, None]
    r = at.norm(dim=0)
    unit = at / r.clamp_min(1e-12)
    u = (towards * unit).sum(0)
    across = towards - u * unit
    c = math.sqrt(1.0 - (a / edge) ** 2)
    # mu0 / 2 = 0.2 pi uT m / A; the field on the axis is mu0 a^2 / 2 (a^2 + (z - far)^2)^(-3/2).
    size = sign * 0.2 * math.pi * a * a / edge**3
    total = torch.zeros((3, r.numel()), dtype=torch.complex128, device=at.device)
    # P_l and P_l' at the cells and, in q and e, at the wire.
    p0, p1, d0, d1 = torch.ones_like(u), u, torch.zeros_like(u), torch.ones_like(u)
    q0, q1, e0, e1 = 1.0, c, 0.0, 1.0
    power = torch.ones_like(r)
    for order, (radial, along) in enumerate(orders, 1):
        weight = size * e1 / order * power
        total += weight * (order * radial * p1 * unit + along * d1 * across)
        n = order + 1
        p0, p1 = p1, ((2 * n - 1) * u * p1 - (n - 1) * p0) / n
        d0, d1 = d1, d0 + (2 * n - 1) * p0
        q0, q1 = q1, ((2 * n - 1) * c * q1 - (n - 1) * q0) / n
        e0, e1 = e1, e0 + (2 * n - 1) * q0
        power = power * r / edge
    return total


def _transmit(at: Any, first: tuple[Any, Any]) -> Any:
    """``(3, n)`` complex128 field at ``at`` ``(3, n)`` m that a uniform rotating ``(x + i y) / sqrt(2)`` becomes in the
    sphere, from the order 1 of :func:`_orders`."""
    import torch

    radial, along = first
    unit = at / at.norm(dim=0).clamp_min(1e-12)
    turning = torch.tensor([1.0, 1j, 0.0], dtype=torch.complex128, device=at.device)[
        :, None
    ] / math.sqrt(2.0)
    out = (turning * unit).sum(0) * unit
    return radial * out + along * (turning - out)


def sphere_maps(
    where: Any, coils: Sequence[Loop], *, field_t: float, radius_mm: float,
    eps_r: float = WATER_EPS_R, sigma_s_m: float = 0.0,
) -> tuple[Any, Any]:  # fmt: skip
    """``(coil_maps, b1_scale)`` at ``where`` ``(3, ...)`` mm in a sphere of ``radius_mm`` about the isocentre, B0 along z:
    ``(coil, ...)`` complex64 with a mean root sum of squares of 1 in the sphere, and the size of the transmit field, float32,
    1 at the centre. ``coils`` are loops that face the centre, as ``scanner_fields.loop_ring`` places them. ``eps_r`` and
    ``sigma_s_m`` (S/m) are those of the filling. Cells outside take the value at the surface."""
    import torch

    if not (math.isfinite(radius_mm) and radius_mm > 0 and field_t > 0):
        raise ValueError("sphere_maps: radius_mm and field_t must be positive")
    if not coils:
        raise ValueError("sphere_maps: at least one loop is needed")
    k, radius = wavenumber(field_t, eps_r=eps_r, sigma_s_m=sigma_s_m), radius_mm * 1e-3
    if abs(k) * radius > 8.0:
        raise ValueError(
            f"sphere_maps: k radius is {abs(k) * radius:.1f}, more than the 8 that its series serve"
        )
    at = where.to(torch.float64).flatten(1) * 1e-3
    size = at.norm(dim=0)
    inside = size <= radius * (1.0 + 1e-9)
    if not bool(inside.any()):
        raise ValueError("sphere_maps: no cell lies in the sphere")
    at = at * (radius / size.clamp_min(1e-12)).clamp(max=1.0)
    nearest = min(_wire(loop, radius)[3] for loop in coils)
    count = math.ceil(math.log(_LAST) / math.log(radius / nearest))
    orders = _orders(count, k, at.norm(dim=0), radius)
    fields = torch.stack([_loop(at, orders, loop, radius) for loop in coils])
    maps = fields[:, 0] - 1j * fields[:, 1]
    maps = maps / maps[:, inside].abs().square().sum(0).sqrt().mean()
    sent = _transmit(at, orders[0])
    b1 = (sent[0] - 1j * sent[1]).abs() / math.sqrt(2.0)
    centre = abs(1.0 / _s(0, complex(k * radius) ** 2))
    shape = tuple(where.shape[1:])
    return (
        maps.view(-1, *shape).to(torch.complex64).contiguous(),
        (b1 / centre).view(shape).to(torch.float32).contiguous(),
    )
