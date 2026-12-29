r"""Water that cannot leave a cylinder or a sphere: its apparent diffusivity in a pulsed gradient
spin echo, by the Gaussian phase approximation.

For pulses of ``delta_ms`` whose starts are ``Delta_ms`` apart, with
:math:`b = \gamma^2G^2\delta^2(\Delta-\delta/3)`, the log signal is a sum over the modes
:math:`\exp(-D\alpha_m^2 t)` of the wall, ``alpha_m R`` being the roots of the derivative of the
Bessel function ``J_1`` (cylinder, across its axis) or ``j_1`` (sphere). In the long-time limit of
short pulses it is ``R^2 / (4 Delta)`` for a cylinder and ``R^2 / (5 Delta)`` for a sphere.

The approximation drops the terms beyond ``b``: it is exact for small phases and off where the
signal of the pool has diffraction minima, at ``gamma G delta R`` above about 2.
"""

from __future__ import annotations

import math

__all__ = ["cylinder_diffusivity", "sphere_diffusivity"]

#: The first roots of ``J_1'`` and ``j_1'``; the m-th follows from :func:`_roots` beyond them.
_CYLINDER = (1.8411837813, 5.3314427735, 8.5363163663, 11.7060049026, 14.8635886339, 18.0155278627)
_SPHERE = (2.0815759778, 5.9403699906, 9.2058401429, 12.4044450219, 15.5792364104, 18.7426455848)
#: Modes summed: enough for a radius of hundreds of um, where the walls no longer matter.
_MODES = 4000


def _roots(first: tuple[float, ...], shift: float, step: float) -> tuple[float, ...]:
    """``first``, then ``beta - step / beta`` with ``beta = (m - shift) pi`` (McMahon's expansion)."""
    beta = [(m - shift) * math.pi for m in range(len(first) + 1, _MODES + 1)]
    return first + tuple(v - step / v for v in beta)


def _apparent(
    roots: tuple[float, ...],
    order: int,
    radius_um: float,
    diffusivity: float,
    timing: tuple[float, float],
) -> float:
    delta, big = (float(v) * 1e-3 for v in timing)
    if not (math.isfinite(radius_um) and radius_um > 0):
        raise ValueError(f"restricted diffusion: radius_um must be positive, got {radius_um}")
    if not (math.isfinite(diffusivity) and diffusivity > 0):
        raise ValueError(f"restricted diffusion: diffusivity must be positive, got {diffusivity}")
    if not 0 < delta <= big < math.inf:
        raise ValueError(
            f"restricted diffusion: timing is (delta_ms, Delta_ms) with 0 < delta <= Delta, got {timing}"
        )
    radius = radius_um * 1e-3
    total = 0.0
    for root in roots:
        rate = diffusivity * (root / radius) ** 2
        # 2 a - 2 + 2 e^-a + 2 e^-B - e^-(B - a) - e^-(B + a), written without cancellation.
        a, b = rate * delta, rate * big
        lobes = 2.0 * (a + math.expm1(-a)) if a > 1e-3 else a * a * (1.0 - a / 3.0 + a * a / 12.0)
        overlap = 0.0 if b - a > 700.0 else math.exp(-(b - a)) * math.expm1(-a) ** 2
        total += (lobes - overlap) / (rate**2 * root**2 * (root**2 - order))
    # -ln S / b: gamma^2 G^2 cancels.
    return 2.0 * radius**2 * total / (delta**2 * (big - delta / 3.0))


def cylinder_diffusivity(
    radius_um: float, diffusivity: float, timing: tuple[float, float]
) -> float:
    """mm^2/s across the axis of a cylinder of ``radius_um`` whose water has ``diffusivity`` mm^2/s,
    for ``timing = (delta_ms, Delta_ms)``."""
    return _apparent(_roots(_CYLINDER, 0.25, 0.875), 1, radius_um, diffusivity, timing)


def sphere_diffusivity(radius_um: float, diffusivity: float, timing: tuple[float, float]) -> float:
    """mm^2/s in a sphere of ``radius_um``; see :func:`cylinder_diffusivity`."""
    return _apparent(_roots(_SPHERE, 0.0, 2.0), 2, radius_um, diffusivity, timing)
