"""Non-Cartesian trajectory design: spoke angles and a time-optimal Archimedean spiral. k in
cycles/m, gradients in Hz/m, times in s."""

from __future__ import annotations

import math

import numpy as np

__all__ = ["spiral_gradient", "spoke_angles"]

#: Share of the gradient and slew limits the design uses, so that the raster samples stay inside.
_MARGIN = 0.99
_STEPS = 20000


def spoke_angles(spokes: int, *, golden: bool, half: bool) -> np.ndarray:
    """Radians of ``spokes`` radial readouts: evenly over pi (2 pi for half spokes), or stepped by
    that span divided by the golden ratio (Winkelmann et al., IEEE TMI 2007)."""
    span = 2 * math.pi if half else math.pi
    step = span * (math.sqrt(5) - 1) / 2 if golden else span / spokes
    return step * np.arange(spokes)


def spiral_gradient(
    interleaves: int, kmax: float, fov_m: float, grad: float, slew: float, raster_s: float
) -> tuple[np.ndarray, int]:
    """``(g, n)``: the gradient ``(edges, 2)`` of the first interleaf of the Archimedean spiral
    ``k = interleaves theta / (2 pi fov) (cos theta, sin theta)`` out to ``kmax``, at the raster
    edges. The first ``n`` intervals are the spiral, run as fast as ``grad`` and ``slew`` (of the
    vector's length) allow from rest; the rest ramps to 0.

    Time-optimal along the fixed path by integrating the speed forward in arc length (Lustig et al.,
    IEEE TMI 27:866, 2008). The curvature falls outwards, so no backward pass is needed.
    """
    lam = interleaves / (2 * math.pi * fov_m)
    end = kmax / lam
    grad, slew = grad * _MARGIN, slew * _MARGIN
    # A little beyond ``end``, for the last raster step.
    theta = np.linspace(0.0, 1.05 * end + 1.0, 10 * _STEPS)
    length = 0.5 * lam * (theta * np.sqrt(1 + theta**2) + np.arcsinh(theta))
    # Dense near the start, where the speed grows as the root of the arc length.
    s = length[-1] * np.linspace(0.0, 1.0, _STEPS) ** 2
    th = np.interp(s, length, theta)
    curve = (th**2 + 2) / (lam * (1 + th**2) ** 1.5)
    ds, k, top = np.diff(s).tolist(), curve.tolist(), np.minimum(grad**2, slew / curve).tolist()
    w = [0.0] * _STEPS  # speed squared
    for i, step in enumerate(ds):
        along = math.sqrt(max(0.0, slew**2 - (k[i] * w[i]) ** 2))
        w[i + 1] = min(w[i] + 2 * step * along, top[i + 1])
    speed = np.sqrt(w)
    t = np.concatenate([[0.0], np.cumsum(2 * np.diff(s) / (speed[1:] + speed[:-1]))])
    reached = float(np.interp(np.interp(end, theta, length), s, t))
    n = math.ceil(reached / raster_s)
    # Stretched to whole raster steps, which only lowers the speed and the slew rate.
    stretch = n * raster_s / reached
    # Each edge holds the mean velocity of the step around it (from -t the path returns), so the
    # waveform's integral does not drift from the spiral and begins at 0.
    half = np.abs(np.arange(n + 2) - 0.5) * raster_s / stretch
    th = np.interp(np.interp(half, t, np.sqrt(s)) ** 2, length, theta)
    g = np.diff(lam * th * np.exp(1j * th)) / raster_s
    ramp = max(1, math.ceil(abs(g[-1]) / (slew * raster_s)))
    g = np.concatenate([g, g[-1] * (1 - np.arange(1, ramp + 1) / ramp)])
    g[[0, -1]] = 0.0
    return np.stack([g.real, g.imag], axis=1), n
