"""Non-Cartesian trajectory design: spoke angles and a time-optimal Archimedean spiral. k in
cycles/m, gradients in Hz/m, times in s."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

__all__ = ["sphere_directions", "spiral_gradient", "spoke_angles"]

#: Share of the gradient and slew limits the design uses, so that the raster samples stay inside.
_MARGIN = 0.99
_STEPS = 20000


def spoke_angles(spokes: int, *, golden: bool, half: bool) -> np.ndarray:
    """Radians of ``spokes`` radial readouts: evenly over pi (2 pi for half spokes), or stepped by
    that span divided by the golden ratio (Winkelmann et al., IEEE TMI 2007)."""
    span = 2 * math.pi if half else math.pi
    step = span * (math.sqrt(5) - 1) / 2 if golden else span / spokes
    return step * np.arange(spokes)


def sphere_directions(count: int) -> np.ndarray:
    """``(count, 3)`` unit vectors spread evenly over the sphere along a spiral from pole to pole, each of one share
    of z and about ``3.6 / sqrt(count)`` from the one before, about the distance of two turns of the spiral."""
    z = 1 - 2 * (np.arange(count) + 0.5) / count
    flat = np.sqrt(1 - z**2)
    turn = np.cumsum(3.6 / (math.sqrt(count) * flat))
    return np.stack([flat * np.cos(turn), flat * np.sin(turn), z], axis=1)


_Of = Callable[[np.ndarray], np.ndarray]


def _uniform_path(lam: float, kmax: float, _: float) -> tuple[np.ndarray, np.ndarray, _Of, _Of, float]:
    """The angles, arc lengths, curvature and radius of ``k = lam theta``, and the angle of ``kmax``."""
    end = kmax / lam
    # A little beyond ``end``, for the last raster step.
    theta = np.linspace(0.0, 1.05 * end + 1.0, 10 * _STEPS)
    length = 0.5 * lam * (theta * np.sqrt(1 + theta**2) + np.arcsinh(theta))
    curve = lambda th: (th**2 + 2) / (lam * (1 + th**2) ** 1.5)  # noqa: E731
    return theta, length, curve, lambda th: lam * th, end


def _thinning_path(
    lam: float, kmax: float, more: float
) -> tuple[np.ndarray, np.ndarray, _Of, _Of, float]:
    """``_uniform_path`` of ``dk / dtheta = lam (1 + more k / kmax)``: ``k = c (exp(lam theta / c) - 1)`` with
    ``c = kmax / more``."""
    c = kmax / more
    rate = lam / c
    radius = lambda th: c * np.expm1(rate * th)  # noqa: E731
    end = math.log1p(more) / rate
    theta = np.linspace(0.0, 1.05 * end + 1.0, 10 * _STEPS)

    def curve(th: np.ndarray) -> np.ndarray:
        k, dk = radius(th), lam * np.exp(rate * th)
        return (k**2 + 2 * dk**2 - k * rate * dk) / (k**2 + dk**2) ** 1.5

    speed = np.hypot(radius(theta), lam * np.exp(rate * theta))
    steps = (speed[1:] + speed[:-1]) / 2 * np.diff(theta)
    return theta, np.concatenate([[0.0], np.cumsum(steps)]), curve, radius, end


def spiral_gradient(
    interleaves: int, kmax: float, fov_m: float, grad: float, slew: float, raster_s: float,
    edge_undersampling: float = 1.0,
) -> tuple[np.ndarray, int]:  # fmt: skip
    """``(g, n)``: the gradient ``(edges, 2)`` of the first interleaf of the Archimedean spiral
    ``k = interleaves theta / (2 pi fov) (cos theta, sin theta)`` out to ``kmax``, at the raster
    edges. The first ``n`` intervals are the spiral, run as fast as ``grad`` and ``slew`` (of the
    vector's length) allow from rest; the rest ramps to 0. With ``edge_undersampling`` above 1 the
    distance of the turns grows linearly with ``k``, from ``1 / fov`` to that many times it at ``kmax``.

    Time-optimal along the fixed path by integrating the speed forward in arc length (Lustig et al.,
    IEEE TMI 27:866, 2008). The curvature falls outwards, so no backward pass is needed.
    """
    lam = interleaves / (2 * math.pi * fov_m)
    grad, slew = grad * _MARGIN, slew * _MARGIN
    path = _uniform_path if edge_undersampling == 1 else _thinning_path
    theta, length, bend, radius, end = path(lam, kmax, edge_undersampling - 1)
    # Dense near the start, where the speed grows as the root of the arc length.
    s = length[-1] * np.linspace(0.0, 1.0, _STEPS) ** 2
    th = np.interp(s, length, theta)
    curve = bend(th)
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
    g = np.diff(radius(th) * np.exp(1j * th)) / raster_s
    ramp = max(1, math.ceil(abs(g[-1]) / (slew * raster_s)))
    g = np.concatenate([g, g[-1] * (1 - np.arange(1, ramp + 1) / ramp)])
    g[[0, -1]] = 0.0
    return np.stack([g.real, g.imag], axis=1), n
