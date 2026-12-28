"""Blocks of a Pulseq file that ``sequence_blocks.Writer`` has no word for: pulses of any samples, gradients
that do not return to 0 between blocks, and readouts under them. Times in us, gradients in Hz/m, pulses in Hz."""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.sequence_blocks import _FIRST_SHAPE, RASTER, Writer, up

__all__ = ["block", "hann", "hard_pulse", "pulse_row"]

Points = Sequence[tuple[int, float]]


def _wave(w: Writer, us: int, axis: str, points: Points | None) -> int:
    """The id of the gradient through ``points`` ``(us, Hz/m)``, straight between them."""
    if points is None or not any(g for _, g in points):
        return 0
    times = [t for t, _ in points]
    if times[0] != 0 or times[-1] != us or any(t % RASTER for t in times):
        raise ValueError(
            f"a gradient on {axis} must run from 0 to {us} us on the 10 us raster, got {times}"
        )
    for (t0, g0), (t1, g1) in pairwise(points):
        if t1 <= t0 or abs(g1 - g0) > w.slew * (t1 - t0) * (1 + 1e-9):
            raise ValueError(f"a gradient on {axis} exceeds max_slew_t_m_s {w.g.max_slew_t_m_s:g}")
    peak = max(abs(g) for _, g in points)
    if peak > w.grad * (1 + 1e-9):
        raise ValueError(
            f"a gradient of {peak / GAMMA_HZ_PER_T * 1e3:.1f} mT/m on {axis} exceeds max_grad_mt_m "
            f"{w.g.max_grad_mt_m:g}"
        )
    shape = w._id(w._shapes, tuple(float(g / peak) for _, g in points)) + _FIRST_SHAPE
    at = w._id(w._shapes, tuple(t // RASTER for t in times)) + _FIRST_SHAPE
    row = f"{float(peak)!r} {float(points[0][1])!r} {float(points[-1][1])!r} {shape} {at} 0"
    return w._id(w._grads, ("GRADIENTS", row))


def pulse_row(
    w: Writer, rf_hz: Any, use: str, *, phase_deg: float = 0.0, delay_us: int = 0,
    centre_us: float | None = None, hz: float = 0.0,
) -> int:  # fmt: skip
    """The id of a pulse of one sample per us, whose one rotation stands at ``centre_us`` (its middle).
    ``phase_deg`` is that at the start of the pulse."""
    import numpy as np

    size = np.abs(rf_hz)
    peak = float(size.max())
    if not (math.isfinite(peak) and peak > 0):
        raise ValueError("a pulse needs finite samples that are not all 0")
    turns = np.angle(rf_hz) / (2 * np.pi) % 1.0
    ids = [w._id(w._shapes, tuple(s.tolist())) + _FIRST_SHAPE for s in (size / peak, turns)]
    centre = len(size) / 2 if centre_us is None else centre_us
    row = (
        f"{peak!r} {ids[0]} {ids[1]} 0 {centre!r} {delay_us} 0 0 {float(hz)!r} "
        f"{math.radians(phase_deg % 360)!r} {use}"
    )
    return w._id(w._rf, row)


def block(
    w: Writer, us: int, *, rf: int = 0, grads: Sequence[Points | None] = (None, None, None),
    samples: int = 0, delay_us: int = 0, phase_deg: float = 0.0,
) -> None:  # fmt: skip
    """``us`` with the pulse ``rf``, ``grads`` through points along x, y and z, and ``samples`` read from
    ``delay_us`` on."""
    ids = tuple(_wave(w, us, a, p) for a, p in zip("xyz", grads, strict=True))
    if delay_us + samples * w.g.dwell_us > us + 1e-9:
        raise ValueError(f"{samples} samples do not fit a block of {us} us")
    w._add(us, rf, ids, w._adc_id(samples, delay_us, phase_deg) if samples else 0)


def hard_pulse(w: Writer, flip_deg: float, phase_deg: float, use: str, us: int) -> None:
    """A rectangular pulse of ``us`` without a gradient, in the middle of the shortest block that holds it."""
    import numpy as np

    length = up(us) + (up(us) - us) % 2 * RASTER
    rf = pulse_row(
        w,
        np.full(us, flip_deg / 360 / (us * 1e-6)),
        use,
        phase_deg=phase_deg,
        delay_us=(length - us) // 2,
    )
    block(w, length, rf=rf)


def hann(us: int, flip_deg: float) -> Any:
    """A Hann-shaped pulse of ``flip_deg``, one sample per us."""
    import numpy as np

    shape = np.sin(np.pi * (np.arange(us) + 0.5) / us) ** 2
    return shape * flip_deg / 360 / (shape.sum() * 1e-6)
