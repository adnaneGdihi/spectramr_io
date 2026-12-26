"""The radial and spiral spoiled gradient echoes of ``sequence_library``. Both need a square matrix
and field of view; k-space reaches ``matrix / (2 fov)`` and is gridded by a NUFFT."""

from __future__ import annotations

import math

from spectramr_io.sequence_blocks import (
    RASTER,
    Writer,
    dummy_count,
    flip_angle,
    raster,
    until,
    up,
)
from spectramr_io.sequence_trajectories import spiral_gradient, spoke_angles

__all__ = ["radial", "spiral"]

_REWIND_US = 1500


def _square(w: Writer, family: str) -> None:
    g = w.g
    if g.matrix[0] != g.matrix[1] or g.fov_mm[0] != g.fov_mm[1]:
        raise ValueError(f"{family} needs a square matrix and fov_mm, got {g.matrix}, {g.fov_mm}")


def _count(name: str, v: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < 1:
        raise ValueError(f"{name} must be a whole number from 1, got {v!r}")
    return v


def _switch(name: str, v: bool) -> bool:
    if not isinstance(v, bool):
        raise ValueError(f"{name} must be a bool, got {v!r}")
    return v


def radial(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, spokes: int | None = None,
    golden_angle: bool = False, half_spokes: bool = False, selective: bool = True,
    rf_spoil_deg: float = 117.0, dummies: int | None = None,
) -> None:  # fmt: skip
    """Spoiled gradient echo along spokes through the centre, sample ``nx // 2`` of each at k = 0.
    ``spokes`` defaults to the Nyquist count at the edge, ``pi / 2 * nx`` (twice for half spokes).

    ``half_spokes`` reads from the centre outwards from the start of the ramp, so ``te_ms`` (RF
    centre to k = 0) can be short; ``selective=False`` then drops the slice gradient and its
    rephaser. A slice-selective UTE with half pulses is not written."""
    _square(w, "radial")
    golden_angle, half = _switch("golden_angle", golden_angle), _switch("half_spokes", half_spokes)
    if not _switch("selective", selective) and not half:
        raise ValueError("selective=False is for half_spokes")
    tr, te = raster("tr_ms", tr_ms), raster("te_ms", te_ms)
    flip, skip = flip_angle("flip_deg", flip_deg, 90.0), dummy_count(dummies, tr_ms)
    nx = w.g.matrix[1]
    if spokes is None:
        spokes = math.ceil(math.pi * nx / (1 if half else 2))
    angles = spoke_angles(_count("spokes", spokes), golden=golden_angle, half=half).tolist()
    slab = w.half if selective else 0.0
    if half:
        kmax = nx * 500.0 / w.g.fov_mm[1]
        flat = up(max(kmax / w.read_amp * 1e6 - w.read_rise / 2, RASTER))
        samples = math.floor((w.read_rise / 2 + kmax / w.read_amp * 1e6) / w.g.dwell_us + 0.5)
        reach = w.read_amp * (w.read_rise + flat) * 1e-6
    for i in range(skip + spokes):
        start, phase = w.time, rf_spoil_deg * i * (i + 1) / 2
        angle = angles[i - skip] if i >= skip else angles[0]
        x, y, sampled = math.cos(angle), math.sin(angle), i >= skip
        w.pulse(flip, phase, "e", select=selective)
        if half:
            gap = te - w.after_pulse
            if gap < 0:
                raise ValueError(f"te_ms {te_ms} is shorter than the pulse's {w.after_pulse} us")
            w.move(gap, "te_ms", z=-slab)
            w.ray(angle, samples, flat, phase_deg=phase, sampled=sampled)
            back = -reach
        else:
            echo = start + w.after_pulse + te
            prephase = min(int(echo - w.to_echo - w.time) // 10 * 10, 1500)
            w.move(prephase, "te_ms", x=-w.read_pre * x, y=-w.read_pre * y, z=-slab)
            w.wait(int(echo - w.to_echo - w.time) // 10 * 10, "te_ms")
            w.read(angle=angle, phase_deg=phase, sampled=sampled)
            back = -w.read_post
        w.move(_REWIND_US, "the rewinder", x=back * x, y=back * y, z=w.spoil)
        until(w, start, tr, "tr_ms")


def spiral(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, interleaves: int,
    rf_spoil_deg: float = 117.0, dummies: int | None = None,
) -> None:  # fmt: skip
    """Spoiled gradient echo along ``interleaves`` Archimedean spirals from the centre, neighbouring
    turns ``1 / fov`` apart. ``te_ms`` is the time from the RF centre to the start of the spiral.

    The waveform is time-optimal within ``max_grad_mt_m`` and ``max_slew_t_m_s`` (limits of the
    vector's length, so of every axis), and the gradient also stays low enough that ``dwell_us``
    samples no coarser than ``1 / fov`` along it."""
    _square(w, "spiral")
    n = _count("interleaves", interleaves)
    tr, te = raster("tr_ms", tr_ms), raster("te_ms", te_ms)
    flip, skip = flip_angle("flip_deg", flip_deg, 90.0), dummy_count(dummies, tr_ms)
    fov = w.g.fov_mm[1] * 1e-3
    grad = min(w.grad, 1.0 / (fov * w.g.dwell_us * 1e-6))
    g, steps = spiral_gradient(n, w.g.matrix[1] / (2 * fov), fov, grad, w.slew * 1e6, RASTER * 1e-6)
    samples = math.floor(steps * RASTER / w.g.dwell_us + 1e-9)
    base = g[:, 0] + 1j * g[:, 1]
    # The net moment of the whole waveform, the same integral the reader takes.
    net = complex((base[1:] + base[:-1]).sum()) * 0.5 * RASTER * 1e-6
    turns = [complex(math.cos(a), math.sin(a)) for a in (2 * math.pi * i / n for i in range(n))]
    waves = [((base * r).real.tolist(), (base * r).imag.tolist()) for r in turns]
    gap = te - w.after_pulse
    for i in range(skip + n):
        start, phase = w.time, rf_spoil_deg * i * (i + 1) / 2
        k = i - skip if i >= skip else 0
        w.pulse(flip, phase, "e")
        w.move(gap, "te_ms", z=-w.half)
        w.arbitrary(*waves[k], samples if i >= skip else 0, phase_deg=phase)
        back = -net * turns[k]
        w.move(_REWIND_US, "the rewinder", x=back.real, y=back.imag, z=w.spoil)
        until(w, start, tr, "tr_ms")
