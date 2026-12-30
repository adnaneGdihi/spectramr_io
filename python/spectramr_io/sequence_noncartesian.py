"""The radial and spiral spoiled gradient echoes of ``sequence_library``. Both need a square matrix
and field of view; k-space reaches ``matrix / (2 fov)`` and is gridded by a NUFFT."""

from __future__ import annotations

import math

from spectramr_io.sequence_blocks import Writer, until
from spectramr_io.sequence_options import (
    RASTER,
    dummy_count,
    flip_angle,
    raster,
    switch,
    up,
    whole,
)
from spectramr_io.sequence_parts import PREPHASE_US
from spectramr_io.sequence_registry import family
from spectramr_io.sequence_trajectories import spiral_gradient, spoke_angles

__all__ = ["REWIND_US", "half_spoke", "radial", "spiral", "spiral_waves", "square"]

REWIND_US = 1500


def square(w: Writer, family: str) -> None:
    g = w.g
    if g.matrix[0] != g.matrix[1] or g.fov_mm[0] != g.fov_mm[1]:
        raise ValueError(f"{family} needs a square matrix and fov_mm, got {g.matrix}, {g.fov_mm}")


def half_spoke(w: Writer) -> tuple[int, int, float]:
    """``(us of the flat top, samples, moment)`` of a readout from the centre, sampled from the start of its ramp."""
    long = w.g.matrix[1] * 500.0 / w.g.fov_mm[1] / w.read_amp * 1e6
    flat = up(max(long - w.read_rise / 2, RASTER))
    samples = math.floor((w.read_rise / 2 + long) / w.g.dwell_us + 0.5)
    return flat, samples, w.read_amp * (w.read_rise + flat) * 1e-6


@family
def radial(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, spokes: int | None = None,
    golden_angle: bool = False, half_spokes: bool = False, selective: bool = True,
    rf_spoil_deg: float = 117.0, dummies: int | None = None,
) -> None:  # fmt: skip
    """Spoiled gradient echo along spokes through the centre, sample ``nx // 2`` of each at k = 0.
    ``spokes`` defaults to the Nyquist count at the edge, ``pi / 2 * nx`` (twice for half spokes).

    ``half_spokes`` reads from the centre outwards from the start of the ramp, so ``te_ms`` (RF
    centre to k = 0) can be short; ``selective=False`` then drops the slice gradient and its
    rephaser. ``ultrashort_echo`` selects a slice with half pulses."""
    square(w, "radial")
    golden_angle, half = switch("golden_angle", golden_angle), switch("half_spokes", half_spokes)
    if not switch("selective", selective) and not half:
        raise ValueError("selective=False is for half_spokes")
    tr, te = raster("tr_ms", tr_ms), raster("te_ms", te_ms)
    flip, skip = flip_angle("flip_deg", flip_deg, 90.0), dummy_count(dummies, tr_ms)
    nx = w.g.matrix[1]
    if spokes is None:
        spokes = math.ceil(math.pi * nx / (1 if half else 2))
    angles = spoke_angles(whole("spokes", spokes), golden=golden_angle, half=half).tolist()
    slab = w.half if selective else 0.0
    if half:
        flat, samples, reach = half_spoke(w)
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
            needs = w.lasting(PREPHASE_US, w.read_pre, slab)
            prephase = min(int(echo - w.to_echo - w.time) // 10 * 10, needs)
            grows = te if prephase < needs else None
            w.move(prephase, "te_ms", x=-w.read_pre * x, y=-w.read_pre * y, z=-slab, of_us=grows)
            w.wait(int(echo - w.to_echo - w.time) // 10 * 10, "te_ms")
            w.read(angle=angle, phase_deg=phase, sampled=sampled)
            back = -w.read_post
        w.move(w.lasting(REWIND_US, back, w.spoil), "the rewinder", x=back * x, y=back * y, z=w.spoil)
        until(w, start, tr, "tr_ms")


def spiral_waves(
    w: Writer, interleaves: int, edge_undersampling: float
) -> tuple[list[tuple[list[float], list[float]]], list[complex], int]:
    """``(waveforms, net moments, samples)`` of the interleaves of :func:`spiral`."""
    n = whole("interleaves", interleaves)
    if not (math.isfinite(edge_undersampling) and edge_undersampling >= 1):
        raise ValueError(f"edge_undersampling must be from 1, got {edge_undersampling}")
    fov = w.g.fov_mm[1] * 1e-3
    grad = min(w.grad, 1.0 / (fov * w.g.dwell_us * 1e-6))
    g, steps = spiral_gradient(
        n, w.g.matrix[1] / (2 * fov), fov, grad, w.slew * 1e6, RASTER * 1e-6, edge_undersampling
    )
    base = g[:, 0] + 1j * g[:, 1]
    # The net moment of the whole waveform, the same integral the reader takes.
    net = complex((base[1:] + base[:-1]).sum()) * 0.5 * RASTER * 1e-6
    turns = [complex(math.cos(a), math.sin(a)) for a in (2 * math.pi * i / n for i in range(n))]
    waves = [((base * r).real.tolist(), (base * r).imag.tolist()) for r in turns]
    return waves, [net * r for r in turns], math.floor(steps * RASTER / w.g.dwell_us + 1e-9)


@family
def spiral(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, interleaves: int,
    rf_spoil_deg: float = 117.0, dummies: int | None = None, edge_undersampling: float = 1.0,
) -> None:  # fmt: skip
    """Spoiled gradient echo along ``interleaves`` Archimedean spirals from the centre, neighbouring
    turns ``1 / fov`` apart. ``te_ms`` is the time from the RF centre to the start of the spiral.

    The waveform is time-optimal within ``max_grad_mt_m`` and ``max_slew_t_m_s`` (limits of the
    vector's length, so of every axis), and the gradient also stays low enough that ``dwell_us``
    samples no coarser than ``1 / fov`` along it. ``edge_undersampling`` above 1 lets the turns move
    apart linearly with k, up to that many times ``1 / fov`` at the edge."""
    square(w, "spiral")
    waves, nets, samples = spiral_waves(w, interleaves, edge_undersampling)
    tr, te, n = raster("tr_ms", tr_ms), raster("te_ms", te_ms), len(waves)
    flip, skip = flip_angle("flip_deg", flip_deg, 90.0), dummy_count(dummies, tr_ms)
    gap = te - w.after_pulse
    for i in range(skip + n):
        start, phase = w.time, rf_spoil_deg * i * (i + 1) / 2
        k = i - skip if i >= skip else 0
        w.pulse(flip, phase, "e")
        w.move(gap, "te_ms", z=-w.half)
        w.arbitrary(*waves[k], samples if i >= skip else 0, phase_deg=phase)
        back = -nets[k]
        w.move(w.lasting(REWIND_US, back.real, back.imag, w.spoil), "the rewinder", x=back.real, y=back.imag, z=w.spoil)
        until(w, start, tr, "tr_ms")
