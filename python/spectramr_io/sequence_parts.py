"""What several writers of ``sequence_library`` share: one spoiled gradient echo, and pulses for several slices."""

from __future__ import annotations

import math

from spectramr_io.rf_design import RFPulse, multiband
from spectramr_io.sequence_blocks import TBW, Writer

__all__ = ["band_pulses", "choice", "partition_count", "spoiled_line", "whole"]

#: Half the transition of a Hamming window over the duration, which bounds the sidelobes of the sinc.
_EDGE = 1.65
_SAMPLE_US = 2


def whole(name: str, v: object, least: int = 1) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < least:
        raise ValueError(f"{name} must be a whole number from {least}, got {v!r}")
    return v


def choice(name: str, value: object, known: object) -> None:
    """Refuses a ``value`` that is not among ``known``."""
    if value not in known:
        raise ValueError(f"unknown {name} {value!r}; known: {sorted(known)}")


def partition_count(given: int | None) -> int:
    if given is None:
        return 1
    if isinstance(given, bool) or not isinstance(given, int) or given < 2 or given % 2:
        raise ValueError(f"partitions must be an even number from 2, got {given!r}")
    return given


def spoiled_line(
    w: Writer, line: int, flip: float, phase: float, te_us: int, *, kz: float = 0.0, most: float = 0.0,
    turns: float = 1, sampled: bool = True, offset_mm: float | None = None,
) -> None:  # fmt: skip
    """An excitation, the ``line`` read ``te_us`` after it, and a spoiler of ``turns`` that rewinds the line and
    ``kz``, whose largest value in the scan is ``most``."""
    start, ky = w.time, w.ky(line)
    w.pulse(flip, phase, "e", offset_mm=offset_mm)
    w.after_excitation()
    echo = start + w.rise + w.rf_us // 2 + te_us
    prephase = min(int(echo - w.to_echo - w.time) // 10 * 10, 1500)
    w.move(prephase, "te_ms", x=-w.read_pre, y=ky, z=kz - w.half)
    w.wait(int(echo - w.to_echo - w.time) // 10 * 10, "te_ms")
    # A dummy keeps the readout gradient: every repetition must have one net moment.
    w.read(phase_deg=phase, sampled=sampled)
    w.spoiler(turns, 1500, y=-ky, z=-kz, most=most)


def _sinc(w: Writer, flip_deg: float) -> RFPulse:
    """The writer's sinc of ``flip_deg`` as a designed pulse of the same slice."""
    import numpy as np

    n, dt = w.rf_us // _SAMPLE_US, _SAMPLE_US * 1e-6
    x = (np.arange(n) + 0.5) / n - 0.5
    shape = np.sinc(TBW * x) * (0.54 + 0.46 * np.cos(2 * np.pi * x))
    width = 1.0 / (w.rf_us * 1e-6)
    edges = (TBW / 2 - _EDGE) * width, (TBW / 2 + _EDGE) * width
    return RFPulse(shape * flip_deg / 360 / (shape.sum() * dt), dt, flip_deg, *edges)


def band_pulses(w: Writer, bands: int, gap_mm: float, uses: str) -> None:
    """Makes the pulses ``uses`` of ``w`` excite ``bands`` slices ``gap_mm`` apart about the place they are
    played at, with the phases of a low peak (``rf_design.multiband``)."""
    if whole("bands", bands) == 1:
        return
    for use in uses:
        one = w.pulses[use] or _sinc(w, 90.0 if use == "e" else 180.0)
        at = [(b - (bands - 1) / 2) * gap_mm * 1e-3 * w.selects[use] for b in range(bands)]
        try:
            w.pulses[use] = multiband(one, at)
        except ValueError as err:
            raise ValueError(
                f"bands: {bands} slices of {w.g.slice_mm:g} mm, {gap_mm:g} mm apart: {err}"
            ) from None
    if not math.isfinite(gap_mm):
        raise ValueError(f"gap_mm must be finite, got {gap_mm}")
