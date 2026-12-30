"""What several writers of ``sequence_library`` share: one spoiled gradient echo, and pulses for several slices."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io.rf_design import RFPulse, multiband
from spectramr_io.sequence_blocks import TBW, Writer, windowed_sinc
from spectramr_io.sequence_options import raster, whole

__all__ = [
    "PREPHASE_US",
    "balanced_train",
    "band_pulses",
    "inverted",
    "partition_count",
    "prephase",
    "spoiled_line",
]

#: Half the transition of a Hamming window over the duration, which bounds the sidelobes of the sinc.
_EDGE = 1.65
_SAMPLE_US = 2
#: What a prephaser lasts, unless its moments need longer: a longer echo time then waits.
PREPHASE_US = 1500


def partition_count(given: int | None) -> int:
    if given is None:
        return 1
    if isinstance(given, bool) or not isinstance(given, int) or given < 2 or given % 2:
        raise ValueError(f"partitions must be an even number from 2, got {given!r}")
    return given


def prephase(
    w: Writer, echo: float, te_us: int, *, x: float, y: float, z: float, most: Sequence[float]
) -> None:
    """The moments before a readout whose echo is at the time ``echo``, in ``PREPHASE_US`` or what ``most``, the largest
    of the scan, need, then the wait for it. ``te_us`` is the echo time that a refusal counts from."""
    needs, free = w.lasting(PREPHASE_US, *most), int(echo - w.to_echo - w.time) // 10 * 10
    w.move(min(free, needs), "te_ms", x=x, y=y, z=z, of_us=te_us if free < needs else None)
    w.wait(int(echo - w.to_echo - w.time) // 10 * 10, "te_ms")


def spoiled_line(
    w: Writer, line: int, flip: float, phase: float, te_us: int, *, kz: float = 0.0, most: float = 0.0,
    turns: float = 1, sampled: bool = True, offset_mm: float | None = None, still_mm: float = 0.0,
) -> None:  # fmt: skip
    """An excitation, the ``line`` read ``te_us`` after it, and a spoiler of ``turns`` that rewinds the line and
    ``kz``, whose largest value in the scan is ``most``. The receiver turns with ``kz`` as a spin at ``still_mm``."""
    start, ky = w.time, w.ky(line)
    w.pulse(flip, phase, "e", offset_mm=offset_mm)
    w.after_excitation()
    echo, reach = start + w.after_pulse + te_us, (w.read_pre, w.ky_most, most + w.half)
    prephase(w, echo, te_us, x=-w.read_pre, y=ky, z=kz - w.half, most=reach)
    # A dummy keeps the readout gradient: every repetition must have one net moment.
    w.read(phase_deg=phase + 0.36 * kz * still_mm, sampled=sampled)
    w.spoiler(turns, 1500, y=-ky, z=-kz, most=most)


def inverted(w: Writer, turns: float) -> int:
    """An inversion of everything and a spoiler of ``turns``; returns the time of its centre."""
    middle = w.time + w.after_pulse
    w.pulse(180.0, 0.0, "i", select=False)
    w.spoiler(turns, 2000)
    return middle


def balanced_train(w: Writer, tr_ms: float, flip: float, lines: Sequence[int | None]) -> None:
    """A balanced train with its RF phase in turn 0 and 180, after a half-angle pulse half a repetition before the
    first whole one: the rows ``lines``, None for a repetition that is not sampled."""
    tr = raster("tr_ms", tr_ms)
    if tr % 20:
        raise ValueError(f"tr_ms must be a multiple of 0.02 ms, got {tr_ms}")
    side = int(tr // 2 - w.after_pulse - w.to_echo) // 10 * 10
    rest = tr - 2 * w.after_pulse - side - w.read_us
    if side < 100 or rest < 100:
        raise ValueError(f"tr_ms {tr_ms} is too short for this matrix, dwell and pulse")
    w.pulse(flip / 2, 180.0, "e")
    w.move(tr // 2 - 2 * w.after_pulse, "tr_ms", z=-2 * w.half)
    for i, line in enumerate(lines):
        ky, phase = (0.0 if line is None else w.ky(line)), 180.0 * (i % 2)
        w.pulse(flip, phase, "e")
        w.move(side, "tr_ms", x=-w.read_pre, y=ky, z=-w.half)
        w.read(phase_deg=phase, sampled=line is not None)
        w.move(rest, "tr_ms", x=-w.read_post, y=-ky, z=-w.half)


def _sinc(w: Writer, flip_deg: float) -> RFPulse:
    """The writer's sinc of ``flip_deg`` as a designed pulse of the same slice."""
    import numpy as np

    n, dt = w.rf_us // _SAMPLE_US, _SAMPLE_US * 1e-6
    shape = np.array([windowed_sinc((i + 0.5) / n - 0.5) for i in range(n)])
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
