"""Several slices in one repetition: the writers ``multislice_gradient_echo`` and ``multislice_spin_echo``.

The slices are played one after the other, ``tr_ms / slices`` apart, each by the frequency offset of its pulses. Play
the file with ``play_volume(pulses=FullPulses())`` through a stack of layers that spans all of them: every
pulse then acts on every layer, so the profiles of neighbouring slices disturb each other as their distance
and order let them. :func:`slice_of_readout` tells whose line a readout is.
"""

from __future__ import annotations

from spectramr_io.sequence_blocks import Writer, dummy_count, flip_angle, raster, until
from spectramr_io.sequence_library import _family

__all__ = ["SLICE_ORDERS", "slice_of_readout", "slice_places_mm", "slice_sequence"]

#: The order in which ``n`` slices are excited, by their number from the lowest z.
SLICE_ORDERS = {
    "ascending": lambda n: list(range(n)),
    "descending": lambda n: list(range(n))[::-1],
    "interleaved": lambda n: [*range(0, n, 2), *range(1, n, 2)],
}


def slice_sequence(slices: int, slice_order: str) -> list[int]:
    """The slices of one repetition in the order of play."""
    if isinstance(slices, bool) or not isinstance(slices, int) or slices < 1:
        raise ValueError(f"slices must be a whole number from 1, got {slices!r}")
    if slice_order not in SLICE_ORDERS:
        raise ValueError(f"unknown slice_order {slice_order!r}; known: {sorted(SLICE_ORDERS)}")
    return SLICE_ORDERS[slice_order](slices)


def slice_places_mm(
    slices: int, slice_mm: float, gap_mm: float = 0.0, centre_mm: float = 0.0
) -> list[float]:
    """The centre of every slice along z; ``gap_mm`` lies between two slices."""
    step = slice_mm + gap_mm
    if step <= 0:
        raise ValueError(f"gap_mm {gap_mm} puts slices of {slice_mm} mm at one place")
    return [centre_mm + (i - (slices - 1) / 2) * step for i in range(slices)]


def slice_of_readout(slices: int, slice_order: str, readouts: int) -> list[int]:
    """The slice of each of ``readouts`` readouts of a file of this module."""
    order = slice_sequence(slices, slice_order)
    return [order[i % slices] for i in range(readouts)]


def _turns(w: Writer, tr_ms: float, slices: int, order: list[int], gap_mm: float) -> tuple:
    """``(time per slice in us, places in the order of play)``."""
    tr = raster("tr_ms", tr_ms)
    if tr % (10 * slices):
        raise ValueError(f"tr_ms {tr_ms} must be {slices} multiples of 0.01 ms")
    places = slice_places_mm(slices, w.g.slice_mm, gap_mm, w.g.slice_offset_mm)
    return tr // slices, [places[i] for i in order]


@_family
def multislice_gradient_echo(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, slices: int, gap_mm: float = 0.0,
    slice_order: str = "interleaved", dummies: int | None = None, rf_spoil_deg: float = 117.0,
) -> None:  # fmt: skip
    """``gradient_echo`` of every slice in each repetition, spoiled by a gradient and the RF phase."""
    order = slice_sequence(slices, slice_order)
    each, places = _turns(w, tr_ms, slices, order, gap_mm)
    te, flip = raster("te_ms", te_ms), flip_angle("flip_deg", flip_deg, 90.0)
    skip, ny = dummy_count(dummies, tr_ms), w.g.matrix[0]
    for i in range(skip + ny):
        phase, ky = rf_spoil_deg * i * (i + 1) / 2, w.ky(i - skip if i >= skip else ny // 2)
        for z in places:
            start = w.time
            w.pulse(flip, phase, "e", offset_mm=z)
            echo = start + w.rise + w.rf_us // 2 + te
            prephase = min(int(echo - w.to_echo - w.time) // 10 * 10, 1500)
            w.move(prephase, "te_ms", x=-w.read_pre, y=ky, z=-w.half)
            w.wait(int(echo - w.to_echo - w.time) // 10 * 10, "te_ms")
            w.read(phase_deg=phase, sampled=i >= skip)
            w.spoiler(1, 1500, y=-ky)
            until(w, start, each, "tr_ms")


@_family
def multislice_spin_echo(
    w: Writer, *, tr_ms: float, te_ms: float, slices: int, gap_mm: float = 0.0,
    slice_order: str = "interleaved", dummies: int | None = None,
) -> None:  # fmt: skip
    """One spin echo of every slice in each repetition."""
    order = slice_sequence(slices, slice_order)
    each, places = _turns(w, tr_ms, slices, order, gap_mm)
    te, skip, ny = raster("te_ms", te_ms), dummy_count(dummies, tr_ms), w.g.matrix[0]
    if te % 20:
        raise ValueError(f"te_ms must be a multiple of 0.02 ms, got {te_ms}")
    before = int(te // 2 - w.after_pulse - w.to_echo) // 10 * 10
    for i in range(-skip, ny):
        ky = w.ky(i if i >= 0 else ny // 2)
        for z in places:
            start = w.time
            w.pulse(90.0, 0.0, "e", offset_mm=z)
            w.move(te // 2 - 2 * w.after_pulse, "te_ms", x=w.read_pre, z=w.crush - w.half)
            w.pulse(180.0, 90.0, "r", offset_mm=z)
            w.move(before, "te_ms", y=ky, z=w.crush)
            w.read(sampled=i >= 0)
            w.spoiler(5, y=-ky)
            until(w, start, each, "tr_ms")
