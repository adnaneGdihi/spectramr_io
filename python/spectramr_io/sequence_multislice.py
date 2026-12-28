"""Several slices in one repetition: the writers ``multislice_gradient_echo`` and ``multislice_spin_echo``.

The slices are played one after the other, ``tr_ms / slices`` apart, each by the frequency offset of its pulses. Play
the file with ``play_volume(pulses=FullPulses())`` through a stack of layers that spans all of them: every
pulse then acts on every layer, so the profiles of neighbouring slices disturb each other as their distance
and order let them. :func:`slice_of_readout` tells whose line a readout is, :func:`slices_of_readout` with ``bands``.

``bands`` slices are excited at a time: slice ``g`` with ``g + n``, ``g + 2 n`` ..., for ``n = slices / bands`` groups.
"""

from __future__ import annotations

from spectramr_io.sequence_blocks import Writer, dummy_count, flip_angle, raster, until
from spectramr_io.sequence_library import _family
from spectramr_io.sequence_parts import band_pulses, spoiled_line
from spectramr_io.sequence_slices import (
    SLICE_ORDERS,
    groups_of,
    partition_moments,
    slice_of_readout,
    slice_places_mm,
    slice_sequence,
    slices_of_readout,
)

__all__ = [
    "SLICE_ORDERS", "slice_of_readout", "slice_places_mm", "slice_sequence", "slices_of_readout",
]  # fmt: skip


@_family(lines=True)
def multislice_gradient_echo(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, slices: int, gap_mm: float = 0.0,
    slice_order: str = "interleaved", dummies: int | None = None, rf_spoil_deg: float = 117.0,
    bands: int = 1, caipi_shift: int = 1,
) -> None:  # fmt: skip
    """``gradient_echo`` of every slice in each repetition, spoiled by a gradient and the RF phase, ``bands``
    slices to an excitation. ``caipi_shift`` steps kz with the rows, so that a slice moves by
    ``1 / caipi_shift`` of the reduced field of view from the one below it in its group; the lowest stays in place."""
    each, places, gap = groups_of(w, tr_ms, slices, slice_order, gap_mm, bands)
    kz = partition_moments(w, bands, caipi_shift, gap)
    band_pulses(w, bands, gap, "e")
    te, flip = raster("te_ms", te_ms), flip_angle("flip_deg", flip_deg, 90.0)
    skip, centre = dummy_count(dummies, tr_ms), w.rows.index(w.g.matrix[0] // 2)
    for i in range(skip + len(w.rows)):
        phase, j = rf_spoil_deg * i * (i + 1) / 2, i - skip if i >= skip else centre
        for _, z in places:
            start = w.time
            spoiled_line(
                w, w.rows[j], flip, phase, te, kz=kz[j], most=max(map(abs, kz)), sampled=i >= skip,
                offset_mm=z, still_mm=z - (bands - 1) / 2 * gap,
            )  # fmt: skip
            until(w, start, each, "tr_ms")


@_family(lines=True)
def multislice_spin_echo(
    w: Writer, *, tr_ms: float, te_ms: float, slices: int, gap_mm: float = 0.0,
    slice_order: str = "interleaved", dummies: int | None = None, bands: int = 1,
    caipi_shift: int = 1,
) -> None:  # fmt: skip
    """One spin echo of every slice in each repetition; ``bands`` and ``caipi_shift`` as in
    ``multislice_gradient_echo``."""
    each, places, gap = groups_of(w, tr_ms, slices, slice_order, gap_mm, bands)
    kz = partition_moments(w, bands, caipi_shift, gap)
    band_pulses(w, bands, gap, "er")
    te, skip, centre = raster("te_ms", te_ms), dummy_count(dummies, tr_ms), w.g.matrix[0] // 2
    if te % 20:
        raise ValueError(f"te_ms must be a multiple of 0.02 ms, got {te_ms}")
    before = int(te // 2 - w.after_pulse - w.to_echo) // 10 * 10
    for i in range(-skip, len(w.rows)):
        j = i if i >= 0 else w.rows.index(centre)
        ky = w.ky(w.rows[j])
        for _, z in places:
            start = w.time
            w.pulse(90.0, 0.0, "e", offset_mm=z)
            w.move(te // 2 - 2 * w.after_pulse, "te_ms", x=w.read_pre, z=w.crush - w.half)
            w.pulse(180.0, 90.0, "r", offset_mm=z)
            w.move(before, "te_ms", y=ky, z=w.crush + kz[j])
            w.read(phase_deg=0.36 * kz[j] * (z - (bands - 1) / 2 * gap), sampled=i >= 0)
            w.spoiler(5, y=-ky, z=-kz[j], most=max(map(abs, kz)))
            until(w, start, each, "tr_ms")
