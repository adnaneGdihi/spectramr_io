"""Where the slices of a stack lie, in what order they are excited, and which of them at a time."""

from __future__ import annotations

from spectramr_io.sequence_blocks import Writer, raster
from spectramr_io.sequence_parts import whole
from spectramr_io.sequence_sampling import caipi_steps

__all__ = [
    "SLICE_ORDERS", "groups_of", "partition_moments", "slice_of_readout", "slice_places_mm",
    "slice_sequence", "slices_of_readout",
]  # fmt: skip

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


def slices_of_readout(slices: int, slice_order: str, readouts: int, bands: int = 1) -> list[tuple]:
    """The slices that each of ``readouts`` readouts holds, ``bands`` of them, from the lowest z."""
    order, groups = slice_sequence(slices // bands, slice_order), slices // bands
    each = [tuple(g + b * groups for b in range(bands)) for g in order]
    return [each[i % groups] for i in range(readouts)]


def groups_of(
    w: Writer, tr_ms: float, slices: int, slice_order: str, gap_mm: float, bands: int
) -> tuple[int, list[tuple[int, float]], float]:
    """``(us per group, [(group, centre in mm)] in the order of play, mm between the slices of a group)``:
    ``slices`` in groups of ``bands`` that are excited together, as far from each other as they can be."""
    slice_sequence(slices, slice_order)
    if whole("bands", bands) > slices or slices % bands:
        raise ValueError(f"bands {bands} must divide the {slices} slices")
    groups, tr = slices // bands, raster("tr_ms", tr_ms)
    if tr % (10 * groups):
        raise ValueError(f"tr_ms {tr_ms} must be {groups} multiples of 0.01 ms")
    places = slice_places_mm(slices, w.g.slice_mm, gap_mm, w.g.slice_offset_mm)
    order = slice_sequence(groups, slice_order)
    centre = {g: (places[g] + places[g + (bands - 1) * groups]) / 2 for g in order}
    if bands == 1:
        centre = dict(enumerate(places))
    return tr // groups, [(g, centre[g]) for g in order], groups * (w.g.slice_mm + gap_mm)


def partition_moments(w: Writer, bands: int, caipi_shift: int, gap_mm: float) -> list[float]:
    """The moment (cycles/m) along z of each row that moves the slices of a group against each other."""
    if whole("caipi_shift", caipi_shift) > 1 and bands == 1:
        raise ValueError("caipi_shift needs bands from 2")
    steps = caipi_steps(w.rows, w.g.matrix[0] // 2, caipi_shift, w.g.acceleration)
    return [s * 1e3 / (caipi_shift * gap_mm) for s in steps]
