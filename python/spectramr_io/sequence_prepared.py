"""Inversion-prepared trains of spoiled gradient echoes: ``mprage`` (one image) and ``mp2rage`` (two of
different inversion times and flip angles, for a T1-weighted ratio without the receive field).

A shot is an inversion of everything, and a train of excitations ``echo_spacing_ms`` apart. With
``partitions`` the train runs through kz and every shot takes the next line, as on most scanners;
without them, one shot holds all lines of a slice. ``ti_ms`` runs to the excitation that reads the centre."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io.sequence_blocks import Writer, flip_angle, raster, until
from spectramr_io.sequence_library import _family
from spectramr_io.sequence_parts import partition_count, spoiled_line, whole

__all__: list[str] = []


def _shots(
    w: Writer, *, tr_ms: float, ti_ms: Sequence[float], flip_deg: Sequence[float], te_ms: float,
    echo_spacing_ms: float, dummies: int, rf_spoil_deg: float, partitions: int | None,
) -> None:  # fmt: skip
    tr, te, each = (
        raster("tr_ms", tr_ms),
        raster("te_ms", te_ms),
        raster("echo_spacing_ms", echo_spacing_ms),
    )
    flips = [flip_angle("flip_deg", a, 90.0) for a in flip_deg]
    nz, ny = partition_count(partitions), w.g.matrix[0]
    # Rows and kz indices of the train of each shot.
    trains = [[(r, k) for k in range(nz)] for r in w.rows] if nz > 1 else [[(r, 0) for r in w.rows]]
    before = nz // 2 if nz > 1 else w.rows.index(ny // 2)
    most, pulses = nz // 2 * 1e3 / w.g.slice_mm, 0
    for shot in range(-whole("dummies", dummies, 0), len(trains)):
        start, middle = w.time, w.time + w.after_pulse
        w.pulse(180.0, 0.0, "i", select=False)
        w.spoiler(2 * nz, 2000)
        for image, (ti, flip) in enumerate(zip(ti_ms, flips, strict=True)):
            until(w, middle, raster("ti_ms", ti) - before * each - w.after_pulse, "ti_ms")
            for row, k in trains[max(shot, 0)]:
                echo, phase = w.time, rf_spoil_deg * pulses * (pulses + 1) / 2
                pulses += 1
                if shot >= 0 and len(flips) > 1:
                    w.mark(SET=image)
                spoiled_line(
                    w, row, flip, phase, te, kz=(k - nz // 2) * 1e3 / w.g.slice_mm, most=most,
                    turns=nz, sampled=shot >= 0,
                )  # fmt: skip
                until(w, echo, each, "echo_spacing_ms")
        until(w, start, tr, "tr_ms")


@_family(lines=True)
def _mprage(
    w: Writer, *, tr_ms: float, ti_ms: float, te_ms: float, echo_spacing_ms: float, flip_deg: float,
    partitions: int | None = None, dummies: int = 2, rf_spoil_deg: float = 117.0,
) -> None:  # fmt: skip
    """One image. ``tr_ms`` is the time between inversions and ``dummies`` counts them."""
    _shots(
        w, tr_ms=tr_ms, ti_ms=(ti_ms,), flip_deg=(flip_deg,), te_ms=te_ms, dummies=dummies,
        echo_spacing_ms=echo_spacing_ms, rf_spoil_deg=rf_spoil_deg, partitions=partitions,
    )  # fmt: skip


@_family(lines=True)
def _mp2rage(
    w: Writer, *, tr_ms: float, ti_ms: Sequence[float], te_ms: float, echo_spacing_ms: float,
    flip_deg: Sequence[float], partitions: int | None = None, dummies: int = 2,
    rf_spoil_deg: float = 117.0,
) -> None:  # fmt: skip
    """Two images after each inversion, each with its ``ti_ms`` and ``flip_deg``; the label ``SET`` is 0 and 1."""
    if len(ti_ms) != 2 or len(flip_deg) != 2:
        raise ValueError(f"mp2rage: ti_ms and flip_deg hold two values, got {ti_ms}, {flip_deg}")
    _shots(
        w, tr_ms=tr_ms, ti_ms=ti_ms, flip_deg=flip_deg, te_ms=te_ms, dummies=dummies,
        echo_spacing_ms=echo_spacing_ms, rf_spoil_deg=rf_spoil_deg, partitions=partitions,
    )  # fmt: skip
