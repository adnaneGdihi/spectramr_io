"""The Cartesian families of one slice or one slab: gradient echo, balanced and fast spin echo, with and without
an inversion."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import fields
from typing import Any

from spectramr_io.pulseq import SpinEchoProtocol, write_spin_echo
from spectramr_io.sequence_blocks import Writer, until
from spectramr_io.sequence_options import choice, dummy_count, flip_angle, raster
from spectramr_io.sequence_parts import balanced_train, partition_count, spoiled_line
from spectramr_io.sequence_registry import FAMILIES, family

__all__ = ["gradient_echo"]


def _spin_echo(**options: Any) -> str:
    options.setdefault("lines", list(range(options["matrix"][0])))
    return write_spin_echo(SpinEchoProtocol(**options))


FAMILIES["spin_echo"] = ({f.name for f in fields(SpinEchoProtocol)}, _spin_echo)


@family(lines=True)
def gradient_echo(
    w: Writer, *, tr_ms: float, te_ms: float, flip_deg: float, dummies: int | None = None,
    rf_spoil_deg: float = 117.0, partitions: int | None = None,
) -> None:  # fmt: skip
    """Spoiled by a gradient and by a quadratic RF phase, lines in order. With ``partitions`` it is
    a 3-D acquisition: ``slice_mm`` is the slab, phase-encoded along z into that many partitions,
    ``(kz, ky)`` in that nesting, and the spoiler turns across a partition."""
    tr, te = raster("tr_ms", tr_ms), raster("te_ms", te_ms)
    flip, skip = flip_angle("flip_deg", flip_deg, 90.0), dummy_count(dummies, tr_ms)
    nz, ny = partition_count(partitions), len(w.rows)
    for i in range(skip + nz * ny):
        start, phase = w.time, rf_spoil_deg * i * (i + 1) / 2
        k, j = divmod(i - skip, ny) if i >= skip else (nz // 2, w.centre)
        spoiled_line(
            w, w.rows[j], flip, phase, te, kz=w.kz(k, nz),
            most=nz // 2 * 1e3 / w.g.slice_mm, turns=nz, sampled=i >= skip,
        )  # fmt: skip
        until(w, start, tr, "tr_ms")


@family(lines=True)
def _balanced_ssfp(w: Writer, *, tr_ms: float, flip_deg: float, dummies: int | None = None) -> None:
    """Every gradient balanced, RF phase alternating, echo half way, after a half-angle pulse."""
    skip = dummy_count(dummies, tr_ms)
    balanced_train(w, tr_ms, flip_angle("flip_deg", flip_deg), [None] * skip + w.rows)


def _train(refocus_deg: float | Sequence[float], echo_train: int) -> list[float]:
    if isinstance(refocus_deg, (int, float)):
        return [flip_angle("refocus_deg", refocus_deg)] * echo_train
    if len(refocus_deg) != echo_train:
        raise ValueError(
            f"refocus_deg must be one angle or {echo_train} of them, got {len(refocus_deg)}"
        )
    return [flip_angle("refocus_deg", a) for a in refocus_deg]


def _views(
    rows: list[int], ny: int, nz: int, echo_train: int, centre: int
) -> list[list[tuple[int, int]]]:
    """``(kz, ky)`` indices per shot and echo of the ``rows`` of ``ny``. Lines are ranked by their distance from the k-space
    centre, each axis in units of its own half width (ties by ``kz``, then ``ky``), and cut into
    ``echo_train`` groups of one line per shot: the innermost group is read at echo ``centre``,
    the next ones at the echoes next to it, the earlier of two first."""
    near = sorted(
        ((k, r) for k in range(nz) for r in rows),
        key=lambda v: (((v[1] - ny // 2) * nz) ** 2 + ((v[0] - nz // 2) * ny) ** 2, v),
    )
    order = sorted(range(echo_train), key=lambda e: (abs(e - centre), e))
    rank = {e: i for i, e in enumerate(order)}
    shots = len(rows) * nz // echo_train
    return [[near[rank[e] * shots + s] for e in range(echo_train)] for s in range(shots)]


def _linear_views(
    rows: list[int], ny: int, nz: int, echo_train: int, centre: int
) -> list[list[tuple[int, int]]]:
    """``_views`` with the lines ranked by ``ky`` (ties by ``kz``): the echo number rises with ``ky``
    and wraps once, away from the centre line, which is read at echo ``centre``."""
    if not 0 < centre < echo_train - 1:
        raise ValueError(
            f"view_order linear needs te_ms from 2 to {echo_train - 1} echo spacings: at the first "
            "or last echo its wrap falls on the k-space centre; radial serves those"
        )
    lines = [(k, r) for r in rows for k in range(nz)]
    shots = len(rows) * nz // echo_train
    middle = lines.index((nz // 2, ny // 2)) // shots
    group = {e: (e - centre + middle) % echo_train for e in range(echo_train)}
    return [[lines[group[e] * shots + s] for e in range(echo_train)] for s in range(shots)]


_VIEW_ORDERS = {"radial": _views, "linear": _linear_views}


@family(lines=True)
def _fast_spin_echo(
    w: Writer, *, tr_ms: float, te_ms: float, echo_train: int, echo_spacing_ms: float,
    refocus_deg: float | Sequence[float] = 180.0, ti_ms: float | None = None,
    dummies: int | None = None, partitions: int | None = None, selective: bool = True, view_order: str = "radial",
    restore: bool = False,
) -> None:  # fmt: skip
    """A CPMG train. The centre of k-space is read at ``te_ms``, a multiple of the echo spacing, and
    lines farther out at echoes farther from it. ``ti_ms`` adds an inversion (FLAIR, STIR), counted
    from the inversion to the excitation. ``refocus_deg`` is one angle or one per echo. With
    ``partitions`` it is a 3-D acquisition as ``gradient_echo``'s: ``slice_mm`` is the slab, kz is
    encoded before and rewound after every readout, crushers turn across a partition, and
    ``selective=False`` drops the slab-select gradient of every pulse. ``view_order`` is ``radial``
    (``_views``) or ``linear`` (``_linear_views``), in a slice as in a slab. ``restore`` refocuses once more after
    the last readout and turns that echo back to z with a 90 degree pulse, so that fluid starts the next
    repetition with more magnetisation (fast recovery, driven equilibrium)."""
    tr, te = raster("tr_ms", tr_ms), raster("te_ms", te_ms)
    esp, ny = raster("echo_spacing_ms", echo_spacing_ms), w.g.matrix[0]
    nz = partition_count(partitions)
    if esp % 20:
        raise ValueError(f"echo_spacing_ms must be a multiple of 0.02 ms, got {echo_spacing_ms}")
    if echo_train < 1 or len(w.rows) * nz % echo_train:
        raise ValueError(f"echo_train {echo_train} must divide the {len(w.rows) * nz} lines")
    angles = _train(refocus_deg, echo_train)
    if te % esp or te // esp > echo_train:
        raise ValueError(
            f"te_ms {te_ms} must be one of the {echo_train} multiples of {echo_spacing_ms} ms"
        )
    if not isinstance(selective, bool) or (partitions is None and not selective):
        raise ValueError(f"selective must be a bool, False only with partitions, got {selective!r}")
    if not isinstance(restore, bool):
        raise ValueError(f"restore must be a bool, got {restore!r}")
    choice("view_order", view_order, _VIEW_ORDERS)
    half, crush = (w.half if selective else 0.0), w.crush
    half_refocus = w.half_refocus if selective else 0.0
    if partitions is not None:
        turn = nz * 1e3 / w.g.slice_mm
        crush = math.ceil(half_refocus / turn + 3) * turn - half_refocus
    views = _VIEW_ORDERS[view_order](w.rows, ny, nz, echo_train, te // esp - 1)
    before = int(esp // 2 - w.after_pulse - w.to_echo) // 10 * 10
    after = esp - 2 * w.after_pulse - before - w.read_us
    if min(before, after) < 100:
        raise ValueError(f"echo_spacing_ms {echo_spacing_ms} is too short for this readout")
    skip = dummy_count(dummies, tr_ms)
    for shot in range(-skip, len(views)):
        start = w.time
        if ti_ms is not None:
            w.pulse(180.0, 0.0, "i", select=selective)
            w.spoiler(2 * nz, 2000 if partitions is None else 3000)
            until(w, start, raster("ti_ms", ti_ms), "ti_ms")
        w.pulse(90.0, 0.0, "e", select=selective)
        to_echo: Any = {"x": w.read_pre, "z": crush - half}
        w.move(esp // 2 - 2 * w.after_pulse, "echo_spacing_ms", **to_echo)
        for e, angle in enumerate(angles):
            k, line = views[shot][e] if shot >= 0 else (nz // 2, ny // 2)
            ky, kz = w.ky(line), w.kz(k, nz)
            w.pulse(angle, 90.0, "r", select=selective)
            w.move(before, "echo_spacing_ms", y=ky, z=crush + kz)
            w.read(sampled=shot >= 0)
            w.move(after, "echo_spacing_ms", x=w.read_pre - w.read_post, y=-ky, z=crush - kz)
        if restore:
            w.pulse(angles[-1], 90.0, "r", select=selective)
            w.move(esp // 2 - 2 * w.after_pulse, "echo_spacing_ms", **to_echo)
            w.pulse(90.0, 180.0, "o", select=selective)
        w.spoiler(5 if partitions is None else 2 * nz)
        until(w, start, tr, "tr_ms")


@family(lines=True)
def _inversion_recovery(
    w: Writer, *, tr_ms: float, te_ms: float, ti_ms: float, dummies: int | None = None
) -> None:
    """An inversion before every spin echo."""
    _fast_spin_echo(
        w, tr_ms=tr_ms, te_ms=te_ms, echo_train=1, echo_spacing_ms=te_ms, ti_ms=ti_ms,
        dummies=dummies,
    )  # fmt: skip
