"""Pulseq writers of the common sequence families, one registered function each.

``write_sequence(family, **options)`` returns the text of a signed 1.5.0 ``.seq`` file, which
``read_pulseq`` loads and ``scanner_twin.play`` plays. Every family takes the options of
:class:`~spectramr_io.sequence_blocks.Geometry` (``matrix``, ``fov_mm``, ``slice_mm``, ``dwell_us``,
``pulse_ms``, gradient limits) and its own; :func:`family_options` lists them. An option a family does
not have is refused by name, and so is a timing the gradients cannot play.

``radial`` and ``spiral`` (``sequence_noncartesian``) need a gridding NUFFT; the other families
sample the full Cartesian matrix. Pulses are slice selective, crushers and spoilers whole
turns across the slice (of a 3-D fast spin echo: across a partition). ``dummies`` repetitions precede the first line; by default they last 3 s.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import fields, is_dataclass, replace
from functools import partial
from typing import Any

from spectramr_io._kept import Kept, frozen
from spectramr_io.pulseq import PulseqSequence, SpinEchoProtocol, read_pulseq, write_spin_echo
from spectramr_io.sequence_blocks import (
    Geometry,
    Writer,
    dummy_count,
    flip_angle,
    raster,
    until,
)
from spectramr_io.sequence_noncartesian import radial, spiral
from spectramr_io.sequence_parts import partition_count, spoiled_line

__all__ = ["families", "family_options", "parsed_sequence", "write_sequence"]

#: Family to its options and the writer that takes them.
_FAMILIES: dict[str, tuple[set[str], Callable[..., str]]] = {}
_GEOMETRY = {f.name for f in fields(Geometry)}
#: The options of the geometry that leave out phase encodes.
_LINES = {"partial_fourier", "acceleration", "acs_lines"}
_PARSED = Kept(32)


def _family(
    build: Callable[..., None] | None = None, *, lines: bool = False, without: Iterable[str] = ()
) -> Callable[..., Any]:
    """Registers ``build`` under its name. ``lines``: it plays ``w.rows`` and takes the options that thin them;
    ``without`` names the options of the geometry it does not use."""
    if build is None:
        return partial(_family, lines=lines, without=without)
    name = build.__name__.lstrip("_")
    geometry = _GEOMETRY - set(without) - (set() if lines else _LINES)

    def write(**options: Any) -> str:
        w = Writer(Geometry(**{k: options.pop(k) for k in geometry & set(options)}))
        build(w, **options)
        return w.text(name)

    _FAMILIES[name] = ((set(inspect.signature(build).parameters) - {"w"}) | geometry, write)
    return build


def _spin_echo(**options: Any) -> str:
    options.setdefault("lines", list(range(options["matrix"][0])))
    return write_spin_echo(SpinEchoProtocol(**options))


_FAMILIES["spin_echo"] = ({f.name for f in fields(SpinEchoProtocol)}, _spin_echo)


_family(radial)
_family(spiral)


def families() -> tuple[str, ...]:
    """The names ``write_sequence`` takes."""
    return tuple(sorted(_FAMILIES))


def family_options(family: str) -> tuple[str, ...]:
    """The options of ``family``."""
    if family not in _FAMILIES:
        raise ValueError(f"unknown sequence family {family!r}; known: {list(families())}")
    return tuple(sorted(_FAMILIES[family][0]))


def write_sequence(family: str, **options: Any) -> str:
    """The text of a ``.seq`` file of ``family``."""
    known = family_options(family)
    if unknown := sorted(set(options) - set(known)):
        raise ValueError(f"{family} has no option {unknown}; it takes {list(known)}")
    return _FAMILIES[family][1](**options)


def _typed(value: Any) -> Any:
    """``value`` as part of a key that tells 1 from 1.0 and True, which some options refuse."""
    if isinstance(value, (list, tuple)):
        return tuple(_typed(v) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        return type(value), tuple(_typed(getattr(value, f.name)) for f in fields(value))
    return type(value), frozen(value)


def parsed_sequence(family: str, *, ideal_spoiling: bool = False, **options: Any) -> PulseqSequence:
    """``read_pulseq`` of :func:`write_sequence`. The last few files are kept, so that scans of one
    protocol also share what is kept of a parsed sequence, such as the plan of a play."""
    key = family, ideal_spoiling, tuple((name, _typed(options[name])) for name in sorted(options))
    make = lambda: read_pulseq(  # noqa: E731
        write_sequence(family, **options).encode(), ideal_spoiling=ideal_spoiling
    )
    kept = _PARSED.of(None, key, make)
    return replace(kept, definitions=dict(kept.definitions))


@_family(lines=True)
def _gradient_echo(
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
        k, j = divmod(i - skip, ny) if i >= skip else (nz // 2, w.rows.index(w.g.matrix[0] // 2))
        spoiled_line(
            w, w.rows[j], flip, phase, te, kz=(k - nz // 2) * 1e3 / w.g.slice_mm,
            most=nz // 2 * 1e3 / w.g.slice_mm, turns=nz, sampled=i >= skip,
        )  # fmt: skip
        until(w, start, tr, "tr_ms")


@_family(lines=True)
def _balanced_ssfp(w: Writer, *, tr_ms: float, flip_deg: float, dummies: int | None = None) -> None:
    """Every gradient balanced, RF phase alternating, echo half way, after a half-angle pulse."""
    tr = raster("tr_ms", tr_ms)
    flip, skip, ny = flip_angle("flip_deg", flip_deg), dummy_count(dummies, tr_ms), len(w.rows)
    if tr % 20:
        raise ValueError(f"tr_ms must be a multiple of 0.02 ms, got {tr_ms}")
    side = int(tr // 2 - w.after_pulse - w.to_echo) // 10 * 10
    rest = tr - 2 * w.after_pulse - side - w.read_us
    if side < 100 or rest < 100:
        raise ValueError(f"tr_ms {tr_ms} is too short for this matrix, dwell and pulse")
    # The half-angle pulse, half a repetition before the first whole one.
    w.pulse(flip / 2, 180.0, "e")
    w.move(tr // 2 - 2 * w.after_pulse, "tr_ms", z=-2 * w.half)
    for i in range(skip + ny):
        ky, phase = (w.ky(w.rows[i - skip]) if i >= skip else 0.0), 180.0 * (i % 2)
        w.pulse(flip, phase, "e")
        w.move(side, "tr_ms", x=-w.read_pre, y=ky, z=-w.half)
        w.read(phase_deg=phase, sampled=i >= skip)
        w.move(rest, "tr_ms", x=-w.read_post, y=-ky, z=-w.half)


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


@_family(lines=True)
def _fast_spin_echo(
    w: Writer, *, tr_ms: float, te_ms: float, echo_train: int, echo_spacing_ms: float,
    refocus_deg: float | Sequence[float] = 180.0, ti_ms: float | None = None,
    dummies: int | None = None, partitions: int | None = None, selective: bool = True, view_order: str = "radial",
) -> None:  # fmt: skip
    """A CPMG train. The centre of k-space is read at ``te_ms``, a multiple of the echo spacing, and
    lines farther out at echoes farther from it. ``ti_ms`` adds an inversion (FLAIR, STIR), counted
    from the inversion to the excitation. ``refocus_deg`` is one angle or one per echo. With
    ``partitions`` it is a 3-D acquisition as ``gradient_echo``'s: ``slice_mm`` is the slab, kz is
    encoded before and rewound after every readout, crushers turn across a partition, and
    ``selective=False`` drops the slab-select gradient of every pulse; ``view_order`` is ``radial``
    (``_views``) or ``linear`` (``_linear_views``)."""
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
    if view_order not in _VIEW_ORDERS:
        raise ValueError(f"unknown view_order {view_order!r}; known: {sorted(_VIEW_ORDERS)}")
    if partitions is None and view_order != "radial":
        raise ValueError(f"view_order {view_order!r} needs partitions; a slice is read radially")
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
            if partitions is None:
                w.move(2000, "ti_ms", z=2 * w.spoil)
            else:
                w.spoiler(2 * nz)
            until(w, start, raster("ti_ms", ti_ms), "ti_ms")
        w.pulse(90.0, 0.0, "e", select=selective)
        w.move(esp // 2 - 2 * w.after_pulse, "echo_spacing_ms", x=w.read_pre, z=crush - half)
        for e, angle in enumerate(angles):
            k, line = views[shot][e] if shot >= 0 else (nz // 2, ny // 2)
            ky, kz = w.ky(line), (k - nz // 2) * 1e3 / w.g.slice_mm
            w.pulse(angle, 90.0, "r", select=selective)
            w.move(before, "echo_spacing_ms", y=ky, z=crush + kz)
            w.read(sampled=shot >= 0)
            w.move(after, "echo_spacing_ms", x=w.read_pre - w.read_post, y=-ky, z=crush - kz)
        w.spoiler(5 if partitions is None else 2 * nz)
        until(w, start, tr, "tr_ms")


@_family(lines=True)
def _inversion_recovery(
    w: Writer, *, tr_ms: float, te_ms: float, ti_ms: float, dummies: int | None = None
) -> None:
    """An inversion before every spin echo."""
    _fast_spin_echo(
        w, tr_ms=tr_ms, te_ms=te_ms, echo_train=1, echo_spacing_ms=te_ms, ti_ms=ti_ms,
        dummies=dummies,
    )  # fmt: skip


# Each registers its families.
from spectramr_io import (  # noqa: E402,F401
    sequence_cardiac,
    sequence_diffusion,
    sequence_echo_planar,
    sequence_fingerprint,
    sequence_flow,
    sequence_labelling,
    sequence_multi_echo,
    sequence_multislice,
    sequence_prepared,
    sequence_ultrashort,
)
