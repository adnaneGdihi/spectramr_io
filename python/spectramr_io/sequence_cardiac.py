"""Families of the heart: ``late_gadolinium`` (an inversion recovery that nulls the healthy myocardium) and ``molli``
(images along one recovery, for a map of T1).

The heart beats every ``rr_ms``, a constant of the file: the reader of Pulseq files takes no trigger event, so none is
written. The centre of every image is read ``trigger_delay_ms`` after an R wave; the first R wave is the start of the file."""

from __future__ import annotations

from collections.abc import Sequence

from spectramr_io.sequence_blocks import Writer, flip_angle, raster, until
from spectramr_io.sequence_library import _family
from spectramr_io.sequence_parts import balanced_train, spoiled_line, whole

__all__ = ["molli_inversion_times"]


def _inverted(w: Writer, centre: int, ti_ms: float) -> None:
    """An inversion of everything whose centre lies ``ti_ms`` before the time ``centre``."""
    until(w, centre, -raster("ti_ms", ti_ms) - w.after_pulse, "trigger_delay_ms")
    w.pulse(180.0, 0.0, "i", select=False)
    w.spoiler(2, 2000)


@_family(lines=True)
def _late_gadolinium(
    w: Writer, *, rr_ms: float, trigger_delay_ms: float, ti_ms: float, segments: int,
    echo_spacing_ms: float, te_ms: float, flip_deg: float, beats: int = 2,
    reference_flip_deg: float | None = None, dummies: int = 2, rf_spoil_deg: float = 117.0,
) -> None:  # fmt: skip
    """Every ``beats`` heartbeats an inversion and, ``ti_ms`` after it, ``segments`` lines as spoiled gradient echoes
    ``echo_spacing_ms`` apart; the centre of k-space is read at the TI. ``reference_flip_deg`` reads the same lines
    one beat later with that small flip angle, as the phase reference of a phase-sensitive image (label ``SET`` 0
    the image, 1 the reference). ``dummies`` counts inversions."""
    if len(w.rows) % whole("segments", segments):
        raise ValueError(f"segments {segments} must divide the {len(w.rows)} lines")
    if whole("beats", beats) < 2 and reference_flip_deg is not None:
        raise ValueError("reference_flip_deg needs beats from 2")
    rr, delay = raster("rr_ms", rr_ms), raster("trigger_delay_ms", trigger_delay_ms)
    te, each = raster("te_ms", te_ms), raster("echo_spacing_ms", echo_spacing_ms)
    flips = [flip_angle("flip_deg", flip_deg, 90.0)]
    if reference_flip_deg is not None:
        flips.append(flip_angle("reference_flip_deg", reference_flip_deg, 90.0))
    shots = len(w.rows) // segments
    before, pulses = w.rows.index(w.g.matrix[0] // 2) // shots, 0
    for shot in range(-whole("dummies", dummies, 0), shots):
        start = w.time
        _inverted(w, start + delay, ti_ms)
        for image, flip in enumerate(flips):
            until(w, start, image * rr + delay - before * each - w.after_pulse, "ti_ms")
            for row in w.rows[max(shot, 0) :: shots]:
                begin, phase = w.time, rf_spoil_deg * pulses * (pulses + 1) / 2
                pulses += 1
                if shot >= 0 and len(flips) > 1:
                    w.mark(SET=image)
                spoiled_line(w, row, flip, phase, te, sampled=shot >= 0)
                until(w, begin, each, "echo_spacing_ms")
        until(w, start, beats * rr, "rr_ms")


def molli_inversion_times(
    scheme: Sequence[Sequence[int]], ti_ms: Sequence[float], rr_ms: float
) -> list[float]:
    """The time in ms from the last inversion to the centre of each image of ``molli``, in the order of ``SET``."""
    return [
        ti + i * rr_ms for (images, _), ti in zip(scheme, ti_ms, strict=True) for i in range(images)
    ]


@_family(lines=True)
def _molli(
    w: Writer, *, rr_ms: float, trigger_delay_ms: float, tr_ms: float, flip_deg: float = 35.0,
    scheme: Sequence[Sequence[int]] = ((5, 3), (3, 0)), ti_ms: Sequence[float] = (100.0, 180.0),
    catalysts: int = 5,
) -> None:  # fmt: skip
    """Modified Look-Locker inversion recovery: after each inversion one balanced image per heartbeat, all at
    ``trigger_delay_ms``. ``scheme`` holds ``(images, beats of rest)`` for each inversion, by default 5(3)3, and
    ``ti_ms`` the time from each inversion to the centre of its first image; ``molli_inversion_times`` gives them all.
    The label ``SET`` is the image. ``catalysts`` repetitions precede the lines of every image. The readouts drive the
    recovery, so the fitted T1* needs the Look-Locker correction, and the T1 stays a few percent low."""
    scheme = [
        (whole("scheme: images", n), whole("scheme: beats of rest", rest, 0)) for n, rest in scheme
    ]
    if len(scheme) != len(ti_ms) or not scheme:
        raise ValueError(
            f"ti_ms must hold one time per inversion of scheme, {len(scheme)}, got {list(ti_ms)}"
        )
    rr, delay = raster("rr_ms", rr_ms), raster("trigger_delay_ms", trigger_delay_ms)
    flip, tr = flip_angle("flip_deg", flip_deg), raster("tr_ms", tr_ms)
    lead = whole("catalysts", catalysts, 0)
    # From the start of a train to the centre of the pulse that reads the centre of k-space.
    middle = tr // 2 + (lead + w.rows.index(w.g.matrix[0] // 2)) * tr + w.after_pulse
    beat = image = 0
    for (images, rest), ti in zip(scheme, ti_ms, strict=True):
        _inverted(w, beat * rr + delay, ti)
        for _ in range(images):
            until(w, beat * rr, delay - middle, "ti_ms")
            w.mark(SET=image)
            balanced_train(w, tr_ms, flip, [None] * lead + w.rows)
            w.spoiler(3)
            beat, image = beat + 1, image + 1
        beat += rest
