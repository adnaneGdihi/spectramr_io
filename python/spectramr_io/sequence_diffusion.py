"""Diffusion-weighted families: ``diffusion_echo_planar`` (a spin echo) and ``steam`` (a stimulated echo).

One file is one encoding. A pair of equal lobes along ``b_direction`` is scaled until the ``b`` that the
reader computes from all gradients, those of the image among them, is ``b_value``. The lobes last as
long as ``te_ms`` allows, or ``lobe_ms``, whatever ``b_value`` is: the files of a series share their timing.
Without ``b_value`` there are no lobes, and the image has the small ``b`` of its own gradients."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from spectramr_io.pulseq import read_pulseq
from spectramr_io.sequence_blocks import Geometry, Writer, until
from spectramr_io.sequence_options import dummy_count, echo_time, flip_angle, raster
from spectramr_io.sequence_parts import PREPHASE_US
from spectramr_io.sequence_pathway import pathway, solved_area
from spectramr_io.sequence_planar import (
    planar_lead,
    ramp_of,
    refocused_planar,
    repeated,
)
from spectramr_io.sequence_registry import family

__all__ = ["STEAM_ORDERS"]

#: The orders of ``sequence_pathway`` of a stimulated echo: transverse, stored, turned back.
STEAM_ORDERS = (-1, 0, 1)


def _direction(v: Sequence[float]) -> tuple[float, ...]:
    size = math.hypot(*v) if len(v) == 3 else 0.0
    if not (math.isfinite(size) and size > 0):
        raise ValueError(f"b_direction must be (x, y, z), not all 0, got {v!r}")
    return tuple(float(c) / size for c in v)


def _lobe_us(lobe_ms: float | None, free: float) -> int:
    longest = int(free) // 10 * 10
    if lobe_ms is None:
        us = longest
    elif (us := raster("lobe_ms", lobe_ms)) > longest:
        raise ValueError(f"lobe_ms {lobe_ms} does not fit: te_ms leaves {longest * 1e-3:g} ms")
    if us < 100:
        raise ValueError("te_ms is too short for a diffusion lobe")
    return us


def _area(
    b_value: float, separation_us: float, us: int, build: Callable[[Writer, float], None], g: Geometry,
    weighting: Callable[[str], float],
) -> float:  # fmt: skip
    """The lobe area that gives ``b_value`` in the file that ``build`` writes with it."""
    if not (math.isfinite(b_value) and b_value >= 0):
        raise ValueError(f"b_value must be 0 or more, got {b_value}")
    if b_value == 0:
        return 0.0

    def trial(area: float) -> float:
        w = Writer(g)
        build(w, area)
        return weighting(w.text("trial"))

    # Stejskal and Tanner for lobes as long as they last, from below.
    root = 2 * math.pi * math.sqrt((separation_us - us / 3) * 1e-6)
    return solved_area(b_value, trial, 0.8 * math.sqrt(b_value * 1e6) / root)


def _pair(w: Writer, us: int, area: float, along: tuple[float, ...]) -> None:
    x, y, z = (area * c for c in along)
    w.move(us, "b_value", x=x, y=y, z=z)


@family(lines=True, without=("acs_lines",))
def _diffusion_echo_planar(
    w: Writer, *, te_ms: float, b_value: float = 0.0, b_direction: Sequence[float] = (1.0, 0.0, 0.0),
    lobe_ms: float | None = None, tr_ms: float | None = None, flip_deg: float = 90.0,
    dummies: int | None = None,
) -> None:  # fmt: skip
    """``spin_echo_planar`` with a lobe on either side of the 180 (Stejskal and Tanner)."""
    te, flip = echo_time(te_ms, refocused=True), flip_angle("flip_deg", flip_deg, 90.0)
    along = _direction(b_direction)
    ramp = ramp_of(w, w.crush)
    used = 2 * w.after_pulse + ramp
    us = _lobe_us(lobe_ms, te // 2 - max(used, w.after_pulse + ramp + planar_lead(w)))

    def shot(on: Writer, area: float, sampled: bool = True) -> None:
        refocused_planar(on, te, flip, sampled=sampled, lobe=lambda: _pair(on, us, area, along))

    apart = te // 2  # both lobes follow a ramp of the same length after their pulse
    area = _area(b_value, apart, us, shot, w.g, lambda t: read_pulseq(t.encode()).timeline()[0].b)
    repeated(w, tr_ms, dummies, lambda on: shot(w, area, on))


@family(lines=True)
def _steam(
    w: Writer, *, tr_ms: float, te_ms: float, tm_ms: float, b_value: float = 0.0,
    b_direction: Sequence[float] = (1.0, 0.0, 0.0), lobe_ms: float | None = None,
    dummies: int | None = None,
) -> None:  # fmt: skip
    """Three pulses of 90 degrees and the stimulated echo at ``te_ms + tm_ms`` after the first, one line per
    ``tr_ms``. Half the magnetisation is stored along z for ``tm_ms``, where it decays with T1, so long diffusion
    times cost little signal. Read its k-space with ``encode(text, orders=STEAM_ORDERS)``."""
    te, tm, along = (
        echo_time(te_ms, refocused=True),
        raster("tm_ms", tm_ms),
        _direction(b_direction),
    )
    tr, half = raster("tr_ms", tr_ms), te // 2
    crush = 2 * w.spoil  # from pulse centre to pulse centre, and from the third pulse to the echo
    ramp = w.lasting(PREPHASE_US, w.read_pre, w.ky_most, crush - w.half)
    after = half - w.after_pulse - ramp - w.to_echo
    us = _lobe_us(lobe_ms, min(half - 2 * w.after_pulse - ramp, after))

    def shot(on: Writer, area: float, row: int = w.g.matrix[0] // 2, sampled: bool = True) -> None:
        middle = on.time + on.after_pulse
        on.pulse(90.0, 0.0, "e")
        on.move(ramp, "te_ms", z=crush - 2 * on.half)
        _pair(on, us, area, along)
        until(on, middle, half - on.after_pulse, "te_ms")
        on.pulse(90.0, 0.0, "o")
        # Of another size than the crushers, so that no other echo comes back at the readout.
        on.spoiler(7, 2000)
        until(on, middle, half + tm - on.after_pulse, "tm_ms")
        on.pulse(90.0, 0.0, "o")
        on.move(ramp, "te_ms", x=-on.read_pre, y=on.ky(row), z=crush - on.half)
        _pair(on, us, area, along)
        on.wait(int(middle + te + tm - on.to_echo - on.time) // 10 * 10, "te_ms")
        on.read(sampled=sampled)
        on.spoiler(5, y=-on.ky(row))

    area = _area(
        b_value, half + tm, us, shot, w.g,
        lambda t: pathway(read_pulseq(t.encode()), STEAM_ORDERS)[0]["b"],
    )  # fmt: skip
    for i in range(-dummy_count(dummies, tr_ms), len(w.rows)):
        start = w.time
        shot(w, area, w.rows[i if i >= 0 else w.centre], i >= 0)
        until(w, start, tr, "tr_ms")
