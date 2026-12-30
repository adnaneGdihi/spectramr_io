"""The echo-planar trains that the writers of ``sequence_library`` share: a gradient echo or a spin echo,
of the rows of ``w.rows``, once or every ``tr_ms``."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from itertools import pairwise

from spectramr_io.sequence_blocks import Writer, until
from spectramr_io.sequence_options import dummy_count, raster

__all__ = [
    "gradient_planar", "planar_lead", "planar_train", "ramp_of", "refocused_planar", "repeated",
]  # fmt: skip

_BLIP_US = 300
_RAMP_US = 1500


def _blip_us(w: Writer, kz: Sequence[float]) -> int:
    steps = (b - a for a, b in pairwise(kz))
    return w.lasting(_BLIP_US, w.ky(w.g.acceleration) - w.ky(0), *steps)


def planar_lead(w: Writer, kz: Sequence[float] = ()) -> float:
    """us from the start of the train to the centre of k-space."""
    return w.centre * (w.read_us + _blip_us(w, kz)) + w.to_echo


def ramp_of(w: Writer, after: float) -> int:
    """us of the moments on either side of a refocusing pulse, ``after`` that on z behind it."""
    return w.lasting(_RAMP_US, w.read_pre, w.ky(w.rows[0]), w.crush - w.half, after)


def planar_train(
    w: Writer, echo_us: float, *, sampled: bool, kz: Sequence[float] = (), still_mm: float = 0.0
) -> None:
    """Every row in alternating directions, the centre of k-space at the time ``echo_us``. ``kz`` holds the
    partition moment of each row, which the blips step between; the receiver turns with it as a spin at ``still_mm``."""
    w.wait(int(echo_us - planar_lead(w, kz) - w.time) // 10 * 10, "te_ms")
    blip = _blip_us(w, kz)
    for i in range(len(w.rows)):
        w.read(
            sign=1 - 2 * (i % 2), sampled=sampled, phase_deg=0.36 * kz[i] * still_mm if kz else 0.0
        )
        if i < len(w.rows) - 1:
            dz = kz[i + 1] - kz[i] if kz else 0.0
            w.move(blip, "the blip", y=w.ky(w.g.acceleration) - w.ky(0), z=dz)


def gradient_planar(
    w: Writer, te: int, flip: float, *, sampled: bool, kz: Sequence[float] = (),
    offset_mm: float | None = None, still_mm: float = 0.0,
) -> None:  # fmt: skip
    """One excitation and its train, a gradient echo ``te`` us after it."""
    start = w.time
    w.pulse(flip, 0.0, "e", offset_mm=offset_mm)
    y, z = w.ky(w.rows[0]), (kz[0] if kz else 0.0) - w.half
    w.stretch(_RAMP_US, "te_ms", x=-w.read_pre, y=y, z=z)
    planar_train(w, start + w.after_pulse + te, sampled=sampled, kz=kz, still_mm=still_mm)


def refocused_planar(
    w: Writer, te: int, flip: float, *, sampled: bool, kz: Sequence[float] = (),
    offset_mm: float | None = None, still_mm: float = 0.0,
    lobe: Callable[[], None] = lambda: None,
) -> None:  # fmt: skip
    """One excitation, a 180 at ``te / 2`` and the train about the spin echo. ``lobe`` plays a gradient on
    either side of the 180."""
    middle, after = w.time + w.after_pulse, w.crush + (kz[0] if kz else 0.0)
    ramp = ramp_of(w, after)
    w.pulse(flip, 0.0, "e", offset_mm=offset_mm)
    # Before the 180 every moment has the opposite sign.
    w.move(ramp, "te_ms", x=w.read_pre, y=-w.ky(w.rows[0]), z=w.crush - w.half)
    lobe()
    until(w, middle, te // 2 - w.after_pulse, "te_ms")
    w.pulse(180.0, 90.0, "r", offset_mm=offset_mm)
    w.move(ramp, "te_ms", z=after)
    lobe()
    planar_train(w, middle + te, sampled=sampled, kz=kz, still_mm=still_mm)


def repeated(
    w: Writer, tr_ms: float | None, dummies: int | None, shot: Callable[[bool], None]
) -> None:
    """``shot(sampled)`` and a spoiler every ``tr_ms``, the last one sampled; once from equilibrium without
    ``tr_ms``."""
    if tr_ms is None and dummies:
        raise ValueError("an echo-planar family: dummies need a tr_ms")
    skip = 0 if tr_ms is None else dummy_count(dummies, tr_ms)
    for i in range(-skip, 1):
        start = w.time
        shot(i == 0)
        w.spoiler(5)
        if tr_ms is not None:
            until(w, start, raster("tr_ms", tr_ms), "tr_ms")
