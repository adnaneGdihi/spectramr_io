"""The echo-planar trains that the writers of ``sequence_library`` share: a gradient echo or a spin echo,
of the rows of ``w.rows``, once or every ``tr_ms``."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from spectramr_io.sequence_blocks import Writer, dummy_count, raster, until

__all__ = [
    "RAMP_US", "echo_time", "gradient_planar", "planar_lead", "planar_train", "refocused_planar", "repeated",
]  # fmt: skip

_BLIP_US = 300
RAMP_US = 1500


def _centre(w: Writer) -> int:
    """The echo of the train that reads ky = 0."""
    if w.g.acs_lines:
        raise ValueError(
            "acs_lines: an echo-planar train has steps of one size; read them in a file of their own"
        )
    return w.rows.index(w.g.matrix[0] // 2)


def planar_lead(w: Writer) -> float:
    """us from the start of the train to the centre of k-space."""
    return _centre(w) * (w.read_us + _BLIP_US) + w.to_echo


def planar_train(
    w: Writer, echo_us: float, *, sampled: bool, kz: Sequence[float] = (), still_mm: float = 0.0
) -> None:
    """Every row in alternating directions, the centre of k-space at the time ``echo_us``. ``kz`` holds the
    partition moment of each row, which the blips step between; the receiver turns with it as a spin at ``still_mm``."""
    w.wait(int(echo_us - planar_lead(w) - w.time) // 10 * 10, "te_ms")
    for i in range(len(w.rows)):
        w.read(
            sign=1 - 2 * (i % 2), sampled=sampled, phase_deg=0.36 * kz[i] * still_mm if kz else 0.0
        )
        if i < len(w.rows) - 1:
            dz = kz[i + 1] - kz[i] if kz else 0.0
            w.move(_BLIP_US, "the blip", y=w.ky(w.g.acceleration) - w.ky(0), z=dz)


def gradient_planar(
    w: Writer, te: int, flip: float, *, sampled: bool, kz: Sequence[float] = (),
    offset_mm: float | None = None, still_mm: float = 0.0,
) -> None:  # fmt: skip
    """One excitation and its train, a gradient echo ``te`` us after it."""
    start = w.time
    w.pulse(flip, 0.0, "e", offset_mm=offset_mm)
    w.move(RAMP_US, "te_ms", x=-w.read_pre, y=w.ky(w.rows[0]), z=(kz[0] if kz else 0.0) - w.half)
    planar_train(w, start + w.after_pulse + te, sampled=sampled, kz=kz, still_mm=still_mm)


def refocused_planar(
    w: Writer, te: int, flip: float, *, sampled: bool, kz: Sequence[float] = (),
    offset_mm: float | None = None, still_mm: float = 0.0,
    lobe: Callable[[], None] = lambda: None,
) -> None:  # fmt: skip
    """One excitation, a 180 at ``te / 2`` and the train about the spin echo. ``lobe`` plays a gradient on
    either side of the 180."""
    middle = w.time + w.after_pulse
    w.pulse(flip, 0.0, "e", offset_mm=offset_mm)
    # Before the 180 every moment has the opposite sign.
    w.move(RAMP_US, "te_ms", x=w.read_pre, y=-w.ky(w.rows[0]), z=w.crush - w.half)
    lobe()
    until(w, middle, te // 2 - w.after_pulse, "te_ms")
    w.pulse(180.0, 90.0, "r", offset_mm=offset_mm)
    w.move(RAMP_US, "te_ms", z=w.crush + (kz[0] if kz else 0.0))
    lobe()
    planar_train(w, middle + te, sampled=sampled, kz=kz, still_mm=still_mm)


def echo_time(te_ms: float, *, refocused: bool) -> int:
    te = raster("te_ms", te_ms)
    if refocused and te % 20:
        raise ValueError(f"te_ms must be a multiple of 0.02 ms, got {te_ms}")
    return te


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
