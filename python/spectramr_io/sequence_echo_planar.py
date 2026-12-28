"""The ``spin_echo_planar`` family: ``echo_planar`` with a refocusing pulse at half the echo time."""

from __future__ import annotations

from spectramr_io.sequence_blocks import (
    Writer,
    dummy_count,
    flip_angle,
    planar_train,
    raster,
    until,
)
from spectramr_io.sequence_library import _family

__all__: list[str] = []


@_family
def _spin_echo_planar(
    w: Writer, *, te_ms: float, tr_ms: float | None = None, flip_deg: float = 90.0,
    dummies: int | None = None,
) -> None:  # fmt: skip
    """All lines after one excitation and one 180, in alternating directions: the centre of k-space is read at the spin
    echo, ``te_ms``. Without ``tr_ms`` the only excitation starts from equilibrium."""
    te, flip = raster("te_ms", te_ms), flip_angle("flip_deg", flip_deg, 90.0)
    if te % 20:
        raise ValueError(f"te_ms must be a multiple of 0.02 ms, got {te_ms}")
    if tr_ms is None and dummies:
        raise ValueError("spin_echo_planar: dummies need a tr_ms")
    skip, ramp = (0 if tr_ms is None else dummy_count(dummies, tr_ms)), 1500
    for shot in range(-skip, 1):
        start = w.time
        middle = start + w.after_pulse
        w.pulse(flip, 0.0, "e")
        # Before the 180 every moment has the opposite sign.
        w.move(ramp, "te_ms", x=w.read_pre, y=-w.ky(0), z=w.crush - w.half)
        until(w, middle, te // 2 - w.after_pulse, "te_ms")
        w.pulse(180.0, 90.0, "r")
        w.move(ramp, "te_ms", z=w.crush)
        planar_train(w, middle + te, sampled=shot == 0)
        w.spoiler(5)
        if tr_ms is not None:
            until(w, start, raster("tr_ms", tr_ms), "tr_ms")
