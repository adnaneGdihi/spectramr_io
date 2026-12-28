"""The ``spin_echo_planar`` family: ``echo_planar`` with a refocusing pulse at half the echo time."""

from __future__ import annotations

from spectramr_io.sequence_blocks import Writer, dummy_count, flip_angle, raster, until
from spectramr_io.sequence_library import _family

__all__: list[str] = []


@_family
def _spin_echo_planar(
    w: Writer, *, te_ms: float, tr_ms: float | None = None, flip_deg: float = 90.0,
    dummies: int | None = None,
) -> None:  # fmt: skip
    """All lines after one excitation and one 180, in alternating directions: the centre of k-space is read at the spin
    echo, ``te_ms``. Without ``tr_ms`` the only excitation starts from equilibrium."""
    te, flip, ny = raster("te_ms", te_ms), flip_angle("flip_deg", flip_deg, 90.0), w.g.matrix[0]
    if te % 20:
        raise ValueError(f"te_ms must be a multiple of 0.02 ms, got {te_ms}")
    if tr_ms is None and dummies:
        raise ValueError("spin_echo_planar: dummies need a tr_ms")
    skip, blip, ramp = (0 if tr_ms is None else dummy_count(dummies, tr_ms)), 300, 1500
    lead = ny // 2 * (w.read_us + blip) + w.to_echo
    for shot in range(-skip, 1):
        start = w.time
        middle = start + w.after_pulse
        w.pulse(flip, 0.0, "e")
        # Before the 180 every moment has the opposite sign.
        w.move(ramp, "te_ms", x=w.read_pre, y=-w.ky(0), z=w.crush - w.half)
        until(w, middle, te // 2 - w.after_pulse, "te_ms")
        w.pulse(180.0, 90.0, "r")
        w.move(ramp, "te_ms", z=w.crush)
        w.wait(int(middle + te - lead - w.time) // 10 * 10, "te_ms")
        for i in range(ny):
            w.read(sign=1 - 2 * (i % 2), sampled=shot == 0)
            if i < ny - 1:
                w.move(blip, "the blip", y=w.ky(1) - w.ky(0))
        w.spoiler(5)
        if tr_ms is not None:
            until(w, start, raster("tr_ms", tr_ms), "tr_ms")
