"""Echo times under a millisecond: ``ultrashort_echo`` (half pulses and spokes from the centre) and ``zero_echo``
(a hard pulse under the readout gradient).

``switch_us`` is the time the hardware needs from the end of a pulse to the first sample: the coil rings down, the
transmit switch turns and the receiver wakes. Nothing is read before it."""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.sequence_blocks import TBW, Writer, dummy_count, flip_angle, raster, until, up
from spectramr_io.sequence_events import block, pulse_row
from spectramr_io.sequence_library import _family
from spectramr_io.sequence_noncartesian import REWIND_US, square
from spectramr_io.sequence_parts import whole
from spectramr_io.sequence_trajectories import sphere_directions, spoke_angles

__all__: list[str] = []

_DESIGNED = ("excitation", "refocusing", "inversion", "slice_offset_mm", "read_offset_mm")


def _switch(switch_us: float) -> int:
    if not (math.isfinite(switch_us) and switch_us >= 0):
        raise ValueError(f"switch_us must be 0 or more, got {switch_us}")
    return math.ceil(switch_us - 1e-9)


def _half_pulse(w: Writer, flip_deg: float) -> tuple[Any, int, int, int]:
    """``(samples in Hz, us of the block, rise, fall)``: the first half of the writer's sinc. While the gradient
    falls the pulse is slowed down with it (VERSE), so that it ends, at its peak, with the gradient."""
    import numpy as np

    whole_us, fall = w.rf_us // 2, w.rise
    flat = up(whole_us - fall / 2)
    if whole_us < fall:
        raise ValueError(
            f"pulse_ms {w.g.pulse_ms} is too short for half a pulse on the {fall} us of a ramp"
        )
    t = np.arange(flat + fall) + 0.5
    speed = np.clip((flat + fall - t) / fall, None, 1.0)
    # The time left on the unslowed pulse: that of a gradient of full size for the moment still to come.
    left = np.where(t < flat, flat - t + fall / 2, speed**2 * fall / 2) / w.rf_us
    shape = np.sinc(TBW * left) * (0.54 + 0.46 * np.cos(2 * np.pi * left)) * speed
    return shape * flip_deg / 360 / (shape.sum() * 1e-6), w.rise + flat + fall, w.rise, fall


@_family(without=_DESIGNED)
def _ultrashort_echo(
    w: Writer, *, tr_ms: float, te_us: float, flip_deg: float, switch_us: float = 0.0,
    spokes: int | None = None, golden_angle: bool = False, dummies: int | None = None,
    rf_spoil_deg: float = 117.0,
) -> None:  # fmt: skip
    """Every spoke from the centre is read twice, after half pulses under a positive and a negative slice gradient (label
    ``SET`` 0 and 1): the sum of the two has the slice of the whole pulse of ``pulse_ms`` and needs no rephaser.
    ``te_us`` runs from the end of the pulse to the start of the readout gradient, where sampling starts too, on its ramp.
    ``spokes`` defaults to ``pi * nx`` directions. One of the pair alone excites far outside the slice."""
    square(w, "ultrashort_echo")
    te = raster("te_us", te_us * 1e-3)
    if te < _switch(switch_us):
        raise ValueError(f"te_us {te_us:g} is within the switch_us {switch_us:g} of the hardware")
    if not isinstance(golden_angle, bool):
        raise ValueError(f"golden_angle must be a bool, got {golden_angle!r}")
    tr, flip = raster("tr_ms", tr_ms), flip_angle("flip_deg", flip_deg, 90.0)
    nx, skip = w.g.matrix[1], dummy_count(dummies, tr_ms)
    count = math.ceil(math.pi * nx) if spokes is None else whole("spokes", spokes)
    angles = spoke_angles(count, golden=golden_angle, half=True).tolist()
    kmax = nx * 500.0 / w.g.fov_mm[1]
    flat = up(max(kmax / w.read_amp * 1e6 - w.read_rise / 2, 10))
    samples = math.floor((w.read_rise / 2 + kmax / w.read_amp * 1e6) / w.g.dwell_us + 0.5)
    reach = w.read_amp * (w.read_rise + flat) * 1e-6
    rf_hz, us, rise, fall = _half_pulse(w, flip)
    shape = [(0, 0.0), (rise, 1.0), (us - fall, 1.0), (us, 0.0)]
    select = w.select * (us - rise / 2 - fall / 2) * 1e-6
    for i in range(skip + 2 * count):
        start, phase, sampled = w.time, rf_spoil_deg * (i // 2) * (i // 2 + 1) / 2, i >= skip
        spoke, second = divmod(max(i - skip, 0), 2)
        sign, angle = 1 - 2 * second, angles[spoke]
        rf = pulse_row(w, rf_hz, "e", phase_deg=phase, delay_us=rise, centre_us=float(len(rf_hz)))
        block(w, us, rf=rf, grads=(None, None, [(t, g * sign * w.select) for t, g in shape]))
        w.wait(te, "te_us")
        if sampled:
            w.mark(SET=second)
        w.ray(angle, samples, flat, phase_deg=phase, sampled=sampled)
        # Whole turns of the slice from pulse to pulse, with the gradient of the next one.
        ahead = select if i < skip or second else -select
        back = -reach * math.cos(angle), -reach * math.sin(angle)
        w.move(REWIND_US, "tr_ms", x=back[0], y=back[1], z=w.spoil - ahead)
        until(w, start, tr, "tr_ms")


@_family(without=(*_DESIGNED, "pulse_ms"))
def _zero_echo(
    w: Writer, *, tr_ms: float, flip_deg: float, pulse_us: int = 8, switch_us: float = 0.0,
    spokes: int | None = None, volume: bool = True, dummies: int = 0, rf_spoil_deg: float = 117.0,
) -> None:  # fmt: skip
    """The readout gradient stays on: it turns a little before each hard pulse of ``pulse_us``, and the free induction
    decay is encoded from the pulse on. The samples within half the pulse and ``switch_us`` are lost, a
    gap at the centre of k-space that grows with the bandwidth (``encode(text).k`` shows it); no echo time is shorter.

    ``volume`` reads a ball of ``spokes`` directions along a spiral from pole to pole, by default ``pi nx^2``, and needs
    ``slice_mm`` equal to ``fov_mm``; without it they turn in the plane, ``pi nx`` of them, for a thin object. The pulse
    must not be longer than two dwells, or the gradient makes it miss the edge of the field of view."""
    square(w, "zero_echo")
    if not isinstance(volume, bool):
        raise ValueError(f"volume must be a bool, got {volume!r}")
    if volume and not math.isclose(w.g.slice_mm, w.g.fov_mm[1]):
        raise ValueError(
            f"zero_echo: a volume needs slice_mm {w.g.slice_mm:g} equal to fov_mm {w.g.fov_mm}"
        )
    if whole("pulse_us", pulse_us) > 2 * w.g.dwell_us:
        raise ValueError(f"pulse_us {pulse_us} is longer than two dwells of {w.g.dwell_us:g} us")
    import numpy as np

    tr, flip = raster("tr_ms", tr_ms), flip_angle("flip_deg", flip_deg, 90.0)
    nx, skip = w.g.matrix[1], whole("dummies", dummies, 0)
    count = (
        math.ceil(math.pi * nx * (nx if volume else 1))
        if spokes is None
        else whole("spokes", spokes)
    )
    if volume:
        ways = sphere_directions(count)
    else:
        angles = spoke_angles(count, golden=False, half=True)
        ways = np.stack([np.cos(angles), np.sin(angles), 0 * angles], 1)
    # Lead-in at the first direction, and the last one is held.
    g = np.concatenate([np.repeat(ways[:1], skip + 1, 0), ways[1:]]) * w.read_amp
    before = np.concatenate([np.zeros((1, 3)), g[:-1]])
    step = up(max(float(np.abs(g[1:] - before[1:]).max(initial=0.0)) / w.slew, 10))
    ramps = [w.read_rise] + [step] * (len(g) - 1)
    pad = up(pulse_us) - pulse_us
    kmax = nx * 500.0 / w.g.fov_mm[1]
    gap = max(up(_switch(switch_us) - pad), 0)  # the pulse block ends ``pad`` after the pulse
    late = pulse_us / 2 + pad + gap
    samples = math.floor((kmax / w.read_amp * 1e6 - late) / w.g.dwell_us + 1e-9)
    if samples < 1:
        raise ValueError(
            f"switch_us {switch_us:g} leaves no sample of a readout this fast; raise dwell_us"
        )
    read = gap + up(samples * w.g.dwell_us)
    rf_hz = np.full(pulse_us, flip / 360 / (pulse_us * 1e-6))
    for i, (old, new, ramp) in enumerate(zip(before.tolist(), g.tolist(), ramps, strict=True)):
        phase, us = rf_spoil_deg * i * (i + 1) / 2, ramp + up(pulse_us)
        rf = pulse_row(w, rf_hz, "e", phase_deg=phase, delay_us=ramp)
        turn = [[(0, p), (ramp, q), (us, q)] for p, q in zip(old, new, strict=True)]
        block(w, us, rf=rf, grads=turn)
        hold = tr - step - up(pulse_us)
        if hold < read:
            raise ValueError(
                f"tr_ms {tr_ms:g} is too short: a repetition needs {(tr - hold + read) * 1e-3:g} ms"
            )
        block(
            w, hold, samples=samples if i >= skip else 0, delay_us=gap, phase_deg=phase,
            grads=[[(0, q), (hold, q)] for q in new],
        )  # fmt: skip
    block(w, w.read_rise, grads=[[(0, q), (w.read_rise, 0.0)] for q in g[-1].tolist()])
