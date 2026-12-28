"""Families that label blood and image after a delay: ``pseudo_continuous_labelling``, ``vessel_encoded_labelling`` and
``velocity_selective_labelling``, each read by one echo-planar train.

One file is one ``condition``, ``label`` or ``control``, with the same timing; their difference is the labelled blood.
The players of this library do not carry blood from the label to the tissue: the files play on tissue at rest,
and ``perfusion_kinetics`` makes objects of labelled blood that has arrived. The default values of the trains
are assumptions of the usual size."""

from __future__ import annotations

import math
from collections.abc import Sequence

from spectramr_io.nuclei import GAMMA_HZ_PER_T
from spectramr_io.sequence_blocks import Writer, flip_angle, raster, until, up
from spectramr_io.sequence_events import block, hann, hard_pulse, pulse_row
from spectramr_io.sequence_library import _family
from spectramr_io.sequence_parts import choice, whole
from spectramr_io.sequence_planar import echo_time, gradient_planar

__all__: list[str] = []

_CONDITIONS = ("control", "label")


def _image(w: Writer, te_ms: float, flip_deg: float, delay_ms: float) -> None:
    """The image, excited ``delay_ms`` after now."""
    until(w, w.time, raster("delay_ms", delay_ms) - w.after_pulse, "delay_ms")
    gradient_planar(
        w, echo_time(te_ms, refocused=False), flip_angle("flip_deg", flip_deg, 90.0), sampled=True
    )
    w.spoiler(5)


def _pulse_train(
    w: Writer, *, control: bool, label_ms: float, label_offset_mm: float, label_flip_deg: float,
    label_pulse_us: int, label_spacing_us: int, label_grad_mt_m: float, mean_grad_mt_m: float,
    balanced: bool, turn: Sequence[float] = (0.0, 0.0), turn_phase: float = 0.0,
) -> None:  # fmt: skip
    """The Hann pulses of a pseudo-continuous label at ``label_offset_mm`` from the slice. ``turn`` (cycles/m along x and
    y) is played after a pulse and taken back after the next one, whose phase is ``turn_phase`` more."""
    if not isinstance(balanced, bool):
        raise ValueError(f"balanced must be a bool, got {balanced!r}")
    us, each = (
        whole("label_pulse_us", label_pulse_us, 20),
        raster("label_spacing_us", label_spacing_us * 1e-3),
    )
    if us % 20:
        raise ValueError(f"label_pulse_us must be a multiple of 20, got {us}")
    if not math.isfinite(label_offset_mm):
        raise ValueError(f"label_offset_mm must be finite, got {label_offset_mm}")
    if not 0 <= mean_grad_mt_m < label_grad_mt_m:
        raise ValueError(
            f"mean_grad_mt_m {mean_grad_mt_m} must be from 0 and below label_grad_mt_m {label_grad_mt_m}"
        )
    peak, mean = (g * 1e-3 * GAMMA_HZ_PER_T for g in (label_grad_mt_m, mean_grad_mt_m))
    mean = 0.0 if control and balanced else mean
    ramp = up(peak / w.slew)
    rest = each - 2 * ramp - us
    back = peak * (us + ramp) * 1e-6 - mean * each * 1e-6
    fall, low = w._trapezoid(rest, back) if rest > 0 else (0, math.inf)
    sides = [w._trapezoid(rest, t) if rest > 0 else (0, math.inf) for t in turn]
    if max(low, *(abs(a) for _, a in sides)) > w.grad:
        raise ValueError(
            f"label_spacing_us {label_spacing_us} is too short for the gradients of the label"
        )
    on, end = ramp + us, each - rest
    z = [
        (0, 0.0),
        (ramp, peak),
        (on, peak),
        (end, 0.0),
        (end + fall, -low),
        (each - fall, -low),
        (each, 0.0),
    ]
    place = (w.g.slice_offset_mm + label_offset_mm) * 1e-3
    hz, shape = peak * place, hann(us, flip_angle("label_flip_deg", label_flip_deg))
    for n in range(round(raster("label_ms", label_ms) / each)):
        odd = n % 2
        # The phase that blood at the plane gathers from pulse to pulse, and half a turn in the control.
        turns = mean * each * 1e-6 * place * n + (0.5 * odd if control else 0.0) + turn_phase * odd
        turns -= hz * us * 0.5e-6  # the phase asked for is that at the centre
        rf = pulse_row(w, shape, "p", phase_deg=360 * turns, delay_us=ramp, hz=hz)
        x, y = (
            [
                (0, 0.0),
                (end, 0.0),
                (end + r, a * (1 - 2 * odd)),
                (each - r, a * (1 - 2 * odd)),
                (each, 0.0),
            ]
            for r, a in sides
        )
        block(w, each, rf=rf, grads=(x, y, z))
    w.spoiler(4)


@_family(lines=True)
def _pseudo_continuous_labelling(
    w: Writer, *, condition: str, te_ms: float, label_ms: float = 1800.0, delay_ms: float = 1800.0,
    label_offset_mm: float = -90.0, label_flip_deg: float = 23.0, label_pulse_us: int = 500,
    label_spacing_us: int = 1000, label_grad_mt_m: float = 10.0, mean_grad_mt_m: float = 1.0,
    balanced: bool = False, flip_deg: float = 90.0,
) -> None:  # fmt: skip
    """Short pulses under a gradient whose mean is not 0 turn the blood that flows through a plane
    ``label_offset_mm`` from the slice, as an adiabatic sweep does. In the control every other pulse has the opposite
    sign, and its mean gradient is 0 if ``balanced``. ``delay_ms`` runs from the end of the label's spoiler to the
    excitation. Its pulses have a frequency offset: play it with ``pulses=FullPulses()``."""
    choice("condition", condition, _CONDITIONS)
    _pulse_train(
        w, control=condition == "control", label_ms=label_ms, label_offset_mm=label_offset_mm,
        label_flip_deg=label_flip_deg, label_pulse_us=label_pulse_us, label_spacing_us=label_spacing_us,
        label_grad_mt_m=label_grad_mt_m, mean_grad_mt_m=mean_grad_mt_m, balanced=balanced,
    )  # fmt: skip
    _image(w, te_ms, flip_deg, delay_ms)


@_family(lines=True)
def _vessel_encoded_labelling(
    w: Writer, *, labelled_mm: Sequence[float], control_mm: Sequence[float], te_ms: float,
    label_ms: float = 1800.0, delay_ms: float = 1800.0, label_offset_mm: float = -90.0,
    label_flip_deg: float = 23.0, label_pulse_us: int = 500, label_spacing_us: int = 1000,
    label_grad_mt_m: float = 10.0, mean_grad_mt_m: float = 1.0, flip_deg: float = 90.0,
) -> None:  # fmt: skip
    """The pseudo-continuous label with a gradient in the plane between its pulses that turns the blood at
    ``control_mm`` ``(x, y)`` by half a turn against that at ``labelled_mm``, forth and back: the first vessel is
    labelled, the second sees the control. Between them the label changes gradually, and it repeats every other such
    distance. A file with the two exchanged, and the two of ``pseudo_continuous_labelling``, complete the set."""
    apart = [(float(c) - float(a)) * 1e-3 for a, c in zip(labelled_mm, control_mm, strict=True)]
    size = math.hypot(*apart) if len(apart) == 2 else 0.0
    if not (math.isfinite(size) and size > 0):
        raise ValueError(
            f"labelled_mm and control_mm must be two places (x, y), got {labelled_mm}, {control_mm}"
        )
    turn = [d / (2 * size**2) for d in apart]
    here = sum(t * float(a) * 1e-3 for t, a in zip(turn, labelled_mm, strict=True))
    _pulse_train(
        w, control=False, label_ms=label_ms, label_offset_mm=label_offset_mm, label_flip_deg=label_flip_deg,
        label_pulse_us=label_pulse_us, label_spacing_us=label_spacing_us, label_grad_mt_m=label_grad_mt_m,
        mean_grad_mt_m=mean_grad_mt_m, balanced=False, turn=turn, turn_phase=here,
    )  # fmt: skip
    _image(w, te_ms, flip_deg, delay_ms)


@_family(lines=True)
def _velocity_selective_labelling(
    w: Writer, *, condition: str, te_ms: float, cutoff_cm_s: float = 2.0, velocity_axis: str = "z",
    preparation_ms: float = 20.0, delay_ms: float = 1500.0, hard_us: int = 480, flip_deg: float = 90.0,
) -> None:  # fmt: skip
    """Everything is tipped, refocused twice and tipped back within ``preparation_ms``, between the centres of
    the hard pulses of 90, 180, 180 and -90 degrees. Four lobes turn a spin of velocity ``v`` along
    ``velocity_axis`` by ``pi v / cutoff_cm_s`` and leave ``cos`` of it along z, so laminar flow faster than the cut-off
    is saturated and tissue keeps all but its T2 decay. In the control all lobes have one sign, which spares
    any constant velocity. ``hard_us`` is the length of the 180."""
    choice("condition", condition, _CONDITIONS)
    choice("velocity_axis", velocity_axis, ("x", "y", "z"))
    if not (math.isfinite(cutoff_cm_s) and cutoff_cm_s > 0):
        raise ValueError(f"cutoff_cm_s must be positive, got {cutoff_cm_s}")
    whole_us, us = raster("preparation_ms", preparation_ms), whole("hard_us", hard_us, 20)
    if whole_us % 80 or us % 40:
        raise ValueError("preparation_ms must be a multiple of 0.08 ms and hard_us of 40")
    quarter = whole_us // 4
    # Lobes of one length in the middle of each quarter of the time, beside the longer pulse.
    lobe = 2 * ((quarter - us) // 20 * 10)
    if lobe < 100:
        raise ValueError(
            f"preparation_ms {preparation_ms} is too short for its pulses and gradients"
        )
    # As the spins see them the lobes are +, +, -, -, with a first moment of four quarters times their area.
    area = 1.0 / (2 * cutoff_cm_s * 1e-2) / (4 * quarter * 1e-6)
    # Every 180 turns the sign of what came before.
    signs = (1, -1, 1, -1) if condition == "label" else (1, 1, 1, 1)
    first = w.time + us // 4
    pulses = [(90.0, 0.0, 0, us // 2), (180.0, 90.0, quarter, us), (180.0, 90.0, 3 * quarter, us)]
    lobes = iter(enumerate(signs))
    hard_pulse(w, *pulses[0][:2], "p", us // 2)
    for flip, phase, at, length in [*pulses[1:], (90.0, 180.0, whole_us, us // 2)]:
        for _ in range(1 if at in (quarter, whole_us) else 2):
            i, sign = next(lobes)
            until(w, first, quarter * i + quarter // 2 - lobe // 2, "preparation_ms")
            w.move(lobe, "cutoff_cm_s", **{velocity_axis: sign * area})
        until(w, first, at - length // 2, "preparation_ms")
        hard_pulse(w, flip, phase, "p", length)
    w.spoiler(4)
    _image(w, te_ms, flip_deg, delay_ms)
