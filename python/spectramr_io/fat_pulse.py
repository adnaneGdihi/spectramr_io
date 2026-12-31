"""A fat saturation pulse with a bandwidth, before every excitation. SIMULATED.

``ScannerErrors.fat_suppression`` as a number removes a share of the signal of fat wherever fat lies. A
:class:`FatPulse` in its place is played on every cell: a long weak pulse at the frequency of fat, a spoiler, and the wait
until the excitation, by the Bloch equations of ``saturation:prepare``. It sees the chemical shift, the field that the tissue makes, the B0 of
the scanner and B1+, so it leaves fat where the field is off and takes water where the field puts it on the line of fat.

The cells keep the longitudinal magnetisation that the pulse leaves, as a weight of their proton density, and the sequence is played
unchanged: the pulse is not in the ``.seq`` file and must fit its idle time. Assumptions: ``docs/scanner-twin.md``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import wraps
from itertools import pairwise
from typing import Any

from spectramr_io import _native
from spectramr_io.nuclei import GAMMA_MHZ_T

__all__ = ["FatPulse", "pulse_weight", "weighted", "with_fat_pulse"]

#: Equal steps of the pulse, at least, and per ms: the weight is off by 1e-3 with the pulse of the defaults, 3e-3 with twice
#: its bandwidth.
_STEPS, _PER_MS = 64, 8


@dataclass(frozen=True)
class FatPulse:
    """A Gaussian pulse ``exp(-pi (bandwidth t)^2)`` of ``pulse_ms`` that turns magnetisation at ``offset_ppm`` from water by
    ``flip_deg``. ``bandwidth_hz`` None is the distance of ``offset_ppm`` from water at the field of the scan. ``delay_ms`` is from its end to
    the middle of the excitation, with the spoiler. The defaults are the pulse of the spin-echo EPI example of PyPulseq
    (10.21105/joss.01725), written for 2.89 T; at low field 8 ms is too short to spare water.

    ``every_ms`` None: one pulse per excitation of the sequence, in the steady state of its TR, or from equilibrium with a
    single excitation. A number: pulses that far apart, as when a multi-slice scan plays one before every slice, whose steady state
    without excitations the slice is in."""

    flip_deg: float = 110.0
    pulse_ms: float = 8.0
    offset_ppm: float = -3.45
    bandwidth_hz: float | None = None
    delay_ms: float = 9.0
    every_ms: float | None = None

    def __post_init__(self) -> None:
        for name in ("flip_deg", "pulse_ms", "bandwidth_hz", "every_ms"):
            v = getattr(self, name)
            if v is None and name in ("bandwidth_hz", "every_ms"):
                continue
            if isinstance(v, bool) or not (math.isfinite(v) and v > 0):
                raise ValueError(f"FatPulse: {name} must be positive, got {v!r}")
        if not (math.isfinite(self.offset_ppm) and self.offset_ppm != 0):
            raise ValueError(f"FatPulse: offset_ppm must not be 0, got {self.offset_ppm!r}")
        if not (math.isfinite(self.delay_ms) and self.delay_ms >= 0):
            raise ValueError(f"FatPulse: delay_ms must not be negative, got {self.delay_ms!r}")
        if self.every_ms is not None and self.every_ms < self.pulse_ms + self.delay_ms:
            raise ValueError("FatPulse: every_ms is shorter than the pulse and its delay")

    def steps(self, field_t: float) -> tuple[list[float], float]:
        """Relative amplitudes of equal steps of the pulse and the amplitude in uT that they are relative to."""
        width = self.bandwidth_hz or abs(self.offset_ppm) * GAMMA_MHZ_T * field_t
        count = max(_STEPS, 2 * math.ceil(self.pulse_ms * _PER_MS / 2))
        step = self.pulse_ms * 1e-3 / count
        shape = [
            math.exp(-math.pi * (width * (i + 0.5 - count / 2) * step) ** 2) for i in range(count)
        ]
        return shape, self.flip_deg / 360.0 / (GAMMA_MHZ_T * sum(shape) * step)


def _cycle(seq: Any, pulse: FatPulse) -> tuple[float, float, bool]:
    """``(TR ms, flip, steady)`` of the cycle that ``pulse`` recurs in with ``seq``, or a refusal."""

    def refuse(what: str) -> ValueError:
        return ValueError(f"FatPulse: {what}")

    if not all(
        excites or refocuses for excites, refocuses in _native.sequence_pulse_roles(seq.native)
    ):
        raise refuse(
            "a sequence with an inversion pulse, or one that restores the fluid, is not served"
        )
    events = seq.timeline()
    at = sorted({e.t_excitation_s for e in events})
    gaps = [b - a for a, b in pairwise(at)]
    needs = pulse.pulse_ms + pulse.delay_ms
    if gaps:
        if max(gaps) - min(gaps) > 1e-6:
            raise refuse("the excitations of the sequence are not evenly spaced")
        last = max(float(e.sample_times_s[-1]) - e.t_excitation_s for e in events)
        if needs > (idle := (min(gaps) - last) * 1e3):
            raise refuse(
                f"the pulse and its delay take {needs:.1f} ms, and the sequence leaves {idle:.1f} ms between "
                "a readout and the next excitation"
            )
    if pulse.every_ms is not None:
        return pulse.every_ms, 0.0, True
    if gaps:
        return gaps[0] * 1e3, float(events[0].flip_excitation_deg), True
    return 10.0 * needs, 0.0, False


def _fields(maps: Any, scanner: Any, shape: tuple[int, int, int], device: Any) -> tuple[Any, Any]:
    """B0 in Hz and B1+ of the scanner ``(L, h, w)`` where the cells lie."""
    import numpy as np
    import torch

    from spectramr_io import scanner_errors
    from spectramr_io.scanner_fields import positions
    from spectramr_io.scanner_volume import _layered

    b0, b1 = (_layered(n, getattr(scanner, n), shape, device) for n in ("b0_hz", "b1_scale"))
    motion = scanner.errors.motion
    varies = any(isinstance(v, torch.Tensor) for v in (scanner.b0_hz, scanner.b1_scale))
    if not varies or not scanner_errors._moving(motion):
        return b0, b1
    distinct = np.unique(scanner_errors._pose_table(motion), axis=0)
    if len(distinct) > 1 or shape[0] > 1:
        raise ValueError(
            "FatPulse: a map of B0 or B1+ that the patient moves through during the scan is not served; give numbers, "
            "or give the patient the field with carry_b0"
        )
    matrix = tuple(n // maps.oversample for n in shape[1:])
    where = positions(shape[1:], matrix, maps.fov_mm, device=device)
    grid = (maps.oversample, matrix, maps.fov_mm, 1, 1, float(maps.slice_mm), 0.0)
    moves = [(scanner_errors.rotation(distinct[0, 3:]), distinct[0, :3])]
    seen = scanner_errors.moved_fields(torch.stack((b0, b1)), where, moves, grid)[0]
    return seen[:1], seen[1:]


def pulse_weight(seq: Any, layers: Sequence[Any], scanner: Any, threads: int | None = None) -> Any:
    """``(L, h, w)``: the longitudinal magnetisation that ``scanner.errors.fat_suppression`` leaves for the
    excitations of ``seq``, over that without the pulse; below 0 where it is inverted."""
    import torch

    from spectramr_io import dispatch
    from spectramr_io.contrast_signal import FROZEN
    from spectramr_io.saturation_entries import PREPARE
    from spectramr_io.tissue_maps import total_ppm

    pulse, first = scanner.errors.fat_suppression, layers[0]
    if any(FROZEN in getattr(m, "record", {}) for m in layers):
        raise ValueError("FatPulse: maps of a frozen contrast hold no T1 to saturate")
    tr_ms, flip, steady = _cycle(seq, pulse)
    shape = (len(layers), *first.pd.shape)
    cells = [torch.stack([getattr(m, n) for m in layers]) for n in ("t1_ms", "t2_ms", "pd")]
    cells.append(torch.stack([total_ppm(m) for m in layers]))
    b0, b1 = _fields(first, scanner, shape, first.pd.device)
    steps, amplitude = pulse.steps(float(first.field_t))
    spec = _native.SaturationSpec(
        field_t=float(first.field_t), solutes=[], bound_t1_s=1.0, lineshape="super_lorentzian", pulse=steps,
        step_s=pulse.pulse_ms * 1e-3 / len(steps), pulses=1, gap_s=0.0, delay_s=pulse.delay_ms * 1e-3,
        tr_s=tr_ms * 1e-3, flip_deg=flip, steady=steady, images=[[pulse.offset_ppm, amplitude]],
        fields=None,
    )  # fmt: skip
    # Water alone: no bound pool and no solutes.
    pools = first.pd.new_zeros((4, *shape))
    return dispatch.op(PREPARE, *cells, b0, b1, pools, spec=spec, threads=threads)[0]


def weighted(
    run: Callable[..., Any], scale: Callable[[Any], Any], weight: Any, scanner: Any,
    seed: int | None, name: str = "signal",
) -> Any:  # fmt: skip
    """``run(maps, scanner, seed)`` of the maps ``scale(weight)``, whose density is times ``weight``. A density is positive:
    cells with a weight below 0 are played alone and subtracted. ``name`` is the field of the samples."""
    from spectramr_io.scanner_twin import _convert

    if not bool((weight < 0).any()):
        return run(scale(weight), scanner, seed)
    exact = replace(scanner, digitiser=None)
    up, down = (
        run(scale(w.clamp(min=0.0)), exact, s) for w, s in ((weight, seed), (-weight, None))
    )
    return _convert(replace(up, **{name: getattr(up, name) - getattr(down, name)}), scanner)


def with_fat_pulse(name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """A scan ``(seq, maps or layers, scanner, *, noise_seed, ...)`` that plays a :class:`FatPulse` of
    its scanner; ``name`` is the field of its result that holds the samples."""

    def wrap(run: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(run)
        def played(seq: Any, maps: Any, scanner: Any, **kw: Any) -> Any:
            from spectramr_io.tissue_maps import Slab

            pulse = getattr(getattr(scanner, "errors", None), "fat_suppression", None)
            stack = isinstance(maps, Slab)
            # The layers of a Slab come back to ``scan`` one by one.
            if not isinstance(pulse, FatPulse) or (stack and name == "kspace"):
                return run(seq, maps, scanner, **kw)
            maps = list(maps.layers) if stack else maps
            one = not isinstance(maps, (list, tuple))
            layers = [maps] if one else maps
            weight = pulse_weight(seq, layers, scanner, kw.get("threads"))
            plain = replace(scanner, errors=replace(scanner.errors, fat_suppression=0.0))

            def scale(w: Any) -> Any:
                some = [replace(m, pd=m.pd * v) for m, v in zip(layers, w, strict=True)]
                return some[0] if one else some

            def of(some: Any, on: Any, seed: int | None) -> Any:
                return run(seq, some, on, **{**kw, "noise_seed": seed})

            return weighted(of, scale, weight, plain, kw.get("noise_seed"), name)

        return played

    return wrap
