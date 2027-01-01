"""The phase of every cell of an object at one sample of a scan, apart by cause.

``play`` returns signals, in which all causes of a phase are summed. :func:`phase_budget` follows the coherence
that the last excitation makes, and a refocusing pulse turns, and gives for a cell at ``r``

.. math:: \\phi = \\phi_{rx} + \\phi_{rf} - 2\\pi\\,(k \\cdot r + f_{scanner}\\,\\tau + f_{tissue}\\,\\tau + \\int f_c\\,dt)

with ``tau`` the net dephasing time, 0 at a spin echo, ``f_c`` the concomitant field and ``phi_rf`` what the phases of
the pulses leave against that of the receiver, half a turn for a refocusing pulse of the phase of the excitation. The signs are those of
``play``: a spin of positive frequency has a falling phase, where the solvers ``b0_two_echo``, ``b0_multi_echo`` and
``r2star_b0_lm`` take ``exp(+2 pi i f t)`` and so return the negative of the field of a simulated image.

Left out: what an earlier excitation leaves (a balanced or unspoiled scan), a phase of the transmit field, which
``ScannerCondition`` does not hold, and the errors of ``ScannerErrors`` and ``EchoError``, which are refused. SIMULATED.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np

from spectramr_io import _native
from spectramr_io.nuclei import GAMMA_HZ_PER_T, GAMMA_MHZ_T
from spectramr_io.pulseq import PulseqSequence
from spectramr_io.scanner_factor import concomitant_hz
from spectramr_io.scanner_fields import positions
from spectramr_io.scanner_twin import ScannerCondition, object_coils
from spectramr_io.sequence_pathway import pulse_times
from spectramr_io.tissue_maps import total_ppm

__all__ = ["PhaseBudget", "phase_budget"]

#: Step of the concomitant integral, s: the gradient raster of a ``.seq`` file.
_RASTER_S = 1e-5


@dataclass(frozen=True)
class PhaseBudget:
    """Radians, not wrapped, float64 ``(h, w)`` on the object grid; ``receive`` is ``(coil, h, w)``. ``encoding`` is the
    part an image reconstruction takes out again. ``k`` is in cycles/m, ``tau_s`` the net dephasing time."""

    encoding: Any
    scanner_field: Any
    tissue_field: Any
    concomitant: Any
    receive: Any
    pulses: float
    k: tuple[float, float, float]
    tau_s: float

    @property
    def image(self) -> Any:
        """The phase ``(h, w)`` that is left in an image whose coils are combined with their maps."""
        return self.scanner_field + self.tissue_field + self.concomitant + self.pulses

    @property
    def total(self) -> Any:
        """The phase ``(coil, h, w)`` of the signal of each cell in each coil."""
        return self.encoding + self.image + self.receive


def refuse_unfollowed(seq: PulseqSequence, maps: Any, scanner: ScannerCondition) -> None:
    """Raise for what :func:`phase_budget` leaves out."""
    if scanner.errors is not None and scanner.errors.active():
        raise ValueError("phase_budget: ScannerCondition.errors are not in it")
    if scanner.echo is not None:
        raise ValueError("phase_budget: ScannerCondition.echo is not in it")
    if getattr(maps, "flow", None) is not None:
        raise ValueError("phase_budget: moving blood is not in it")
    if getattr(maps, "layers", ()):
        raise ValueError("phase_budget: takes one layer of a slab at a time")
    if float(scanner.field_t) != float(maps.field_t):
        raise ValueError(
            f"phase_budget: scanner.field_t {scanner.field_t} differs from maps.field_t {maps.field_t}"
        )
    if tuple(seq.gradient_gain) != (1.0, 1.0, 1.0):
        raise ValueError("phase_budget: a sequence with gradient_gain is not in it")


class Coherence(NamedTuple):
    """What the last excitation makes, from there to one sample: times in s, ``turn`` that of a refocusing pulse between,
    ``k`` in cycles/m and ``pulses`` as in :class:`PhaseBudget`."""

    k: np.ndarray
    start: float
    turn: float | None
    end: float
    pulses: float

    @property
    def tau_s(self) -> float:
        late = self.start if self.turn is None else 2.0 * self.turn - self.start
        return self.end - late


def coherence(
    seq: PulseqSequence, field_t: float, readout: int | None, sample: int | None = None
) -> Coherence:
    """The :class:`Coherence` at ``sample`` of ``readout``, each by default the nearest to the centre of k-space."""
    events = seq.timeline()
    if not events:
        raise ValueError("phase_budget: the sequence reads no sample")
    if readout is None:
        readout = int(np.argmin([float(np.square(e.k).sum(1).min()) for e in events]))
    if not 0 <= readout < len(events):
        raise ValueError(f"phase_budget: readout {readout} of {len(events)}")
    event = events[readout]
    m = int(np.square(event.k).sum(1).argmin()) if sample is None else sample
    if not 0 <= m < len(event.k):
        raise ValueError(f"phase_budget: sample {m} of {len(event.k)}")
    start, turn, end = event.t_excitation_s, event.t_refocusing_s, float(event.sample_times_s[m])
    between = [t for t, _ in pulse_times(seq) if start + 1e-9 < t < end]
    if len(between) > (turn is not None):
        raise ValueError(
            f"phase_budget: {len(between)} pulses between the excitation and the sample"
        )
    periods, readouts = _native.sequence_periods(seq.native, field_t)
    read = readouts[readout]
    last = periods[read["period"]]["phase_rad"]
    pulses = last - read["phase_rad"]
    if turn is not None:
        pulses += last - periods[read["period"] - 1]["phase_rad"] + math.pi
    return Coherence(event.k[m], start, turn, end, math.remainder(pulses, 2.0 * math.pi))


def concomitant_phase(
    seq: PulseqSequence, way: Coherence, where: Any, field_t: float, b0_axis: str
) -> Any:
    """Radians at ``where`` ``(3, h, w)`` m along ``way``; a refocusing pulse turns what came before."""
    import torch

    start, turn, end = way.start, way.turn, way.end
    steps = max(1, math.ceil((end - start) / _RASTER_S))
    dt = (end - start) / steps
    # One value per step, at its middle.
    g = seq.gradients(dt, start_s=start + 0.5 * dt, duration_s=(steps - 1) * dt) * GAMMA_HZ_PER_T
    sign = np.ones(len(g))
    if turn is not None:
        sign[start + (np.arange(len(g)) + 0.5) * dt < turn] = -1.0
    # A gradient that is held gives the same field at each of its steps.
    levels, of = np.unique(g, axis=0, return_inverse=True)
    weight = np.bincount(of.ravel(), weights=sign * dt, minlength=len(levels))
    places = where.flatten(1)[None]
    out = torch.zeros(places.shape[2], dtype=torch.float64, device=where.device)
    for some in np.array_split(np.arange(len(levels)), math.ceil(len(levels) / 64)):
        level = torch.from_numpy(levels[some]).to(where)
        hz = concomitant_hz(level, places, GAMMA_HZ_PER_T * field_t, "xyz".index(b0_axis))
        out += torch.from_numpy(weight[some]).to(where) @ hz
    return -2.0 * math.pi * out.view(where.shape[1:])


def phase_budget(
    seq: PulseqSequence,
    maps: Any,
    scanner: ScannerCondition,
    *,
    matrix: tuple[int, int],
    readout: int | None = None,
    sample: int | None = None,
    offset_mm: float = 0.0,
    threads: int | None = None,
) -> PhaseBudget:
    """The :class:`PhaseBudget` of ``maps`` on ``scanner`` at ``sample`` of ``readout`` of ``seq``, by default the sample
    nearest the centre of k-space, whose phase an image shows. ``matrix`` and ``offset_mm`` are those of ``play``."""
    import torch

    refuse_unfollowed(seq, maps, scanner)
    field_t = float(maps.field_t)
    way = coherence(seq, field_t, readout, sample)
    shape = tuple(maps.pd.shape)
    where = 1e-3 * positions(shape, matrix, maps.fov_mm, offset_mm=offset_mm, device=maps.pd.device)
    turns = -2.0 * math.pi

    def field(value: Any) -> Any:
        return torch.as_tensor(value, device=where.device).to(where).expand(shape)

    bent = torch.zeros_like(where[0])
    if scanner.concomitant:
        bent = concomitant_phase(seq, way, where, field_t, scanner.b0_axis)
    coils = object_coils(scanner, maps, matrix, threads)
    return PhaseBudget(
        encoding=turns
        * torch.einsum("a,a...->...", torch.from_numpy(way.k.copy()).to(where), where),
        scanner_field=turns * way.tau_s * field(scanner.b0_hz),
        tissue_field=turns * way.tau_s * GAMMA_MHZ_T * field_t * field(total_ppm(maps)),
        concomitant=bent,
        receive=coils.to(torch.complex128).angle(),
        pulses=way.pulses,
        k=(float(way.k[0]), float(way.k[1]), float(way.k[2])),
        tau_s=way.tau_s,
    )
