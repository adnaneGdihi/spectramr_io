"""Breathing and the heartbeat during a scan: the patient deforms, which a rigid ``Motion`` cannot do.

The patient is rendered at a few phases, the sequence is played through each, and the samples that
follow an excitation are taken from the phase at its time. So a phase is frozen from one excitation
to the next, and every cell has the magnetisation it would have had it always been in that phase:
the memory a moving spin keeps between excitations is lost. With transverse coherences spoiled in
every repetition the two agree for a rigid shift, which ``Motion`` simulates exactly.

A moving wall does not make its spins flow: ``blood_outflow`` darkens the blood that leaves the
slice of a spin echo, and ``blood_flow.blood_flow_factors`` gives the inflow and the velocity phase
of flowing blood. Everything is SIMULATED; periods and the
shape of the contraction are assumptions. The breathing trace is that of ``respiratory_motion``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.heart_rhythm import (
    END_SYSTOLE,
    FILLED,
    Heartbeat,
    HeartState,
    contraction,
    heart_state,
    real_times,
)
from spectramr_io.pulseq import PulseqSequence

__all__ = [
    "END_SYSTOLE",
    "FILLED",
    "Breathing",
    "HeartState",
    "Heartbeat",
    "Physiology",
    "blood_outflow",
    "breathing_state",
    "contraction",
    "draw_physiology",
    "heart_state",
    "in_systole",
    "phases",
    "play_moving",
    "real_times",
    "scan_moving_volume",
]


@dataclass(frozen=True)
class Breathing:
    """A breath takes ``period_s``; the scan starts at the share ``start`` of one."""

    period_s: float
    start: float = 0.0


@dataclass(frozen=True)
class Physiology:
    """``breathing=None`` is a breath held at end-expiration, ``heartbeat=None`` a heart at
    end-diastole. The states of each are rounded to ``levels`` steps: at most ``levels**2``
    phases are played."""

    breathing: Breathing | None = None
    heartbeat: Heartbeat | None = None
    levels: int = 6

    def __post_init__(self) -> None:
        b = self.breathing
        if b is not None and not (b.period_s > 0 and 0 <= b.start <= 1):
            raise ValueError(f"breathing needs period_s > 0 and start in [0, 1], got {b}")
        if not isinstance(self.levels, int) or self.levels < 2:
            raise ValueError(f"levels must be an int of at least 2, got {self.levels!r}")

    def reference(self) -> tuple[float, float]:
        """The ``(breath, beat)`` an image without motion shows: end-expiration, and end-diastole
        or the phase of the gate."""
        h = self.heartbeat
        if h is None or h.gate_ms is None:
            return 0.0, 0.0
        return 0.0, float(self.rounded(contraction([h.gate_ms / h.rr_ms], h.filling))[0])

    def rounded(self, state: Any) -> Any:
        """``state`` at the nearest of the steps that are played."""
        return np.rint(np.asarray(state) * (self.levels - 1)) / (self.levels - 1)


def draw_physiology(
    seed: int, *, breath_hold: bool = False, gated: bool = False, shots_per_beat: int = 1,
    levels: int = 6, period_s: tuple[float, float] = (3.5, 5.5),
    rr_ms: tuple[float, float] = (750.0, 1100.0), start: tuple[float, float] = (0.0, 1.0),
) -> Physiology:  # fmt: skip
    """A breath of ``period_s`` and an RR interval of ``rr_ms``, each uniform in its range (equal ends for one
    value). The breath starts anywhere, the beat within the share ``start`` of its interval; the gate, if any,
    is at 70 percent of the interval. The amplitudes belong to the patient."""
    import torch

    for name, (low, high) in (("period_s", period_s), ("rr_ms", rr_ms), ("start", start)):
        if not 0 <= low <= high < np.inf or (low == 0 and name != "start"):
            raise ValueError(f"{name}: needs 0 < low <= high, got {(low, high)}")
    if start[1] > 1:
        raise ValueError(f"start is a share of the beat, 0 to 1, got {start}")

    def within(limits: tuple[float, float], share: float) -> float:
        return limits[0] + (limits[1] - limits[0]) * share

    g = torch.Generator().manual_seed(int(seed))
    period, breath, rr, beat = torch.rand(4, generator=g, dtype=torch.float64).tolist()
    rr = within(rr_ms, rr)
    return Physiology(
        None if breath_hold else Breathing(within(period_s, period), breath),
        Heartbeat(rr, within(start, beat), 0.7 * rr if gated else None, shots_per_beat),
        levels,
    )


def breathing_state(times_s: Any, breathing: Breathing | None) -> Any:
    """The breath at real times: 0 end-expiration, 1 end-inspiration."""
    times = np.asarray(times_s, dtype=np.float64)
    if breathing is None:
        return np.zeros(len(times))
    return np.asarray(
        _native.patient_breathing(times.tolist(), breathing.period_s, breathing.start)
    )


def phases(times_s: Any, physiology: Physiology, tr_s: float) -> Any:
    """``(excitation, 2)``: the ``(breath, beat)`` at the excitation times ``times_s``."""
    times = np.asarray(times_s, dtype=np.float64)
    out = np.zeros((len(times), 2))
    if (b := physiology.breathing) is not None:
        out[:, 0] = breathing_state(real_times(times, physiology.heartbeat, tr_s), b)
    if (h := physiology.heartbeat) is not None:
        out[:, 1] = heart_state(times, h, tr_s).contraction
    return physiology.rounded(out)


def in_systole(times_s: Any, heartbeat: Heartbeat, tr_s: float) -> Any:
    """Whether the excitations at ``times_s`` fall before end-systole (:data:`END_SYSTOLE`)."""
    return heart_state(times_s, heartbeat, tr_s).cycle % 1.0 < END_SYSTOLE


def play_moving(
    seq: PulseqSequence,
    render: Callable[[tuple[float, float]], Any],
    scanner: Any,
    physiology: Physiology,
    *,
    noise_seed: int | None,
    rest: Any = None,
    **play: Any,
) -> Any:
    """``scanner_twin.play`` of the patient that ``render((breath, beat))`` gives, moving as
    ``physiology`` says. The arguments of ``play`` follow. A ``Slab`` is played layer by layer and
    averaged. The noise is that of one play. ``rest`` is the noise-free play of ``render((0, 0))`` if
    the caller has it, which then is not repeated."""
    from spectramr_io import scanner_twin

    distinct, which, counts = _states(seq, physiology)
    of_sample = np.repeat(which, counts)
    exact = replace(scanner, digitiser=None)
    signal, last = None, None
    for i, state in enumerate(distinct):
        maps = render((float(state[0]), float(state[1])))
        layers = getattr(maps, "layers", ()) or (maps,)
        total = None
        if rest is not None and not state.any():
            layers, last, total = layers[:1], rest, rest.signal
        taken = (which.reshape(-1) == i).tolist()
        for layer in layers if total is None else ():
            last = scanner_twin.play(seq, layer, exact, noise_seed=None, readouts=taken, **play)
            total = last.signal if total is None else total + last.signal
        if signal is None:
            signal = total.new_zeros(total.shape)
        pick = _index(of_sample == i, signal)
        signal[:, pick] = total[:, pick] / len(layers)
    if noise_seed is not None:
        pd = layers[0].pd.new_zeros(layers[0].pd.shape)
        empty = replace(layers[0], pd=pd, flow=None)
        signal = signal + scanner_twin.play(seq, empty, exact, noise_seed=noise_seed, **play).signal
    return scanner_twin._convert(replace(last, signal=signal), scanner)


def _states(seq: PulseqSequence, physiology: Physiology) -> tuple[Any, Any, list[int]]:
    """The distinct phases of a scan, the one of each readout, and the samples of each readout."""
    events = seq.timeline()
    if not events:
        raise ValueError("the sequence reads no sample")
    at = phases([e.t_excitation_s for e in events], physiology, events[0].tr_s)
    distinct, which = np.unique(at, axis=0, return_inverse=True)
    return distinct, which.reshape(-1), [len(e.k) for e in events]


def _flow_of(flow: Callable[..., Any], phase: tuple[float, float], physiology: Physiology) -> Any:
    out = flow(phase)
    if physiology.heartbeat is not None and out.heartbeat != physiology.heartbeat:
        raise ValueError(
            "scan_moving_volume: the flow needs the heartbeat of the physiology and no frame of its own"
        )
    return out


def scan_moving_volume(
    seq: PulseqSequence,
    render: Callable[[tuple[float, float]], Any],
    scanner: Any,
    physiology: Physiology,
    *,
    noise_seed: int | None,
    image: Callable[..., Any] | None = None,
    condition: Callable[[tuple[float, float]], Any] | None = None,
    lines: Any = None,
    **scan: Any,
) -> Any:
    """A volume of a patient that moves as ``physiology`` says: each readout is that of the layers
    ``render((breath, beat))`` gives at its excitation, and only the readouts of a phase are sampled.

    ``image`` is ``scan_volume``, the default, or ``play_volume``; their arguments follow.
    ``condition``, if given, returns the scanner of a phase, whose fields may follow the gas;
    ``scanner`` sets the noise and the converter. ``lines`` as in ``scan_volume``.

    ``flow``, if given, returns the ``VolumeFlow`` of the layers of a phase, with the heartbeat of ``physiology``: its
    speeds then are those of the times of the readouts. ASSUMPTIONS: blood has the inflow history of a
    patient who always was in that phase, and the breath itself adds no velocity."""
    from spectramr_io import scanner_twin
    from spectramr_io.scanner_closed import noisy, scan_volume

    image = scan_volume if image is None else image
    flow = scan.pop("flow", None)
    if flow is not None and not callable(flow):
        raise TypeError(
            "scan_moving_volume: flow must be a function of the phase (breath, beat), the flow of its layers"
        )
    distinct, which, counts = _states(seq, physiology)
    if lines is not None:
        if noise_seed is not None:
            raise ValueError("volume: the noise is that of a whole scan; add it after the lines")
        which = which[np.asarray(lines)]
    if len(set(counts)) > 1:
        raise ValueError("scan_moving_volume: the readouts differ in length")
    n, total = counts[0], len(which)
    signal, out = None, None
    k, t_s = np.zeros((total, n, 3)), np.zeros((total, n))
    for i, state in enumerate(distinct):
        rows = np.flatnonzero(which == i)
        if not len(rows):
            continue
        phase = (float(state[0]), float(state[1]))
        at = replace(scanner if condition is None else condition(phase), digitiser=None)
        given = rows if lines is None else np.asarray(lines)[rows]
        moving = {} if flow is None else {"flow": _flow_of(flow, phase, physiology)}
        part = image(seq, render(phase), at, noise_seed=None, lines=given, **moving, **scan)
        if signal is None:
            out = part
            signal = part.signal.new_zeros((part.signal.shape[0], total, n))
        index = _index(which == i, signal)
        signal[:, index] = part.signal.unflatten(1, (len(rows), n))
        k[rows], t_s[rows] = part.k.reshape(-1, n, 3), part.t_s.reshape(-1, n)
        worst = {
            name: max(v for p in (out, part) if (v := getattr(p, name)) is not None)
            for name in ("states", "dropped", "merged", "fit_error")
            if getattr(part, name, None) is not None
        }
        out = replace(out, **worst)
    std = float(out.noise_std[0])
    signal = signal.flatten(1)
    if noise_seed is not None:
        signal = noisy(signal, std, noise_seed, scan.get("threads"))
    out = replace(
        out, signal=signal, k=k.reshape(-1, 3), t_s=t_s.reshape(-1), samples=[n] * total,
        noise_std=np.full(total, std), k_played=None,
    )  # fmt: skip
    return scanner_twin._convert(out, scanner)


def blood_outflow(maps: Any, span_ms: float, *, velocity_cm_s: float | None = None) -> Any:
    """``maps`` with the blood that still gives a spin echo: what stays in the slice from the
    excitation to the last refocusing pulse, ``span_ms`` later.

    Plug flow through the slice keeps the share ``1 - v span / thickness``, or nothing. The velocity,
    one for all blood, is drawn from the patient's seed between 10 and 30 cm/s unless given (an
    assumption), and scales with what the heart ejects (``heart_function.stroke_share``;
    ``blood_flow.BloodFlow.velocity`` gives that of a flow description). Not modelled here: inflow of
    fresh blood (``blood_flow``), flow in the slice. The record holds the velocity and the share.
    """
    import torch

    from spectramr_io.heart_function import stroke_share
    from spectramr_io.tissue_maps import Slab, slab

    if not span_ms >= 0 or (velocity_cm_s is not None and not velocity_cm_s >= 0):
        raise ValueError(
            f"blood_outflow needs span_ms and velocity >= 0, got {span_ms, velocity_cm_s}"
        )
    if isinstance(maps, Slab):
        parts = [blood_outflow(m, span_ms, velocity_cm_s=velocity_cm_s) for m in maps.layers]
        return slab(parts)
    if velocity_cm_s is None:
        g = torch.Generator().manual_seed(int(maps.record["seed"]))
        velocity_cm_s = 10.0 + 20.0 * float(torch.rand(1, generator=g, dtype=torch.float64))
        velocity_cm_s *= stroke_share(maps)
    kept = max(0.0, 1.0 - velocity_cm_s * 1e-2 * span_ms / float(maps.slice_mm))
    blood = maps.labels == maps.label_names.index("blood")
    flow = {"velocity_cm_s": velocity_cm_s, "kept": kept}
    return replace(
        maps, pd=torch.where(blood, maps.pd * kept, maps.pd), record={**maps.record, "blood": flow}
    )


def _index(chosen: Any, like: Any) -> Any:
    import torch

    return torch.from_numpy(np.flatnonzero(chosen)).to(like.device)
