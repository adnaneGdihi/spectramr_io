r"""Flowing blood in a scan of one slice: inflow and velocity phase. SIMULATED, from one velocity for
all blood. ``patient_motion.blood_outflow`` owns the washout of a spin echo and ``tissue_flow`` the
microscopic flow of perfusion.

Flowing blood (:class:`BloodFlow`) has two effects.

* **Inflow** (time of flight) of a gradient echo or balanced sequence: blood moves ``v TR`` between
  pulses, so the slice holds the share ``r = min(v TR / d, 1)`` of spins that saw ``0, 1, ...``
  earlier pulses, each from the Bloch recursion starting at equilibrium. The signal is that mix
  over the steady state. Spoiled: the transverse magnetisation is gone before the next pulse.
  Balanced (no net gradient per repetition): on resonance with alternating phase. A sequence with
  refocusing pulses gets none; ``patient_motion.blood_outflow`` is its loss.
* **Velocity phase**: a spin at ``r0 + v t`` gathers ``-2 pi v . int g_eff(t) t dt`` besides the
  phase of ``r0``, with ``g_eff`` the played gradients, negated at each refocusing pulse; the
  integral is taken from the excitation, where the spin is at ``r0``, to each sample. It grows
  along a readout, which displaces the blood by its velocity times the echo time. A laminar profile in
  a round vessel is a uniform spread of velocities from 0 to twice the mean, so uncompensated
  echoes lose signal (``|sinc|``).

Not modelled: what earlier repetitions leave on moving transverse
magnetisation, the excitation of spins by the slice profile's edges, acceleration and turbulence.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io._kept import Kept
from spectramr_io.patient_motion import END_SYSTOLE, Heartbeat, in_systole
from spectramr_io.tissue_maps import Slab, slab

__all__ = [
    "PROFILES", "BloodFlow", "add_flow", "blood_flow_factors", "blood_only", "echo_moments",
    "flowing", "inflow_ratio", "readout_gains", "readout_times",
    "since_centre",
]  # fmt: skip


#: Velocities of the cross-section of a vessel over its mean, each of equal weight.
PROFILES = {
    "plug": np.ones(1),
    "laminar": 2.0 * (np.arange(256) + 0.5) / 256,
}
#: Pulses the inflow recursion follows before it takes the steady state.
_PULSES = 4096


@dataclass(frozen=True)
class BloodFlow:
    """Flowing blood: the mean velocity over the cross-section in systole and diastole, cm/s, along
    ``direction`` ``(x, y, z)``, z through the slice. The velocities are assumptions of the order
    of the flow in the great vessels and ventricles.

    With ``heartbeat`` each readout takes the velocity of the part of the beat its excitation falls
    in; else that of ``systole``, or with ``systole=None`` the mean over the beat."""

    systolic_cm_s: float = 40.0
    diastolic_cm_s: float = 10.0
    profile: str = "laminar"
    direction: tuple[float, float, float] = (0.0, 0.0, 1.0)
    inflow: bool = True
    velocity_phase: bool = True
    heartbeat: Heartbeat | None = None
    systole: bool | None = None

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) and v >= 0 for v in (self.systolic_cm_s, self.diastolic_cm_s)):
            raise ValueError(f"BloodFlow velocities must not be negative, got {self}")
        if self.profile not in PROFILES:
            raise ValueError(f"BloodFlow profile {self.profile!r} is not one of {sorted(PROFILES)}")
        d = tuple(float(v) for v in self.direction)
        if len(d) != 3 or not (all(map(math.isfinite, d)) and math.hypot(*d) > 0):
            raise ValueError(f"BloodFlow direction must be (x, y, z), got {self.direction!r}")

    def velocity(self, systole: bool | None = None) -> float:
        """The mean velocity in cm/s in systole or diastole; None: over the whole beat."""
        if systole is None:
            return END_SYSTOLE * self.systolic_cm_s + (1 - END_SYSTOLE) * self.diastolic_cm_s
        return self.systolic_cm_s if systole else self.diastolic_cm_s


def blood_only(maps: Any) -> Any:
    """``maps`` with the proton density of everything but blood set to 0: played beside the whole
    object, it gives what :func:`add_flow` changes."""
    import torch

    if isinstance(maps, Slab):
        return slab([blood_only(m) for m in maps.layers])
    blood = maps.labels == maps.label_names.index("blood")
    pd = torch.where(blood, maps.pd, torch.zeros_like(maps.pd))
    return replace(maps, pd=pd, flow=None)


def inflow_ratio(
    velocity_m_s: Any, *, thickness_m: float, tr_s: float, flip_rad: float, t1_s: float,
    t2_s: float = 0.0, balanced: bool = False,
) -> np.ndarray:  # fmt: skip
    """The signal of flowing blood over that of blood at rest, for every velocity in
    ``velocity_m_s``, in a slice ``thickness_m`` excited every ``tr_s``. ``t2_s`` is read by a
    ``balanced`` sequence only."""
    if not (thickness_m > 0 and tr_s > 0 and t1_s > 0 and (t2_s > 0 or not balanced)):
        raise ValueError("inflow_ratio needs a positive thickness, TR, T1 and, balanced, T2")
    e1, c, s = math.exp(-tr_s / t1_s), math.cos(flip_rad), math.sin(flip_rad)
    e2 = math.exp(-tr_s / t2_s) if balanced else 0.0
    steady = (1 - e1) * s / (1 - (e1 - e2) * c - e1 * e2)
    y, z, seen = 0.0, 1.0, []
    for _ in range(_PULSES + 1):
        after, along = y * c + z * s, z * c - y * s
        seen.append(after)
        y, z = -e2 * after, 1 + (along - 1) * e1
        if abs(after - steady) < 1e-12 * abs(steady):
            break
    seen = np.asarray(seen)
    total = np.concatenate([[0.0], np.cumsum(seen)])
    share = np.minimum(np.abs(np.asarray(velocity_m_s, np.float64)) * tr_s / thickness_m, 1.0)
    moving = share > 0
    r = np.where(moving, share, 1.0)
    # Spins that saw j < n earlier pulses fill r each, those that saw n the rest.
    n = np.floor(1.0 / r + 1e-12).astype(np.int64)
    n = np.minimum(n, _PULSES)
    known = np.minimum(n, len(seen))
    body = total[known] + (n - known) * steady
    edge = np.where(n < len(seen), seen[np.minimum(n, len(seen) - 1)], steady)
    last = 1 - n * r
    # Past the followed pulses the rest of the slice is at the steady state.
    edge = np.where(n == _PULSES, steady, edge)
    return np.where(moving, (r * body + last * edge) / steady, 1.0)


_MOMENTS = Kept(32)


def echo_moments(seq: Any, field_t: float) -> tuple[np.ndarray, list[dict]]:
    """``((readout, 3), pulses)``: ``int g_eff(t) t dt`` (cycles s / m) from the excitation to the
    middle sample of each readout, and whether each RF pulse of ``seq`` is an ``excitation`` and
    ``refocusing``. A spin of velocity ``v`` has gathered ``-2 pi v . moment`` there."""
    field_t = float(field_t)
    out, roles = _MOMENTS.of(seq.native, field_t, lambda: _echo_moments(seq, field_t))
    return out.copy(), [{"excitation": e, "refocusing": r} for e, r in roles]


def _echo_moments(seq: Any, field_t: float) -> tuple[np.ndarray, list[tuple[bool, bool]]]:
    roles = _native.sequence_pulse_roles(seq.native)
    periods, readouts = _native.sequence_periods(seq.native, field_t)
    of_period: list[list[int]] = [[] for _ in periods]
    for i, r in enumerate(readouts):
        of_period[r["period"]].append(i)
    out = np.zeros((len(readouts), 3))
    q, moment, time = np.zeros(3), np.zeros(3), 0.0
    for (_, refocusing), period, inside in zip(roles, periods, of_period, strict=True):
        if refocusing:
            q, moment = -q, -moment
        else:  # an excitation or a preparation starts anew
            q, moment, time = np.zeros(3), np.zeros(3), 0.0
        for i in inside:
            r = readouts[i]
            mid = len(r["t_s"]) // 2
            t, at = r["t_s"][mid], np.asarray(r["q"][mid])
            out[i] = moment + time * at + t * at - np.asarray(r["m1"])
        dt, total = period["dt_s"], np.asarray(period["q"])
        moment = moment + time * total + dt * total - np.asarray(period["m1"])
        q, time = q + total, time + dt
    return out, roles


_GAINS = Kept(8)


def since_centre(k: Any, t: Any) -> Any:
    """What the first moment about the excitation gains between the middle sample of a readout, where
    :func:`echo_moments` is taken, and every other: ``int G t dt`` of ``k`` ``(..., sample, axis)`` in
    cycles/m at the times ``t`` ``(..., sample)`` in s since the excitation."""
    import torch

    mid, t = t.shape[-1] // 2, t[..., None]
    area = torch.zeros_like(k)
    area[..., 1:, :] = ((k[..., 1:, :] + k[..., :-1, :]) / 2 * t.diff(dim=-2)).cumsum(-2)
    moment = t * k - area
    return moment - moment[..., mid : mid + 1, :]


def readout_gains(seq: Any, field_t: float) -> list[np.ndarray]:
    """For each readout of ``seq`` the ``(sample, 3)`` :func:`since_centre` of its gradients."""
    return _GAINS.of(seq.native, float(field_t), lambda: _readout_gains(seq, float(field_t)))


def readout_times(seq: Any, periods: list, readouts: list) -> list[np.ndarray]:
    """For each of the ``readouts`` of ``sequence_periods`` the times of its samples in s since the
    excitation."""
    start, time = [], 0.0
    roles = _native.sequence_pulse_roles(seq.native)
    for (_, refocusing), period in zip(roles, periods, strict=True):
        time = time if refocusing else 0.0
        start.append(time)
        time += period["dt_s"]
    return [np.asarray(r["t_s"]) + start[r["period"]] for r in readouts]


def _readout_gains(seq: Any, field_t: float) -> list[np.ndarray]:
    import torch

    periods, readouts = _native.sequence_periods(seq.native, field_t)
    times = readout_times(seq, periods, readouts)
    out: list = [None] * len(readouts)
    sizes = np.array([len(t) for t in times])
    for size in np.unique(sizes):
        same = np.flatnonzero(sizes == size)
        k = torch.as_tensor(np.stack([np.asarray(readouts[i]["q"]) for i in same]))
        gains = since_centre(k, torch.as_tensor(np.stack([times[i] for i in same]))).numpy()
        for i, gain in zip(same, gains, strict=True):
            out[i] = gain
    return out


def _balanced(seq: Any, field_t: float, voxel_mm: float) -> bool:
    """Whether every repetition but the last has no net gradient moment."""
    roles = _native.sequence_pulse_roles(seq.native)
    periods, _ = _native.sequence_periods(seq.native, float(field_t))
    nets: list[np.ndarray] = []
    for (excitation, _), period in zip(roles, periods, strict=True):
        if excitation:
            nets.append(np.zeros(3))
        if nets:
            nets[-1] += np.asarray(period["q"])
    # A spoiler turns at least once across a slice.
    return all(np.linalg.norm(n) * voxel_mm * 1e-3 < 0.5 for n in nets[1:-1])


def blood_flow_factors(
    seq: Any, maps: Any, flow: BloodFlow, *, b1: Any = 1.0, samples: bool = False, above: Any = None
) -> np.ndarray:
    """``(readout,)`` complex128: the signal of the flowing blood of ``maps`` at the middle of each
    readout of ``seq`` over that of the same blood at rest; with ``samples`` that at every sample, one
    readout after the other, unless it is the same in all samples of a readout. ``above`` ``(readout,)``
    counts only the blood faster than so many m/s. ``b1`` scales the flip angle. All blood takes the mean
    T1, T2 and B1 over its cells."""
    import torch

    layers = maps.layers if isinstance(maps, Slab) else (maps,)
    first = layers[0]
    blood = first.labels == first.label_names.index("blood")
    scale = b1.expand(first.pd.shape) if isinstance(b1, torch.Tensor) else None
    weight = blood.double()
    cells = weight.sum()
    values = [(first.t1_ms * weight).sum(), (first.t2_ms * weight).sum(), cells]
    values.append((scale * weight).sum() if scale is not None else cells * float(b1))
    t1, t2, cells, b1 = torch.stack([v.double() for v in values]).tolist()
    events = seq.timeline()
    systole = flow.systole
    if flow.heartbeat is not None:
        times = [e.t_excitation_s for e in events]
        systole = in_systole(times, flow.heartbeat, events[0].tr_s)
    if systole is not None:
        systole = np.broadcast_to(np.asarray(systole, dtype=bool), (len(events),))
    if not cells:
        return np.ones(len(events), np.complex128)
    moments, pulses = echo_moments(seq, maps.field_t)
    direction = np.asarray(flow.direction, np.float64) / math.hypot(*flow.direction)
    phase = moments @ direction if flow.velocity_phase else np.zeros(len(events))
    inflow = flow.inflow and not any(p["refocusing"] for p in pulses)
    if inflow and not all(p["excitation"] for p in pulses):
        raise ValueError("blood_flow_factors: inflow after a preparation pulse is not modelled")
    inflow = inflow and sum(p["excitation"] for p in pulses) > 1
    if inflow:
        balanced = _balanced(seq, maps.field_t, float(maps.slice_mm))
        given = {
            "thickness_m": float(maps.slice_mm) * 1e-3, "tr_s": events[0].tr_s,
            "flip_rad": math.radians(events[0].flip_excitation_deg * b1 / cells),
            "t1_s": t1 / cells * 1e-3, "t2_s": t2 / cells * 1e-3, "balanced": balanced,
        }  # fmt: skip
    gain = [g @ direction for g in readout_gains(seq, maps.field_t)] if samples else []
    fastest = max(flow.systolic_cm_s, flow.diastolic_cm_s) * 2e-2
    if flow.velocity_phase and gain and _turns(np.concatenate(gain)[:, None], [fastest])[0]:
        each = [len(g) for g in gain]
        phase = np.repeat(phase, each) + np.concatenate(gain)
        systole = None if systole is None else np.repeat(systole, each)
        above = None if above is None else np.repeat(above, each)
    out = np.ones(len(phase), np.complex128)
    states = [None] if systole is None else [False, True]
    for state in states:
        chosen = slice(None) if state is None else systole == state
        v = flow.velocity(state) * 1e-2 * PROFILES[flow.profile]
        ratio = inflow_ratio(v, **given) if inflow else np.ones_like(v)
        # Lines share a readout.
        rows = phase[chosen] if above is None else np.stack([phase[chosen], above[chosen]], 1)
        value, where = np.unique(rows, axis=0, return_inverse=True)
        value = value[:, None] if above is None else value
        of_speed = np.exp(-2j * math.pi * np.outer(value[:, 0], v)) * ratio
        if above is not None:
            of_speed = of_speed * (v > value[:, 1:])
        out[chosen] = of_speed.mean(axis=1)[where.ravel()]
    return out


def _turns(gains: np.ndarray, vmax_m_s: Any) -> np.ndarray:
    """Per axis whether ``gains`` ``(sample, axis)`` turn blood of up to ``vmax_m_s`` noticeably."""
    return 2 * math.pi * np.abs(gains).max(axis=0) * np.asarray(vmax_m_s) > 1e-6


def add_flow(total: Any, blood: Any, factors: np.ndarray, samples: list[int] | None = None) -> Any:
    """``total`` with its blood, whose signal alone is ``blood``, flowing: ``total + (f - 1) blood``.
    Both are ``(coil, sample)`` with ``samples`` per readout, or ``(coil, line, nx)`` with a line
    per readout. ``factors`` has a value per readout or per sample."""
    import torch

    change = torch.as_tensor(factors - 1.0).to(total.device, total.dtype)
    count = total.shape[1] if total.ndim == 3 else len(samples)
    if len(change) != count:
        return total + change.view(total.shape[1:]) * blood
    if total.ndim == 3:
        return total + change[None, :, None] * blood
    each = torch.as_tensor(samples, device=total.device)
    return total + torch.repeat_interleave(change, each)[None] * blood


def _leaving(seq: Any, maps: Any) -> Iterator[tuple[Any, np.ndarray]]:
    """The cells of blood, bool ``(h, w)``, some of which leaves the field of view along the readout
    (``flow_edge``), and the speed in m/s above which it does, per readout."""
    import torch

    from spectramr_io.flow_edge import beyond_columns, edges
    from spectramr_io.vessel_flow import _positions

    flow = maps.flow
    if not flow.velocity_phase:
        return
    index = torch.nonzero((maps.labels == maps.label_names.index("blood")).flatten())[:, 0]
    y, x = (v.flatten()[index].cpu().numpy() * 1e-3 for v in _positions(maps))
    direction = np.asarray(flow.direction, np.float64) / math.hypot(*flow.direction)
    fastest = max(flow.systolic_cm_s, flow.diastolic_cm_s) * 1e-2 * PROFILES[flow.profile].max()
    of = edges(seq, maps.field_t)
    for some, above in beyond_columns(of, np.stack([x, y, 0.0 * x]), direction, fastest):
        cells = torch.zeros(maps.pd.numel(), dtype=torch.bool, device=maps.pd.device)
        cells[index[torch.as_tensor(some, device=index.device)]] = True
        yield cells.view(maps.pd.shape), above


def flowing(
    run: Callable[..., Any], seq: Any, maps: Any, scanner: Any, noise_seed: int | None, name: str
) -> Any:
    """``run(seq, maps, scanner, noise_seed=...)`` of ``maps`` with flowing blood: the object at
    rest with the noise, plus the change of the blood, which is run alone. ``name`` is the field of
    the result that holds the samples. The converter comes after."""
    if not isinstance(maps.flow, BloodFlow):
        from spectramr_io.velocity_field import VelocityField, flowing_field

        if not isinstance(maps.flow, VelocityField):
            raise TypeError(f"maps.flow must be a BloodFlow or a VelocityField, got {maps.flow!r}")
        return flowing_field(run, seq, maps, scanner, noise_seed, name)
    from spectramr_io.scanner_twin import _convert

    exact = replace(scanner, digitiser=None)
    total = run(seq, replace(maps, flow=None), exact, noise_seed=noise_seed)
    factors = blood_flow_factors(seq, maps, maps.flow, b1=scanner.b1_scale, samples=True)
    if (factors != 1).any():
        blood = run(seq, blood_only(maps), exact, noise_seed=None)
        got = add_flow(
            getattr(total, name), getattr(blood, name), factors, getattr(total, "samples", None)
        )
        for cells, above in _leaving(seq, maps):
            blood = run(seq, replace(blood_only(maps), pd=maps.pd * cells), exact, noise_seed=None)
            lost = blood_flow_factors(
                seq, maps, maps.flow, b1=scanner.b1_scale, samples=True, above=above
            )
            got = add_flow(got, getattr(blood, name), 1.0 - lost, getattr(total, "samples", None))
        total = replace(total, **{name: got})
    return _convert(total, scanner)
