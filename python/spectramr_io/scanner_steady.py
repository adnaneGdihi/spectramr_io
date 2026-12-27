"""The magnetisation a train of equal repetitions settles in, and how it gets there.

One repetition is a pulse, relaxation, precession and the dephasing its gradients leave. Seen from the phase of
its own pulse, the magnetisation after a pulse is a fixed function ``G`` of the angle ``b`` it has turned since
the one before: ``G(b) = R (E Z(b) G(b - s) + (1 - E1) z)``, ``s`` the step by which the phase between two
pulses grows (RF spoiling). Without a step that is one linear equation per cell, with one it is solved by
repeated doubling: exact, no pulse is played. Its Fourier series over ``b`` are the coherences.
Diffusion between the pulses is left out, and a spoiler strong enough for it is refused. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np

from spectramr_io import _native

__all__ = ["Repetition", "balanced", "coherences", "repetition", "settle"]

#: Turns a balanced repetition may leave across the object, and a step of phase may be off a fraction.
_FLAT, _STEP = 1e-3, 5e-6
#: The finest fraction of a turn the RF phase may grow by, and the angles at most.
_FINEST, _ANGLES = 4096, 1 << 14
#: Coherences are followed until T2 leaves exp(-9) of them.
_LASTS = 9.0
#: Memory that the kinds of matter solved at once may take.
_BYTES = 1 << 28
#: Loss of the strongest coherence of a repetition by diffusion of water (3e-9 m^2/s) that may be left out.
_DIFFUSED = 0.01
_WATER = 3e-9


@dataclass(frozen=True)
class Repetition:
    """The pulses of a sequence: ``before`` the first readout (``flip``, ``phase``, ``dt_s`` each) and, once,
    the one that each line repeats. ``before`` is None where the pulses ahead leave another moment.
    ``q`` is the moment it leaves, cycles/m along x, y and z, ``m1`` the integral of the moment over it, cycles s/m, and ``k`` ``(line, sample, 3)`` that of the
    samples since their pulse at the times ``t_s``. ``turn`` is the phase of the first line's pulse over the one before, which grows by ``step`` turns a repetition;
    ``receive`` the phase of a pulse over that of its receiver. ``spoiled``: nothing transverse is left."""

    flip: float
    tr_s: float
    q: np.ndarray
    m1: np.ndarray
    turn: float
    step: Fraction
    receive: float
    spoiled: bool
    k: np.ndarray
    t_s: np.ndarray
    dwell_s: float
    pulse: int
    before: tuple[tuple[float, float, float], ...] | None
    first_phase: float

    def balanced(self, extent_mm: tuple[float, float, float]) -> bool:
        """Whether the moment is 0 across ``extent_mm`` along x, y and z."""
        return bool((np.abs(self.q) * np.asarray(extent_mm) * 1e-3 < _FLAT).all())


def _turns(phase: Any) -> Any:
    """``phase`` rad in turns between -1/2 and 1/2."""
    turns = np.asarray(phase) / (2 * math.pi)
    return turns - np.round(turns)


def _fraction(value: float) -> Fraction | None:
    """The simplest fraction that is ``value``."""
    for n in range(1, _FINEST + 1):
        if abs(value * n - round(value * n)) <= _STEP * n:
            return Fraction(round(value * n), n)
    return None


def repetition(seq: Any, field_t: float, delay_s: tuple[float, float, float]) -> Repetition:
    """That of ``seq``, whose gradients come ``delay_s`` late, or a refusal by name."""

    def refuse(what: str) -> ValueError:
        return ValueError(f"steady state: {what}")

    periods, reads = _native.sequence_periods(seq.native, float(field_t), delay_s)
    if len(reads) < 2:
        raise refuse("the sequence needs two readouts or more")
    first = reads[0]["period"]
    if [r["period"] for r in reads] != list(range(first, first + len(reads))) or first + len(
        reads
    ) != len(periods):
        raise refuse("each line needs a pulse of its own, and no pulse in between")
    line, body = periods[first:], periods[first : len(periods) - 1]  # the last one is cut short
    one = body[0]
    q = np.asarray([p["q"] for p in body])
    same = (
        np.ptp([p["flip_deg"] for p in line]) < 1e-9 * abs(one["flip_deg"])
        and np.ptp([p["dt_s"] for p in body]) < 1e-9
        and np.abs(q - q[0]).max() < _FLAT
        and len({p["spoiled"] for p in body}) == 1
    )
    if not same:
        raise refuse(
            "the repetitions differ in flip angle, length or the moment their gradients leave"
        )
    phases = np.asarray([p["phase_rad"] for p in periods])
    receive = _turns(phases[first:] - np.asarray([r["phase_rad"] for r in reads]))
    k, t = np.stack([r["q"] for r in reads]), np.stack([r["t_s"] for r in reads])
    if (
        np.abs(_turns(2 * math.pi * (receive - receive[0]))).max() > 1e-6
        or np.ptp(t, 0).max() > 1e-9
    ):
        raise refuse("the receiver does not follow the pulses alike in every line")
    if np.ptp(k[..., 2]) > _FLAT:
        raise refuse("the moment through the slice changes during a readout")
    grow = _turns(np.diff(phases[max(first - 1, 0) :]))
    steps = _turns(2 * math.pi * np.diff(grow))
    step = _fraction(float(steps[0]) if len(steps) else 0.0)
    if step is None or np.abs(_turns(2 * math.pi * (steps - float(step)))).max(initial=0) > _STEP:
        raise refuse("the phase of the pulses does not grow evenly from line to line")
    left = (2 * math.pi) ** 2 * float((q[0] ** 2).sum()) * one["dt_s"] * _WATER
    if not one["spoiled"] and left > _DIFFUSED:
        raise refuse(f"diffusion takes {left:.2g} of a coherence in one repetition of this spoiler")
    turn = grow[0] if first else 0.0
    before: Any = tuple((p["flip_deg"], p["phase_rad"], p["dt_s"]) for p in periods[:first])
    if first and not all(
        np.abs(np.asarray(p["q"]) - (0.0 if p["dt_s"] < 0.9 * one["dt_s"] else q[0])).max() < _FLAT
        for p in periods[:first]
    ):
        before = None
    return Repetition(
        flip=math.radians(one["flip_deg"]), tr_s=float(one["dt_s"]), q=q[0],
        m1=np.mean([p["m1"] for p in body], 0), turn=float(turn),
        step=step, receive=2 * math.pi * float(receive[0]), spoiled=bool(one["spoiled"]), k=k,
        t_s=t[0], dwell_s=float(reads[0]["dwell_s"]), pulse=first, before=before,
        first_phase=float(phases[first]),
    )  # fmt: skip


def balanced(t1_s: Any, t2_s: Any, flip: Any, turns: Any, tr_s: float) -> Any:
    """``G`` where every repetition turns the magnetisation by the same ``turns``, in closed form:
    complex128, broadcast. A pulse of the flip angle ``flip`` rad turns z into +1."""
    import torch

    e1, e2 = torch.exp(-tr_s / t1_s), torch.exp(-tr_s / t2_s)
    angle = 2 * math.pi * turns
    p, r = e2 * torch.cos(angle), -e2 * torch.sin(angle)
    c, s = torch.cos(flip), torch.sin(flip)
    g = (p - e2 * e2) / (1 - p)
    x = s * (1 - e1) / (1 - c * e1 - g * (c - e1))
    return torch.complex(x, x * r / (1 - p))


def _step_of(t1_s: Any, t2_s: Any, flip: Any, turns: Any, dt_s: float) -> tuple[Any, Any]:
    """The matrix ``(..., 3, 3)`` and vector of one repetition: relax and turn, then the pulse."""
    import torch

    e1, e2 = torch.exp(-dt_s / t1_s), torch.exp(-dt_s / t2_s)
    angle = 2 * math.pi * turns
    p, r = e2 * torch.cos(angle), e2 * torch.sin(angle)
    c, s = torch.cos(flip), torch.sin(flip)
    o = torch.zeros_like(p)
    rows = [c * p, c * r, s * e1 + o, -r, p, o, -s * p, -s * r, c * e1 + o]
    a = torch.stack(torch.broadcast_tensors(*rows), -1).unflatten(-1, (3, 3))
    b = torch.stack(torch.broadcast_tensors(s * (1 - e1) + o, o, c * (1 - e1) + o), -1)
    return a, b


def coherences(
    rep: Repetition, t1_s: Any, t2_s: Any, flip: Any, keep: Callable[[np.ndarray], np.ndarray] | None = None,
) -> tuple[Any, Any]:  # fmt: skip
    """``(orders (m,), amplitudes (m, kind))`` complex128 of kinds of matter: after a pulse a cell holds
    ``sum_m a_m exp(-2 pi i m (turns of the last repetition))``. ``flip`` rad per kind.
    ``keep`` says which orders to return. The kinds are worked through in blocks of ``_BYTES``."""
    import torch

    device = t1_s.device
    if rep.spoiled:
        e1 = torch.exp(-rep.tr_s / t1_s)
        out = torch.sin(flip) * (1 - e1) / (1 - torch.cos(flip) * e1)
        return torch.zeros(1, dtype=torch.long, device=device), out[None].to(torch.complex128)
    fine = rep.step.denominator
    count = 2 * math.ceil(_LASTS * float(t2_s.max()) / rep.tr_s) + 2
    n = fine * math.ceil(min(count, _ANGLES) / fine)
    turns = torch.arange(n, dtype=torch.float64, device=device)[:, None] / n
    doublings = math.ceil(math.log2(max(2.0, 40 * float(t1_s.max()) / rep.tr_s)))
    orders = np.arange(n)
    orders = np.where(orders > n // 2, orders - n, orders)
    rows = np.arange(n) if keep is None else np.flatnonzero(keep(orders))
    kept, out = torch.from_numpy(rows).to(device), []
    # A kind takes a 3 x 3 matrix and a vector per angle, and what a doubling makes of them.
    for some in torch.arange(len(t1_s), device=device).split(max(1, _BYTES // (8 * 30 * n))):
        t1, t2, tip = t1_s[some], t2_s[some], flip[some]
        if rep.step == 0:
            after = balanced(t1, t2, tip, turns, rep.tr_s)
        else:
            a, b = _step_of(t1, t2, tip, turns, rep.tr_s)
            back = round(n * rep.step) % n
            # After j doublings G(b) = a G(b - 2^j s) + b, and a falls as exp(-2^j TR / T1).
            for _ in range(doublings):
                b = b + (a @ b.roll(back, 0)[..., None])[..., 0]
                a = a @ a.roll(back, 0)
                back = 2 * back % n
            after = torch.complex(b[..., 0], b[..., 1])
        out.append(torch.fft.ifft(after, dim=0)[kept])
    return torch.from_numpy(orders[rows]).to(device), torch.cat(out, 1)


def settle(
    rep: Repetition, t1_s: Any, t2_s: Any, scale: Any, hz: Any, flips: np.ndarray, turned: Any,
) -> Any:  # fmt: skip
    """Yields the transverse magnetisation, complex128, after every pulse of the scan from the first line's
    on, without end: from equilibrium through the pulses ``before`` it. ``scale`` multiplies the flip
    angles, ``flips`` are those of the slice bin per pulse of the sequence, ``hz`` the off-resonance and
    ``turned`` the turns that the moment of one repetition adds."""
    import torch

    m = torch.zeros_like(t1_s + hz + turned, dtype=torch.complex128)
    z = torch.ones_like(m.real)
    if rep.before is None:
        raise ValueError(
            "start_up: the pulses ahead of the first line leave another moment than it"
        )
    known = [*rep.before, (math.degrees(rep.flip), rep.first_phase, rep.tr_s)]
    last, dt, turn, n = None, 0.0, rep.turn, 0
    decay: dict[float, tuple[Any, Any]] = {}
    while True:
        if n < len(known):
            degrees, phase, own = known[n]
            grow = 0.0 if last is None else float(_turns(phase - last))
            last, rate = phase, float(flips[n])
        else:
            turn = turn + float(rep.step)
            degrees, own, grow, rate = math.degrees(rep.flip), rep.tr_s, turn, float(flips[-1])
        if n:
            if dt not in decay:
                part = turned if dt > 0.9 * rep.tr_s else 0.0 * turned
                angle = -2 * math.pi * (hz * dt + part)
                size = torch.exp(-dt / t2_s) * (0.0 if rep.spoiled else 1.0)
                decay[dt] = torch.polar(size + 0 * angle, angle), torch.exp(-dt / t1_s)
            e2, e1 = decay[dt]
            m = m * e2 * complex(math.cos(2 * math.pi * grow), -math.sin(2 * math.pi * grow))
            z = 1 + (z - 1) * e1
        a = math.radians(degrees) * rate * scale
        c, s = torch.cos(a), torch.sin(a)
        m, z = torch.complex(m.real * c + z * s, m.imag), z * c - m.real * s
        dt, n = own, n + 1
        if n >= len(known):
            yield m
