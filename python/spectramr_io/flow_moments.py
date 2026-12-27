"""First moments of the played gradients about the excitation: at the middle sample of each readout and
at every other. ``blood_flow``, ``velocity_field`` and ``scanner_flow`` take the phase of moving blood
from them, and ``flow_edge`` its way since the excitation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io._kept import Kept

__all__ = ["echo_moments", "readout_gains", "readout_times", "since_centre"]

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


_NETS = Kept(32)


def _balanced(seq: Any, field_t: float, voxel_mm: float) -> bool:
    """Whether every repetition but the last has no net gradient moment."""
    largest = _NETS.of(seq.native, float(field_t), lambda: _largest_net(seq, float(field_t)))
    # A spoiler turns at least once across a slice.
    return bool(largest * voxel_mm * 1e-3 < 0.5)


def _largest_net(seq: Any, field_t: float) -> float:
    """The largest net gradient moment (cycles/m) of a repetition, the last left out."""
    roles = _native.sequence_pulse_roles(seq.native)
    periods, _ = _native.sequence_periods(seq.native, field_t)
    nets: list[np.ndarray] = []
    for (excitation, _), period in zip(roles, periods, strict=True):
        if excitation:
            nets.append(np.zeros(3))
        if nets:
            nets[-1] += np.asarray(period["q"])
    return float(np.max([np.linalg.norm(n) for n in nets[1:-1]], initial=0.0))


def _turns(gains: np.ndarray, vmax_m_s: Any) -> np.ndarray:
    """Per axis whether ``gains`` ``(sample, axis)`` turn blood of up to ``vmax_m_s`` noticeably."""
    return 2 * math.pi * np.abs(gains).max(axis=0) * np.asarray(vmax_m_s) > 1e-6
