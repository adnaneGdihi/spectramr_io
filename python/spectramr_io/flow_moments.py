"""First moments of the played gradients about the excitation or, by :func:`moments_about`, a later time: at the middle sample of each readout and
at every other. ``blood_flow``, ``velocity_field`` and ``scanner_flow`` take the phase of moving blood
from them, and ``flow_edge`` its way since the excitation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from spectramr_io._kept import Kept
from spectramr_io.sequence_read import played_as, read_periods

__all__ = [
    "echo_moments",
    "encoding_centre",
    "moments_about",
    "readout_gains",
    "readout_times",
    "since_centre",
]

_MOMENTS = Kept(32)


def echo_moments(seq: Any, field_t: float, errors: Any = None) -> tuple[np.ndarray, list[dict]]:
    """``((readout, 3), pulses)``: ``int g_eff(t) t dt`` (cycles s / m) from the excitation to the
    middle sample of each readout, and whether each RF pulse of ``seq`` is an ``excitation`` and
    ``refocusing``. A spin of velocity ``v`` has gathered ``-2 pi v . moment`` there. With ``errors``, a
    ``ScannerErrors``, the gradients are those that its delay and eddy currents play."""
    key = float(field_t), played_as(errors)
    out, roles = _MOMENTS.of(seq.native, key, lambda: _echo_moments(seq, key[0], errors))
    return out.copy(), [{"excitation": e, "refocusing": r} for e, r in roles]


def _echo_moments(
    seq: Any, field_t: float, errors: Any = None
) -> tuple[np.ndarray, list[tuple[bool, bool]]]:
    roles, periods, readouts = read_periods(seq, field_t, errors)
    if not any(refocusing for _, refocusing in roles):  # every pulse starts anew
        if not readouts:
            return np.zeros((0, 3)), roles
        middle = [(r["t_s"][len(r["t_s"]) // 2], r["q"][len(r["t_s"]) // 2]) for r in readouts]
        t, at = (np.stack(v) for v in zip(*middle, strict=True))
        return t[:, None] * at - np.array([r["m1"] for r in readouts]), roles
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


#: With the encoded file, so that its id names no other.
_CENTRES = Kept(8)


def encoding_centre(reference: Any, encoded: Any, field_t: float, readout: int) -> float:
    """When the velocity encoding of a pair of files has its middle, s after the excitation of ``readout``: ``M_2 / (2 M_1)``
    of the difference of their gradients. About it a constant acceleration adds nothing to the difference of their phases."""
    key = (id(encoded.native), float(field_t), int(readout))
    make = lambda: (encoded.native, _encoding_centre(reference, encoded, field_t, readout))  # noqa: E731
    return _CENTRES.of(reference.native, key, make)[1]


def _encoding_centre(reference: Any, encoded: Any, field_t: float, readout: int) -> float:
    at, end = (
        reference.timeline()[readout].t_excitation_s,
        readout_times(reference, field_t)[readout],
    )
    step, last = 1e-5, end[len(end) // 2]
    t = (np.arange(math.ceil(last / step)) + 0.5) * step
    g = [
        f.gradients(step, start_s=at + step / 2, duration_s=t[-1] - t[0])
        for f in (reference, encoded)
    ]
    apart = g[1] - g[0]
    first, second = ((t[:, None] ** power * apart).sum(0) for power in (1, 2))
    axis = np.abs(first).argmax()
    return float(second[axis] / (2.0 * first[axis]))


_GAINS = Kept(8)


def since_centre(k: Any, t: Any) -> Any:
    """What the first moment gains between the middle sample of a readout, where
    :func:`echo_moments` is taken, and every other: ``int G t dt`` of ``k`` ``(..., sample, axis)`` in
    cycles/m at the times ``t`` ``(..., sample)`` in s since the time that it is taken about."""
    import torch

    mid, t = t.shape[-1] // 2, t[..., None]
    area = torch.zeros_like(k)
    area[..., 1:, :] = ((k[..., 1:, :] + k[..., :-1, :]) / 2 * t.diff(dim=-2)).cumsum(-2)
    moment = t * k - area
    return moment - moment[..., mid : mid + 1, :]


def readout_gains(seq: Any, field_t: float, errors: Any = None) -> list[np.ndarray]:
    """For each readout of ``seq`` the ``(sample, 3)`` :func:`since_centre` of its gradients, as ``errors`` play
    them."""
    key = float(field_t), played_as(errors)
    return _GAINS.of(seq.native, key, lambda: _readout_gains(seq, key[0], errors))


def moments_about(
    placed_s: float, seq: Any, field_t: float, errors: Any, lines: np.ndarray
) -> tuple[np.ndarray, list[np.ndarray]]:
    """:func:`echo_moments` and :func:`readout_gains` of the readouts ``lines`` about ``placed_s`` after the excitation."""
    moments, gains = (
        echo_moments(seq, field_t, errors)[0][lines],
        readout_gains(seq, field_t, errors),
    )
    gains = [gains[j] for j in lines]
    if not placed_s:
        return moments, gains
    found = read_periods(seq, field_t, errors)[2]
    k = [np.asarray(found[j]["q"]) for j in lines]
    middle = [at[len(at) // 2] for at in k]
    gains = [g - placed_s * (at - mid) for g, at, mid in zip(gains, k, middle, strict=True)]
    return moments - placed_s * np.stack(middle), gains


def readout_times(seq: Any, field_t: float) -> list[np.ndarray]:
    """For each readout of ``seq`` the times of its samples in s since the excitation."""
    start, time = [], 0.0
    roles, periods, readouts = read_periods(seq, field_t)
    for (_, refocusing), period in zip(roles, periods, strict=True):
        time = time if refocusing else 0.0
        start.append(time)
        time += period["dt_s"]
    return [np.asarray(r["t_s"]) + start[r["period"]] for r in readouts]


def _readout_gains(seq: Any, field_t: float, errors: Any = None) -> list[np.ndarray]:
    import torch

    readouts, times = read_periods(seq, field_t, errors)[2], readout_times(seq, field_t)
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
    roles, periods, _ = read_periods(seq, field_t)
    repetition = np.cumsum([excitation for excitation, _ in roles], dtype=np.int64) - 1
    nets = np.zeros((repetition.max(initial=-1) + 1, 3))
    of = repetition >= 0
    np.add.at(nets, repetition[of], np.array([p["q"] for p in periods]).reshape(-1, 3)[of])
    return float(np.linalg.norm(nets[1:-1], axis=1).max(initial=0.0))


def _turns(gains: np.ndarray, vmax_m_s: Any) -> np.ndarray:
    """Per axis whether ``gains`` ``(sample, axis)`` turn blood of up to ``vmax_m_s`` noticeably."""
    return 2 * math.pi * np.abs(gains).max(axis=0) * np.asarray(vmax_m_s) > 1e-6
