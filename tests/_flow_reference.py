"""Flowing blood without the package: gradients integrated from the text of a sequence file, and
streamlines walked back step by step."""

from __future__ import annotations

import math

import numpy as np


def readouts(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``k`` (cycles/m) and the first moment (cycles s/m), both ``(readout, sample, 3)``, and the time
    ``(readout, sample)`` in s, about the centre of the last excitation, from sums over 1 us of the
    trapezoids of a Pulseq file. A pulse of use ``r`` negates what was gathered before."""
    rows: dict[str, list[list[str]]] = {}
    name = ""
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("["):
            name = line
        elif line and not line.startswith("#"):
            rows.setdefault(name, []).append(line.split())
    traps, adcs = ({r[0]: [float(v) for v in r[1:]] for r in rows[n]} for n in ("[TRAP]", "[ADC]"))
    pulses = {r[0]: (round(float(r[5]) + float(r[6])), r[-1]) for r in rows["[RF]"]}
    out: list[list] = [[], [], []]
    history = np.zeros((3, 0))
    for _, length, rf, *axes, adc, _ in rows["[BLOCKS]"]:
        n = 10 * int(length)
        at = np.arange(n) + 0.5
        g = np.zeros((3, n))
        for i, trap in enumerate(axes):
            if trap != "0":
                amp, rise, flat, fall, delay = traps[trap]
                u = at - delay
                g[i] = amp * np.clip(np.minimum(u / rise, (rise + flat + fall - u) / fall), 0, 1)
        if rf != "0":
            centre, use = pulses[rf]
            if use == "r":
                history = np.concatenate([-history, -g[:, :centre], g[:, centre:]], 1)
            else:
                history = g[:, centre:]
            continue
        before, history = history.shape[1], np.concatenate([history, g], 1)
        if adc != "0":
            count, dwell_ns, delay = adcs[adc][:3]
            t = (np.arange(history.shape[1]) + 0.5) * 1e-6
            end = np.round(before + delay + (np.arange(int(count)) + 0.5) * dwell_ns * 1e-3)
            out[2].append(end * 1e-6)
            for found, v in zip(out[:2], (history, history * t), strict=True):
                total = np.concatenate([np.zeros((3, 1)), np.cumsum(v, 1)], 1) * 1e-6
                found.append(total[:, end.astype(int)].T)
    return np.array(out[0]), np.array(out[1]), np.array(out[2])


def direct_sum(
    k: np.ndarray, m1: np.ndarray, where_m: np.ndarray, v_m_s: np.ndarray, amount
) -> np.ndarray:
    """``(readout, sample)``: the points ``where_m`` ``(3, n)`` at the pulse, moving at ``v_m_s``."""
    return (np.exp(-2j * math.pi * (k @ where_m + m1 @ v_m_s)) * amount).sum(-1)


def seen_sum(
    k: np.ndarray, m1: np.ndarray, t_s: np.ndarray, where_m: np.ndarray, v_m_s: np.ndarray, half_m: tuple
) -> np.ndarray:
    """:func:`direct_sum` without the points that are beyond ``half_m`` ``(low, high)`` along x at the
    middle of each readout, at the times ``t_s``: what a receiver filter leaves of them."""
    rows = []
    for one, moment, times in zip(k, m1, t_s, strict=True):
        x = where_m[0] + v_m_s[0] * times[len(times) // 2]
        rows.append(direct_sum(one, moment, where_m, v_m_s, (x >= half_m[0]) & (x <= half_m[1])))
    return np.array(rows)


def way_on_a_circle(
    point: np.ndarray, centre: tuple, radius: float, low: float, step: float
) -> float:
    """How far (mm, along the axis) blood at ``point`` has come since it rose above ``low``. The axis
    is a circle about ``centre`` in the x-z plane run from x < centre over the top; a streamline keeps
    its distance from the centre, and is walked back by ``step`` until it is below."""
    x, z = point[0] - centre[0], point[2] - centre[1]
    own, turn, way = math.hypot(x, z), math.atan2(z, x), 0.0
    while centre[1] + own * math.sin(turn) > low:
        turn += step / radius
        way += step
        if turn > 1.5 * math.pi:
            return math.inf
    return way
