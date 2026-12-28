r"""The k-space and the diffusion weighting of one coherence pathway of a sequence.

The timeline of a file (``PulseqSequence.timeline``) follows magnetisation that stays transverse from the
excitation on and turns round at refocusing pulses. A stimulated echo is stored along z in between, where no
gradient acts on it. :func:`pathway` takes the order ``p`` of the coherence after every pulse, ``+1`` or ``-1``
transverse and ``0`` stored: :math:`k(t) = \int p\, G\, dt` and :math:`b = 4 \pi^2 \int |k|^2 dt`, which
goes on while the coherence is stored.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.nuclei import GAMMA_HZ_PER_T

__all__ = ["pathway", "pulse_times", "solved_area"]

_STEP_S = 1e-5
#: Gauss points of a step and their weights: exact for the fourth power that |k|^2 is of the time.
_AT = np.array([0.5 - 0.15**0.5, 0.5, 0.5 + 0.15**0.5])
_WEIGHT = np.array([5.0, 8.0, 5.0]) / 18.0


def pulse_times(seq: Any) -> list[tuple[float, str]]:
    """``(centre in s, use)`` of every RF pulse of the parsed ``seq``, by the letters of the file format; 1.4 files
    state no use, and theirs is ``u``, undefined."""
    pulses = _native.sequence_pulse_events(seq.native)
    return list(zip(pulses["center_s"].tolist(), pulses["use"], strict=True))


def pathway(seq: Any, orders: Sequence[int]) -> list[dict[str, Any]]:
    """``k`` ``(sample, 3)`` in cycles/m and ``b`` in s/mm^2 at the middle sample of every readout of ``seq``
    on the pathway that has ``orders`` after the excitation and each pulse that follows it.
    Gradients must bend, and pulses be centred, on the 10 us raster."""
    orders = [int(p) for p in orders]
    if not orders or orders[-1] != 1 or orders[0] == 0 or not set(orders) <= {-1, 0, 1}:
        raise ValueError(
            f"orders must hold -1, 0 and 1, begin transverse and end with 1, got {orders}"
        )
    events, pulses = seq.timeline(), [t for t, _ in pulse_times(seq)]
    of: dict[int, list[int]] = {}
    for i, e in enumerate(events):
        of.setdefault(e.repetition, []).append(i)
    out: list[dict[str, Any]] = [{} for _ in events]
    for mine in of.values():
        begin = float(events[mine[0]].t_excitation_s)
        until = max(float(events[i].sample_times_s[-1]) for i in mine)
        inside = [t - begin for t in pulses if begin - 1e-9 <= t < until]
        if len(inside) != len(orders):
            raise ValueError(
                f"orders {orders} are not one per pulse: {len(inside)} precede the readout"
            )
        steps = int((until - begin) / _STEP_S) + 1
        g = seq.gradients(_STEP_S, start_s=begin, duration_s=steps * _STEP_S) * GAMMA_HZ_PER_T
        turn = np.searchsorted(np.array(inside) + 1e-9, (np.arange(len(g) - 1) + 0.5) * _STEP_S) - 1
        p = np.array(orders, float)[turn][:, None]
        low, rise = p * g[:-1], p * np.diff(g, axis=0)
        at = np.concatenate([np.zeros((1, 3)), np.cumsum(low + rise / 2, axis=0) * _STEP_S])

        def moment(at: Any, low: Any, rise: Any, u: Any) -> Any:
            """k a share ``u`` into steps that begin at ``at``."""
            return at + (low * u + rise * u * u / 2) * _STEP_S

        size = 0.0
        for c, u in zip(_WEIGHT, _AT, strict=True):
            x, y, z = (moment(at[:-1], low, rise, u) ** 2).T
            size = size + c * (x + y + z)
        grown = np.concatenate([[0.0], np.cumsum(size) * 4 * np.pi**2 * _STEP_S * 1e-6])
        for i in mine:
            t = (np.asarray(events[i].sample_times_s) - begin) / _STEP_S
            step = np.minimum(t.astype(int), len(low) - 1)
            mid = len(t) // 2
            b = np.interp(t[mid], np.arange(len(grown)), grown)
            out[i] = {"k": moment(at[step], low[step], rise[step], (t - step)[:, None]), "b": float(b)}
    return out


def solved_area(target: float, weighting: Callable[[float], float], first: float) -> float:
    """The area (cycles/m) of a lobe for which ``weighting(area)`` is ``target`` s/mm^2, by secants on its root,
    which is close to linear; ``first`` is a guess from below."""
    none = weighting(0.0)
    if not target > none:
        raise ValueError(
            f"b_value {target:g} is below the {none:.3g} s/mm^2 of the other gradients"
        )
    a, b = 0.5 * first, first
    fa, fb = (weighting(v) ** 0.5 - target**0.5 for v in (a, b))
    for _ in range(20):
        if abs(fb) < 1e-7 * target**0.5 or fb == fa:
            break
        a, b, fa = b, b - fb * (b - a) / (fb - fa), fb
        fb = weighting(b) ** 0.5 - target**0.5
    return b
