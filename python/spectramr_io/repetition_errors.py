"""What eddy currents and concomitant fields add to the repetition of a running scan (``scanner_running``).

Both come from the gradients of one repetition, whose phase encoding alone differs between lines, in size. Each
line is taken as repeated for ever: its eddy currents are then periodic, known in closed form, and leave no
moment after a repetition, and its concomitant phase is the same in every one. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr_io.pulseq import GAMMA_HZ_PER_T
from spectramr_io.scanner_factor import concomitant_hz

__all__ = ["Waveform"]

#: Raster of the gradients, s; a change of slope or of a line's shape below ``_ALIKE`` of the peak is none.
_RASTER, _ALIKE = 1e-6, 1e-6
#: Nodes of the concomitant phase summed at once.
_NODES = 32


class Waveform:
    """The gradients of one repetition of ``seq`` from the centre of its pulse, as straight pieces between
    ``t`` with ``g`` ``(len(t), 3)`` Hz/m, for the line of the largest phase encoding. ``size`` is that
    of every line over it. ``samples`` are the indices of the sample times in ``t``."""

    def __init__(self, seq: Any, rep: Any, delay_s: Sequence[float]) -> None:
        starts = [e.t_excitation_s for e in seq.timeline()]
        ky = rep.k[:, rep.k.shape[1] // 2, 1]
        most = int(np.abs(ky[:-1]).argmax())  # the last repetition is cut short
        whole = ky[most] if ky[most] else 1.0
        self.size = ky / whole
        n = math.ceil(rep.tr_s / _RASTER - 1e-6)
        self.t = np.minimum(np.arange(n + 1) * _RASTER, rep.tr_s)

        def played(line: int) -> np.ndarray:
            axes = [seq.gradients(_RASTER, start_s=starts[line] - late, duration_s=n * _RASTER)[:, i]
                    for i, late in enumerate(delay_s)]  # fmt: skip
            return np.stack(axes, 1) * GAMMA_HZ_PER_T

        g = played(most)
        peak = np.abs(g).max()
        for line in np.unique(np.linspace(0, len(ky) - 2, 8).round().astype(int)):
            want = g * np.array([1.0, self.size[line], 1.0])
            if np.abs(played(int(line)) - want).max() > 1e-3 * peak:
                raise ValueError(
                    "steady state: eddy currents and concomitant fields need lines whose gradients "
                    "differ in the size of the phase encoding alone"
                )
        bend = np.abs(np.diff(g, 2, axis=0)).max(1) > _ALIKE * peak
        corner = np.concatenate([[True], bend, [True]])
        t = np.unique(np.concatenate([self.t[corner], rep.t_s]))
        self.g = np.stack([np.interp(t, self.t, g[:, i]) for i in range(3)], 1)
        self.t, self.samples = t, np.searchsorted(t, rep.t_s)

    def eddy(self, terms: Sequence[tuple[float, float]]) -> np.ndarray:
        """``(sample, 3)``: the moment, cycles/m, that the eddy currents ``(amplitude, tau s)`` add since the pulse
        in a line of ``size`` 1, once periodic."""
        dt = np.diff(self.t)
        slope = np.diff(self.g, axis=0) / dt[:, None]
        out = np.zeros((len(self.t), 3))
        for amplitude, tau in terms:
            decay = np.exp(-dt / tau)
            # From rest, then what a periodic one starts from: e(T) = e0 exp(-T / tau) + own.
            own = np.zeros(3)
            for d, s in zip(decay, slope, strict=True):
                own = own * d + s * tau * (1 - d)
            lag = own / -math.expm1(-float(self.t[-1]) / tau)
            for i, (h, d, s) in enumerate(zip(dt, decay, slope, strict=True)):
                held = s * tau
                part = held * h + (lag - held) * tau * (1 - d)
                out[i + 1] -= amplitude * part
                lag = lag * d + held * (1 - d)
        return np.cumsum(out, 0)[self.samples]

    def concomitant(self, where: Any, larmor_hz: float, axis: int) -> tuple[Any, Any, Any]:
        """Turns of the cells at ``where`` ``(3, n)`` m: of a whole repetition ``(line or 1, n)``, up to the
        middle sample ``(line or 1, n)``, and from there to each sample ``(sample, n)``."""
        import torch

        on = lambda v: torch.as_tensor(v, dtype=torch.float64, device=where.device)  # noqa: E731
        dt, step = np.diff(self.t), np.diff(self.g, axis=0)
        # Two Gauss nodes a piece: exact for what is quadratic in the gradient.
        share = 0.5 + np.array([-0.5, 0.5]) / math.sqrt(3)
        g = on(self.g[:-1, None] + share[:, None] * step[:, None])  # (piece, 2, 3)
        dt = on(dt)
        middle = int(self.samples[len(self.samples) // 2])
        size = on(self.size)
        whole, ahead = (where.new_zeros((len(size), where.shape[1])) for _ in range(2))
        for start in range(0, len(g), _NODES):
            some = g[start : start + _NODES]
            busy = bool(some[..., 1].any())
            lines = size if busy else size[:1]
            scaled = (
                some
                * torch.stack([torch.ones_like(lines), lines, torch.ones_like(lines)], 1)[
                    :, None, None
                ]
            )
            hz = concomitant_hz(scaled, where, larmor_hz, axis).mean(2)  # (line, piece, n)
            weight = dt[start : start + _NODES]
            whole += weight @ hz
            before = weight * (torch.arange(start, start + len(some), device=g.device) < middle)
            ahead += before @ hz
        first, last = int(self.samples[0]), int(self.samples[-1])
        hz = concomitant_hz(g[first:last], where, larmor_hz, axis).mean(1)
        since = torch.cat(
            [where.new_zeros((1, where.shape[1])), (dt[first:last, None] * hz).cumsum(0)]
        )
        since = since - since[middle - first]
        along = since[torch.as_tensor(self.samples - first, device=where.device)]
        return _one(whole), _one(ahead), along


def _one(turns: Any) -> Any:
    """One line of ``turns`` if all of them agree to 1e-5."""
    alike = float((turns - turns[:1]).abs().max()) < 1e-5
    return turns[:1] if alike else turns
