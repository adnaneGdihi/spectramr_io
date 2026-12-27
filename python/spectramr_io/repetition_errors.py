"""What eddy currents and concomitant fields add to the repetition of a running scan (``scanner_running``).

Both come from the gradients of one repetition. Every line has its own: a sequence may play a small phase
encoding with a plateau and a large one with longer ramps. Each line is taken as repeated for ever: its eddy
currents are then periodic, known in closed form, and leave no moment after a repetition, and its concomitant
phase is the same in every one. SIMULATED data.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from spectramr_io.pulseq import GAMMA_HZ_PER_T
from spectramr_io.scanner_factor import concomitant_hz

__all__ = ["Waveform", "lagged"]

#: Raster of the gradients, s; a change of slope below ``_ALIKE`` of the peak is none, and gradients that
#: differ between lines by less than ``_SAME`` of it are one.
_RASTER, _ALIKE, _SAME = 1e-6, 1e-6, 1e-3
#: Pieces of the concomitant phase summed at once, and how many values (line, piece, node, cell) at most.
_PIECES, _VALUES = 16, 1 << 23
#: Parts of a repetition, at most, in which the gradient of an eddy current is followed.
_FINEST = 64


class Waveform:
    """The gradients of the repetition of every line of ``seq`` from the centre of its pulse: ``whole``
    ``(line, time, 3)`` Hz/m at the times ``raster``. ``reads_s`` are the times of the samples."""

    def __init__(self, seq: Any, rep: Any, delay_s: Sequence[float]) -> None:
        starts = np.asarray([e.t_excitation_s for e in seq.timeline()])
        n = math.ceil(rep.tr_s / _RASTER - 1e-6)
        self.raster = np.minimum(np.arange(n + 1) * _RASTER, rep.tr_s)
        self.reads_s = np.asarray(rep.t_s)

        def played(start: float) -> np.ndarray:
            axes = [seq.gradients(_RASTER, start_s=start - late, duration_s=n * _RASTER)[:, i]
                    for i, late in enumerate(delay_s)]  # fmt: skip
            return np.stack(axes, 1) * GAMMA_HZ_PER_T

        self.whole = np.stack([played(float(start)) for start in starts])  # (line, time, 3)
        # The sequence ends within its last repetition: that ends as the line of the nearest size does.
        ky = rep.k[:, rep.k.shape[1] // 2, 1]
        near = int(np.abs(np.abs(ky[:-1]) - abs(ky[-1])).argmin())
        ratio = ky[-1] / ky[near] if ky[near] else 0.0
        over = self.raster > seq.duration_s - starts[-1] + min(delay_s)
        self.whole[-1, over] = self.whole[near, over] * np.array([1.0, ratio, 1.0])
        self.peak = np.abs(self.whole).max()
        first, last = np.searchsorted(self.raster, self.reads_s[[0, -1]])
        if np.ptp(self.whole[:, first:last], axis=0).max() > _SAME * self.peak:
            raise ValueError(
                "steady state: concomitant fields need lines whose gradients during the readout are the same"
            )

    def nodes(self, more: Any = ()) -> tuple[np.ndarray, np.ndarray]:
        """``t`` ``(line, node)`` and ``g`` ``(line, node, 3)``: straight pieces between the corners of
        each line and the times ``more``. A line with fewer corners than another ends in pieces of no
        length."""
        n = len(self.raster) - 1
        bend = np.abs(np.diff(self.whole, 2, axis=1)).max(2) > _ALIKE * self.peak
        most = int(bend.sum(1).max())
        at = np.where(bend, np.arange(1, n), n)
        at = np.partition(at, most - 1, axis=1)[:, :most] if 0 < most < n - 1 else at[:, :most]
        lines = len(at)
        fixed = np.broadcast_to(
            np.concatenate([[0.0, self.raster[-1]], more]), (lines, len(more) + 2)
        )
        t = np.sort(np.concatenate([self.raster[at], fixed], 1), axis=1)
        low = np.minimum((t / _RASTER + 1e-6).astype(int), n - 1)
        step = self.raster[low + 1] - self.raster[low]
        share = ((t - self.raster[low]) / step)[..., None]
        row = np.arange(lines)[:, None]
        return t, self.whole[row, low] * (1 - share) + self.whole[row, low + 1] * share

    def eddy_from_rest(self, terms: Sequence[tuple[float, float]], at_s: Any) -> tuple[Any, Any]:
        """``(line, time, 3)``: the moment, cycles/m, that the eddy currents ``(amplitude, tau s)`` add from the
        pulse to the times ``at_s`` if there were none before, and ``(line, term, 3)``: what each leaves at the
        end of the repetition, Hz/m over its amplitude."""
        if np.ptp(self.whole[..., ::2], axis=0).max() > _SAME * self.peak:
            raise ValueError(
                "steady state: eddy currents need lines whose gradients along x and z are the same"
            )
        at_s = np.asarray(at_s)
        t, g = self.nodes(at_s)
        dt = np.diff(t, axis=1)[..., None]
        slope = np.diff(g, axis=1) / np.maximum(dt, 1e-15) * (dt > 1e-12)
        out, left = np.zeros_like(g), []
        for amplitude, tau in terms:
            decay, held, lag = np.exp(-dt / tau), slope * tau, np.zeros_like(g[:, 0])
            for i in range(dt.shape[1]):
                part = held[:, i] * dt[:, i] + (lag - held[:, i]) * tau * (1 - decay[:, i])
                out[:, i + 1] -= amplitude * part
                lag = lag * decay[:, i] + held[:, i] * (1 - decay[:, i])
            left.append(lag)
        out = np.cumsum(out, 1)
        # The times are among the nodes of every line.
        where = np.stack([np.searchsorted(row, at_s - 1e-12) for row in t])
        return np.take_along_axis(out, where[..., None], 1), np.stack(left, 1)

    def eddy(self, terms: Sequence[tuple[float, float]], at_s: Any = None) -> np.ndarray:
        """``(line, sample, 3)``: the same moment up to the samples, or to ``at_s``, once periodic."""
        at_s = self.reads_s if at_s is None else np.asarray(at_s)
        out, left = self.eddy_from_rest(terms, at_s)
        for i, (_, tau) in enumerate(terms):
            left[:, i] /= -math.expm1(-float(self.raster[-1]) / tau)
        return out + np.einsum("lix,ti->ltx", left, lagged(terms, at_s))

    def lags(self, terms: Sequence[tuple[float, float]]) -> np.ndarray:
        """``(line, term, 3)``: the lag of the eddy currents at the pulse, once periodic, Hz/m over their
        amplitude."""
        left = self.eddy_from_rest(terms, [self.raster[-1]])[1]
        return left / -np.expm1(-self.raster[-1] / np.asarray([tau for _, tau in terms]))[:, None]

    def concomitant(
        self, where: Any, larmor_hz: float, axis: int, terms: Sequence[tuple[float, float]] = (),
        lag: Any = None,
    ) -> tuple[Any, Any, Any]:  # fmt: skip
        """Turns of the cells at ``where`` ``(3, n)`` m: of a whole repetition ``(line or 1, n)``, up to the
        middle sample ``(line or 1, n)``, and from there to each sample ``(sample, n)``. The gradients hold the
        eddy currents ``terms``, whose ``lag`` at the pulse is that of ``lags`` or given; from the middle
        sample on they are those of a mean line."""
        import torch

        on = lambda v: torch.as_tensor(v, dtype=torch.float64, device=where.device)  # noqa: E731
        # Two Gauss nodes a piece: exact for what is quadratic in the gradient.
        share = 0.5 + np.array([-0.5, 0.5]) / math.sqrt(3)

        def pieces(t: np.ndarray, g: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            step = np.diff(g, axis=1)
            return np.diff(t, axis=1), g[:, :-1, None] + share[:, None] * step[:, :, None]

        fine = np.empty(0)
        if terms:
            lag = self.lags(terms) if lag is None else lag
            # Two nodes follow an exponential to 1e-3 over its own time.
            fine = max(min(tau for _, tau in terms), self.raster[-1] / _FINEST)
            fine = np.arange(fine, self.raster[-1], fine)
        middle = self.reads_s[len(self.reads_s) // 2]
        t, g = self.nodes([middle, *fine])
        dt, two = pieces(t, g)
        if terms:
            two = two + _eddy_at(terms, lag, t, g, share)
        early = dt * (t[:, 1:] <= middle + 1e-12)
        lines = len(t)
        if np.ptp(two, axis=0).max() < _ALIKE * self.peak and np.ptp(dt, axis=0).max() < 1e-12:
            lines = 1  # no phase encoding at all
        whole, ahead = (where.new_zeros((lines, where.shape[1])) for _ in range(2))
        dt, early, two = on(dt[:lines]), on(early[:lines]), on(two[:lines])
        block = max(1, _VALUES // (2 * _PIECES * lines))
        for start in range(0, where.shape[1], block):
            cells = slice(start, start + block)
            for i in range(0, two.shape[1], _PIECES):
                some = slice(i, i + _PIECES)
                # (line, piece, cell)
                hz = concomitant_hz(two[:, some], where[:, cells], larmor_hz, axis).mean(2)
                whole[:, cells] += torch.einsum("lp,lpn->ln", dt[:, some], hz)
                ahead[:, cells] += torch.einsum("lp,lpn->ln", early[:, some], hz)
        # No line has a phase encoding during its readout, so what is left is that of any.
        first, last = self.reads_s[0], self.reads_s[-1]
        t, g = self.nodes(self.reads_s)
        read = (t[0] >= first - 1e-12) & (t[0] <= last + 1e-12)
        dt, two = pieces(t[:1, read], g[:1, read])
        if terms:
            # The times of the samples are nodes of every line, but not the same ones.
            at = np.stack([np.searchsorted(row, t[0, read] - 1e-12) for row in t])
            more = _eddy_at(terms, lag, t, g, share)
            two = two + np.take_along_axis(more, at[:, :-1, None, None], 1).mean(0)
        dt, two = on(dt[0])[:, None], on(two[0])
        at = torch.as_tensor(np.searchsorted(t[0, read], self.reads_s - 1e-12), device=where.device)
        along = where.new_empty((len(at), where.shape[1]))
        block = max(1, _VALUES // (2 * len(two)))
        for start in range(0, where.shape[1], block):
            cells = slice(start, start + block)
            turns = dt * concomitant_hz(two, where[:, cells], larmor_hz, axis).mean(1)
            along[:, cells] = torch.cat([turns.new_zeros((1, turns.shape[1])), turns.cumsum(0)])[at]
        return _one(whole), _one(ahead), along - along[len(at) // 2]


def _eddy_at(terms: Any, lag: np.ndarray, t: np.ndarray, g: np.ndarray, share: Any) -> np.ndarray:
    """``(line, piece, node, 3)`` Hz/m: the gradient of the eddy currents at the parts ``share`` of the pieces
    between the times ``t`` ``(line, time)`` of the gradients ``g``, from the ``lag`` ``(line, term, 3)`` on."""
    dt = np.diff(t, axis=1)[..., None]
    slope = np.diff(g, axis=1) / np.maximum(dt, 1e-15) * (dt > 1e-12)
    out = np.zeros((*slope.shape[:2], len(share), 3))
    for k, (amplitude, tau) in enumerate(terms):
        now, held = np.broadcast_to(lag[:, k], g[:, 0].shape), slope * tau
        for i in range(dt.shape[1]):
            for j, part in enumerate(share):
                fades = np.exp(-part * dt[:, i] / tau)
                out[:, i, j] -= amplitude * (held[:, i] + (now - held[:, i]) * fades)
            now = held[:, i] + (now - held[:, i]) * np.exp(-dt[:, i] / tau)
    return out


def lagged(terms: Sequence[tuple[float, float]], at_s: Any) -> np.ndarray:
    """``(time, term)``: the moment at ``at_s`` of what was left at the pulse, over what was left."""
    at_s = np.asarray(at_s)[:, None]
    amplitude, tau = np.asarray(terms, np.float64).T
    return amplitude * tau * np.expm1(-at_s / tau)


def _one(turns: Any) -> Any:
    """One line of ``turns`` if all of them agree to 1e-5."""
    alike = float((turns - turns[:1]).abs().max()) < 1e-5
    return turns[:1] if alike else turns
