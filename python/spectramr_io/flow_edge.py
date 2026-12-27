"""Blood that has left the field of view along the readout by the time it is read. SIMULATED.

The receiver filter of a scanner passes only what lies in the field of view along the readout, so blood
that moved past its edge between the excitation and the readout gives no signal; without this it would
fold to the opposite edge. Along a phase encoding it folds, as in a scan. Only readouts of a constant
gradient have such an edge here; ramp-sampled and spiral ones let everything pass. Blood that is outside
at the excitation already folds as resting tissue does, and none enters from outside: a vessel is dark
over ``v TE`` where it comes in along the readout.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io._kept import Kept

__all__ = ["Edges", "beyond_columns", "edges", "split"]

#: Most sets of readouts with cells of their own beyond the edge.
_GROUPS = 64
_EDGES = Kept(8)


@dataclass(frozen=True, eq=False)
class Edges:
    """Per readout ``j`` the turns per sample and metre ``step`` ``(j, 3)``, the time ``t_s`` from the
    excitation to its middle, and the turns per sample ``low`` and ``high`` at the ends of the field of
    view, infinite where the gradient is not constant."""

    step: np.ndarray
    t_s: np.ndarray
    low: np.ndarray
    high: np.ndarray

    def lost(self, j: int, where_m: Any, v_m_s: Any) -> Any:
        """``(n,)`` bool: the cells at ``where_m`` ``(3, n)`` at the excitation that a ``v_m_s`` has
        carried out of the field of view by readout ``j``."""
        import torch

        step = torch.as_tensor(self.step[j], device=v_m_s.device)
        at = step @ where_m.double()
        then = at + step @ v_m_s.double() * float(self.t_s[j])
        low, high = float(self.low[j]), float(self.high[j])
        return (at >= low) & (at <= high) & ((then < low) | (then > high))


def edges(seq: Any, field_t: float) -> Edges:
    """The :class:`Edges` of the readouts of ``seq``."""
    return _EDGES.of(seq.native, float(field_t), lambda: _edges(seq, float(field_t)))


def _edges(seq: Any, field_t: float) -> Edges:
    from spectramr_io.blood_flow import readout_times

    periods, readouts = _native.sequence_periods(seq.native, field_t)
    rows = []
    for readout, times in zip(readouts, readout_times(seq, periods, readouts), strict=True):
        n, steps = len(times), np.diff(np.asarray(readout["q"]), axis=0)
        mean = steps.mean(axis=0) if n > 1 else np.zeros(3)
        size = np.linalg.norm(mean)
        flat = size > 0 and np.abs(steps - mean).max() < 1e-3 * size
        low, high = (-(n // 2 + 0.5) / n, (n - n // 2 - 0.5) / n) if flat else (-np.inf, np.inf)
        if mean[np.abs(mean).argmax()] < 0:  # read backwards: pixel ``n // 2`` still is the middle
            low, high = -high, -low
        rows.append([*mean, times[n // 2], low, high])
    out = np.array(rows).reshape(-1, 6)
    return Edges(out[:, :3], out[:, 3], out[:, 4], out[:, 5])


def split(
    of: Edges, readouts: np.ndarray, chosen: np.ndarray, where_m: Any, v_m_s: Any
) -> Iterator[tuple[np.ndarray, Any]]:
    """``chosen`` in groups that lose the same cells, each with those cells, bool ``(n,)``.
    ``readouts[chosen]`` are their numbers in the sequence."""
    import torch

    number = readouts[chosen]
    rows = np.column_stack([of.step, of.t_s, of.low])[number]
    kinds, back = np.unique(rows.round(9), axis=0, return_inverse=True)
    first = [int(number[np.flatnonzero(back.ravel() == i)[0]]) for i in range(len(kinds))]
    masks = torch.stack([of.lost(j, where_m, v_m_s) for j in first])
    if not bool(masks.any()):
        yield chosen, masks[0]
        return
    masks, same = torch.unique(masks, dim=0, return_inverse=True)
    if len(masks) > _GROUPS:
        raise ValueError(
            f"flowing blood leaves the field of view in {len(masks)} different ways along the readouts, "
            f"more than {_GROUPS}; keep the vessel off the edge or take a larger field of view"
        )
    group = same.cpu().numpy()[back.ravel()]
    for i, mask in enumerate(masks):
        yield chosen[group == i], mask


def beyond_columns(
    of: Edges, where_m: np.ndarray, direction: np.ndarray, fastest_m_s: float
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """For blood of one ``direction`` and many speeds: groups of the cells ``where_m`` ``(3, n)`` that
    lie alike along the readout, as bool ``(n,)``, and per readout the speed in m/s above which their
    blood is lost; those that lose none below ``fastest_m_s`` are left out. The readouts must be
    parallel, else none is lost."""
    rate = of.step @ direction * of.t_s
    size = np.linalg.norm(of.step, axis=1)
    if not size.any() or not rate.any() or not np.isfinite(of.low).any():
        return
    axis = of.step[size.argmax()] / size.max()
    along = of.step @ axis
    if np.abs(of.step - along[:, None] * axis).max() > 1e-6 * size.max():
        return
    columns, back = np.unique((axis @ where_m).round(9), return_inverse=True)
    for i, place in enumerate(columns):
        at = along * place
        with np.errstate(divide="ignore", invalid="ignore"):
            limit = (np.where(rate > 0, of.high, of.low) - at) / rate
        inside = (at >= of.low) & (at <= of.high) & (rate != 0)
        limit = np.where(inside, limit, np.inf)
        if limit.min() < fastest_m_s:
            yield back.ravel() == i, limit
