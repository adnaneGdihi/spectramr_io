"""Blood that has left the field of view along the readout by the time it is read. SIMULATED.

The receiver filter of a scanner passes only what lies in the field of view along the readout, so blood
that moved past its edge by the readout, from its place at the excitation or at the time of
:meth:`Edges.about`, gives no signal; without this it would fold to the opposite edge. Along a phase
encoding it folds, as in a scan. Only readouts of a constant gradient have such an edge here; ramp-sampled
and spiral ones let everything pass. Blood whose place is outside already folds as resting tissue does,
and none enters from outside: a vessel is dark over ``v TE`` where it comes in along the readout.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io._kept import Kept
from spectramr_io.flow_moments import readout_times
from spectramr_io.sequence_read import read_periods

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

    def about(self, placed_s: float) -> Edges:
        """The edges for cells that are at their place ``placed_s`` after the excitation."""
        return replace(self, t_s=self.t_s - placed_s) if placed_s else self

    def lost(self, j: int, where_m: Any, v_m_s: Any, times: Any = 1.0) -> Any:
        """``(n,)`` bool: the cells whose place is ``where_m`` ``(3, n)`` that a ``v_m_s`` ``times`` as fast,
        a number or ``(..., n)``, has carried out of the field of view by readout ``j``."""
        import torch

        step = torch.as_tensor(self.step[j], device=v_m_s.device)
        at = step @ where_m.double()
        then = at + step @ v_m_s.double() * times * float(self.t_s[j])
        low, high = float(self.low[j]), float(self.high[j])
        return (at >= low) & (at <= high) & ((then < low) | (then > high))


def edges(seq: Any, field_t: float) -> Edges:
    """The :class:`Edges` of the readouts of ``seq``."""
    return _EDGES.of(seq.native, float(field_t), lambda: _edges(seq, float(field_t)))


def _edges(seq: Any, field_t: float) -> Edges:
    readouts, times = read_periods(seq, field_t)[2], readout_times(seq, field_t)
    out, sizes = np.zeros((len(times), 6)), np.array([len(t) for t in times], dtype=np.int64)
    for n in np.unique(sizes):
        same = np.flatnonzero(sizes == n)
        steps = np.diff(np.stack([readouts[i]["q"] for i in same]), axis=1)
        mean = steps.mean(axis=1) if n > 1 else np.zeros((len(same), 3))
        size = np.linalg.norm(mean, axis=1)
        off = np.abs(steps - mean[:, None]).max(axis=(1, 2), initial=0.0)
        flat = (size > 0) & (off < 1e-3 * size)
        low, high = (np.where(flat, v / n, np.inf) for v in (n // 2 + 0.5, n - n // 2 - 0.5))
        # Read backwards, pixel ``n // 2`` still is the middle.
        back = np.take_along_axis(mean, np.abs(mean).argmax(1)[:, None], 1)[:, 0] < 0
        middle = [times[i][n // 2] for i in same]
        ends = np.where(back, high, low), np.where(back, low, high)
        out[same] = np.column_stack([mean, middle, -ends[0], ends[1]])
    return Edges(out[:, :3], out[:, 3], out[:, 4], out[:, 5])


def split(
    of: Edges, readouts: np.ndarray, chosen: np.ndarray, where_m: Any, v_m_s: Any, pose: Any = None
) -> Iterator[tuple[np.ndarray, Any]]:
    """``chosen`` in groups that lose the same cells, each with those cells, bool ``(n,)``.
    ``readouts[chosen]`` are their numbers in the sequence. With a ``pose`` for each of them ``where_m`` and
    ``v_m_s`` are ``(P, 3, n)``."""
    import torch

    number = readouts[chosen]
    rows = np.column_stack([of.step, of.t_s, of.low])[number]
    if pose is not None:
        rows = np.column_stack([rows, pose])
    kinds, back = np.unique(rows.round(9), axis=0, return_inverse=True)
    first = [int(np.flatnonzero(back.ravel() == i)[0]) for i in range(len(kinds))]
    if pose is None:
        masks = torch.stack([of.lost(int(number[j]), where_m, v_m_s) for j in first])
    else:
        at = [(int(number[j]), int(pose[j])) for j in first]
        masks = torch.stack([of.lost(j, where_m[p], v_m_s[p]) for j, p in at])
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
