r"""A waveform for each branch of a net of vessels. SIMULATED.

The flow of a ``vessel_net.VesselNet`` is linear in what its free ends let out. With the ends in groups ``g`` of one
waveform ``p_g(t)`` (mean 1 over the beat, ``VesselNet.waves``), and ``u_g`` the flow that only the ends of ``g`` take,

.. math:: u(x, t) = \sum_g p_g(t)\, u_g(x) , \quad u(x) = \sum_g u_g(x) .

The ends that name no waveform take what is left of that of the inflow, so that at every moment the
branches carry what the parent brings; with a ``VesselNet.reservoir`` they follow the inflow and the walls hold the difference
(``wall_reservoir``), which is one more ``u_g`` that no end takes. A ``VolumeFlow`` moves each cell along one ``u`` with one waveform, so a cell
gets ``\sum_g a_g p_g`` with ``a_g = u_g \cdot u / u^2``. In a vessel away from a junction all ``u_g`` are alike and
this is exact. Inside a junction the turning of the direction over the beat is left out; :func:`rows` reports how much.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.vessel_flow import Vessel, waveform
from spectramr_io.wall_reservoir import uptake

__all__ = ["RowWaves", "groups_of", "one_wave", "part_peaks", "rows", "split", "wave_of_groups"]

#: Steps in which the share of a group is told apart, and phases at which the peak of a branch is looked for.
_STEPS, _FINE = 16, 500
#: The same with a reservoir, whose share changes along the whole vessel.
_RESERVOIR_STEPS = 64


@dataclass(frozen=True, eq=False)
class RowWaves:
    """``row`` int64 ``(n,)`` the waveform of each cell, a row of ``waves_cm_s`` ``(row, frame)``, which is ``level``
    ``(row, group)`` times the waveforms of the groups."""

    row: Any
    waves_cm_s: np.ndarray
    level: np.ndarray


def groups_of(net: Any) -> list[tuple[Vessel | None, tuple[str, ...]]]:
    """``(waveform, free ends)``: first the ends without a waveform of their own."""
    out: list[tuple[Vessel | None, tuple[str, ...]]] = [
        (None, tuple(n for n in net.outflow if n not in net.waves))
    ]
    for shape in dict.fromkeys(net.waves.values()):
        out.append((shape, tuple(n for n in net.outflow if net.waves.get(n) == shape)))
    return out


def wave_of_groups(net: Any, vessel: Vessel, frames: int, later: float = 0.0) -> np.ndarray:
    """``(group, frame)`` cm/s on the reference axis: ``p_g`` times the mean of the waveform of ``vessel``, ``later`` by a
    share of the beat. Behind the groups of ends come the rows of ``Flap.swing`` and of ``VesselNet.reservoir``, for a net that has them."""
    at = [((i + 0.5) / frames - later) % 1.0 for i in range(frames)]
    whole = np.array([waveform(vessel, s) for s in at])
    mean, groups = whole.mean(), groups_of(net)
    if abs(mean) < 1e-9:
        raise ValueError("a net whose branches have waveforms needs a mean speed other than 0")
    out = np.empty((len(groups), frames))
    swing = [2.0 * whole - mean] if net.swing else []
    left, share = whole.copy(), 1.0
    for g, (shape, ends) in enumerate(groups[1:], 1):
        own = np.array([waveform(shape or vessel, s) for s in at])
        if own.mean() <= 0:
            raise ValueError(f"the waveform of {list(ends)} needs a mean above 0")
        out[g] = own / own.mean() * mean
        part = sum(net.outflow[n] for n in ends)
        left, share = left - part * out[g], share - part
    if not net.reservoir:
        out[0] = left / share
        return np.vstack([out, *swing])
    out[0] = whole
    taken = [sum(net.outflow[n] for n in ends) for _, ends in groups]
    return np.vstack([out, *swing, whole + uptake(whole, out, taken)])


def one_wave(n: int, waves_cm_s: np.ndarray, device: Any) -> RowWaves:
    """``n`` cells that all have the one waveform ``(1, frame)``."""
    import torch

    return RowWaves(torch.zeros(n, dtype=torch.int64, device=device), waves_cm_s, np.ones((1, 1)))


def rows(
    unit: Any, by_wave: Any, waves_cm_s: np.ndarray, *, reservoir: bool = False
) -> tuple[RowWaves, dict]:
    """The waveforms of cells, and what a record says of them. ``unit`` ``(3, n)`` and ``by_wave`` ``(group, 3, n)`` are
    their mean flow and that of each group, whose shares are taken along the mean flow. Shares within a step of ``1 / 16`` (``1 / 64`` with a ``reservoir``)
    are one waveform, with their median: that of the straight vessel, which holds most of them."""
    import torch

    square = unit.square().sum(0)
    shares = (by_wave * unit).sum(1) / square.clamp_min(1e-300)
    shares = torch.where(square > 0, shares, 1.0 / len(by_wave))
    key = torch.round(shares.clamp(-1.0, 2.0) * (_RESERVOIR_STEPS if reservoir else _STEPS)).long()
    levels, row = torch.unique(key, dim=1, return_inverse=True)
    count = torch.bincount(row, minlength=levels.shape[1])
    middle = count.cumsum(0) - count + count // 2
    held = []
    for share in shares[1:]:
        order = share.argsort(stable=True)
        order = order[row[order].argsort(stable=True)]
        held.append(share[order][middle])
    level = torch.stack([1.0 - sum(held), *held])
    # What the cells miss of their flow in the worst frame, over the root mean square of the flow.
    mean = abs(float(waves_cm_s[0].mean()))
    whole, worst = unit.square().sum().sqrt() * mean, 0.0
    for wave in waves_cm_s.T:
        p = torch.as_tensor(wave, device=unit.device, dtype=unit.dtype)
        with exact_products(p):
            missed = torch.tensordot(p, by_wave, 1) - unit * (p @ level)[row]
        worst = max(worst, float(missed.square().sum().sqrt() / whole))
    each = level.T.cpu().numpy()
    own = each @ waves_cm_s
    return RowWaves(row, own, each), {"waveforms": len(own), "rms_left_out": worst}


def part_peaks(
    net: Any, by_group: Sequence[Mapping[str, float]], vessel: Vessel
) -> dict[str, float]:
    """The highest speed in cm/s on the axis of every part, away from forks and stenoses, when each group of ends
    makes it carry ``by_group`` over the flow of the reference part."""
    waves, first = wave_of_groups(net, vessel, _FINE), net.parts[net.reference].radius_mm
    return {
        n: float(np.abs(sum(g[n] * w for g, w in zip(by_group, waves, strict=True))).max())
        * (first / p.radius_mm) ** 2
        for n, p in net.parts.items()
    }


def split(flow: Any, tubes: Sequence[Any]) -> Any:
    """``flow`` of ``tubes`` with a row of ``waves_cm_s`` for each waveform of the tubes that have
    several; ``flow.group`` tells the vessel of a row. Itself where every tube has one."""
    import torch

    if all(t.waves is None for t in tubes):
        return flow
    where = torch.full((int(np.prod(flow.shape)),), -1, dtype=torch.int64, device=flow.cells.device)
    group, table = [], []
    for i, tube in enumerate(tubes):
        where[tube.cells] = len(group)
        own = flow.waves_cm_s[i : i + 1]
        if tube.waves is not None:
            where[tube.cells] += tube.waves.row
            own = tube.waves.waves_cm_s
        group += [i] * len(own)
        table.append(own)
    of, waves = np.array(group), np.concatenate(table)
    first = torch.as_tensor(np.searchsorted(of, np.arange(len(tubes))), device=flow.cells.device)

    walls = flow.wall
    if walls is not None:  # a ring takes the waveform of the lumen beside it
        where[walls.taken.cells] = where[walls.taken.wall.source]

    def renumbered(part: Any, **more: Any) -> Any:
        row = where[part.cells]
        # Blood at rest beside a jet is no cell of its tube.
        row = torch.where(row < 0, first[part.vessel], row)
        onset = None if part.onset_cm_s is None else part.onset_cm_s[of]
        own = None if part.wall is None else replace(part.wall.for_rows(of), **more)
        return replace(part, vessel=row, waves_cm_s=waves, group=of, onset_cm_s=onset, wall=own)

    return renumbered(flow, **({} if walls is None else {"taken": renumbered(walls.taken)}))
