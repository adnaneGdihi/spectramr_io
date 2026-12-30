r"""Blood followed cell by cell through the flow of a net of vessels. SIMULATED.

Inside a cell each component of the velocity is linear between its two faces, so a streamline and the
time it takes have a closed form (Pollock, Ground Water 26:743, 1988, doi:10.1111/j.1745-6584.1988.tb00425.x):
``x(t)`` along an axis is exponential in ``t``, and the blood leaves by the face it reaches first. The time is
that of a flow whose reference axis moves at 1, so it is the way of that axis in mm: what
``volume_flow.VolumeFlow`` holds.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.vessel_net import NetFlow

__all__ = ["comes_back", "way"]

#: Cells crossed between two looks at which streamlines are done.
_LOOK = 16


def _follow(flow: NetFlow, cell: Any, place: Any, sign: float, inside: Any) -> tuple[Any, Any]:
    """Streamlines from ``place`` ``(3, m)`` (0 to 1 across each axis) in ``cell``, with the flow (``sign`` 1)
    or against it, while they are in the cells ``inside``. ``(way (m,), cell (m,))``: what the axis moves until each
    leaves them and the cell it comes to; infinite and -1 where it ends or comes to rest inside."""
    import torch

    size = flow.speed.new_tensor(flow.size_mm)[:, None]
    # Rates across a cell: 1 / mm of the axis.
    rate = sign * flow.speed / size[:, None]
    total = torch.full((cell.numel(),), math.inf, dtype=torch.float64, device=cell.device)
    last = torch.full_like(cell, -1)
    index = torch.arange(cell.numel(), device=cell.device)
    passed = torch.zeros_like(total)
    live = torch.ones_like(cell, dtype=torch.bool)
    for step in range(1, 8 * int(flow.cells.at.amax() - flow.cells.at.amin() + 1) + 4000):
        low, high = rate[:, 0, cell], rate[:, 1, cell]
        slope = high - low
        here = low + slope * place
        up = here > 0
        goal, edge = torch.where(up, high, low), up.to(place)
        open_ = (goal * here > 0) & (here.abs() > 1e-12)
        ratio = torch.where(open_, slope * (edge - place) / torch.where(open_, here, 1.0), 0.0)
        # log1p(ratio) / slope, by its series where the velocity hardly changes.
        flat = ratio.abs() < 1e-6
        time = torch.where(
            flat, (edge - place) / torch.where(open_, here, 1.0) * (1 - ratio / 2),
            torch.log1p(ratio.clamp_min(-1 + 1e-15)) / torch.where(flat, 1.0, slope),
        )  # fmt: skip
        time = torch.where(open_, time, math.inf)
        first, axis = time.min(0)
        ends = first.isinf()
        first = torch.where(ends, 0.0, first)
        grown = slope * first
        moved = torch.where(
            grown.abs() < 1e-6, here * first * (1 + grown / 2),
            here * torch.expm1(grown) / torch.where(grown.abs() < 1e-6, 1.0, slope),
        )  # fmt: skip
        place = (place + moved).clamp(0, 1)
        side = up.gather(0, axis[None])[0].long()
        on = flow.next[axis, side, cell]
        place = place.scatter(0, axis[None], 1.0 - side[None].to(place))
        ends |= on < 0
        passed = passed + first
        out = ~ends & ~inside[on] & live
        # Not by the mask `out`, whose size the host would wait for at every step on CUDA.
        total[index], last[index] = torch.where(out, passed, total[index]), torch.where(out, on, last[index])
        live = live & ~ends & ~out
        cell = torch.where(live, on, cell)
        if step % _LOOK == 0:
            kept = live.nonzero()[:, 0]
            if not len(kept):
                return total, last
            index, cell, passed, place = index[kept], cell[kept], passed[kept], place[:, kept]
            live = live[kept]
    return total, last  # what still turns inside never was outside


def way(flow: NetFlow, cells: Any, inside: Any, *, onward: bool) -> Any:
    """``(2, n)``: the way of the blood in ``cells`` since it came into the cells ``inside`` (bool, one per
    cell of the net), or with ``onward`` until it leaves them, to the two ends of each cell. Infinite: blood
    of a vessel that begins, or ends, inside."""
    import torch

    dwell = flow.dwell[cells]
    moving = dwell.isfinite()
    centre = torch.full((3, len(cells)), 0.5, dtype=torch.float64, device=cells.device)
    sign = 1.0 if onward else -1.0
    total = _follow(flow, cells, centre, sign, inside)[0]
    near = (total - dwell / 2).clamp_min(0.0)
    known = moving & total.isfinite()
    return torch.where(known, torch.stack([near, near + dwell]), math.inf)


def comes_back(flow: NetFlow, inside: Any) -> float:
    """The blood entering the cells ``inside`` that had been there before, as a share of the blood that passes through them."""
    import torch

    entries: dict[int, tuple] = {}
    for side in (0, 1):
        on = flow.next[2, side]
        border = inside & (on >= 0) & ~inside[on]
        enters = flow.speed[2, side] * (1.0 if side == 0 else -1.0) * border
        entries[side] = enters.clamp_min(0.0), (-enters).clamp_min(0.0)
    # From a slab that holds the start of the net the blood only leaves.
    total = torch.maximum(*(sum(v[i].sum() for v in entries.values()) for i in (0, 1)))
    back = torch.zeros_like(total)
    for side, (enters, leaves) in entries.items():
        # Only a side where blood also leaves can send it back.
        if not bool(leaves.sum() > 1e-6 * total) or not bool(enters.sum() > 0):
            continue
        start = enters.nonzero()[:, 0]
        cell = flow.next[2, side, start]
        place = torch.full((3, len(start)), 0.5, dtype=torch.float64, device=cell.device)
        place[2] = 1.0 - side  # on the face
        back += enters[start][_follow(flow, cell, place, -1.0, ~inside)[0].isfinite()].sum()
    return float(back / total) if float(total) > 0 else 0.0
