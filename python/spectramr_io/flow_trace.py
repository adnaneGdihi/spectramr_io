r"""Blood followed cell by cell through the flow of a net of vessels. SIMULATED.

Inside a cell each component of the velocity is linear between its two faces, so a streamline and the
time it takes have a closed form (Pollock, Ground Water 26:743, 1988, doi:10.1111/j.1745-6584.1988.tb00425.x):
``x(t)`` along an axis is exponential in ``t``, and the blood leaves by the face it reaches first. The time is
that of a flow whose reference axis moves at 1, so it is the way of that axis in mm: what
``volume_flow.VolumeFlow`` holds.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from spectramr_io import _native

if TYPE_CHECKING:
    from spectramr_io.vessel_net import NetFlow

__all__ = ["comes_back", "way"]

#: The op's row in ``coverage.TENSOR_OPS``; the kernel is ``kernels/streamline.rs``.
FOLLOW = "scanner_twin:streamlines"
#: In place of a neighbour, as in the kernel: the streamlines are done behind this face.
_OUT = -2


def follow_cpu(
    rate: Any, next_: Any, cell: Any, place: Any, *, most: int, threads: int | None = None
) -> Any:
    """The way of the streamlines from ``place`` ``(axis, m)`` in ``cell`` ``(m,)`` over at most ``most`` cells.
    ``rate`` and ``next_`` are ``(cell, axis, side)``."""
    import torch

    flat = [t.contiguous().view(-1).numpy() for t in (rate, next_, cell, place)]
    return torch.from_numpy(_native.follow_streamlines(*flat, most, threads))


def follow_cuda(
    rate: Any, next_: Any, cell: Any, place: Any, *, frame: tuple[int, int], most: int, threads: None = None
) -> Any:  # fmt: skip
    """As :func:`follow_cpu`, one thread of the device to a streamline."""
    from spectramr_io import gpu

    gpu.init()
    out = place.new_empty(cell.shape)
    on = [t.contiguous() for t in (rate, next_, cell, place)]
    _native.gpu_follow_streamlines(frame, on, most, out)
    return out


def _follow(flow: NetFlow, cell: Any, place: Any, sign: float, inside: Any) -> Any:
    """Streamlines from ``place`` ``(3, m)`` (0 to 1 across each axis) in ``cell``, with the flow (``sign`` 1)
    or against it, while they are in the cells ``inside``: what the axis moves until each leaves them ``(m,)``,
    infinite where it ends or comes to rest inside, or turns there for ever."""
    from spectramr_io import dispatch

    size = flow.speed.new_tensor(flow.size_mm)[:, None, None]
    # Rates across a cell: 1 / mm of the axis.
    rate = sign * flow.speed / size
    on = flow.next.masked_fill((flow.next >= 0) & ~inside[flow.next], _OUT)
    at = flow.cells.at
    most = 8 * int(at.amax() - at.amin() + 1) + 3999
    return dispatch.op(FOLLOW, rate.permute(2, 0, 1), on.permute(2, 0, 1), cell, place, most=most)


def way(flow: NetFlow, cells: Any, inside: Any, *, onward: bool) -> Any:
    """``(2, n)``: the way of the blood in ``cells`` since it came into the cells ``inside`` (bool, one per
    cell of the net), or with ``onward`` until it leaves them, to the two ends of each cell. Infinite: blood
    of a vessel that begins, or ends, inside."""
    import torch

    dwell = flow.dwell[cells]
    moving = dwell.isfinite()
    centre = torch.full((3, len(cells)), 0.5, dtype=torch.float64, device=cells.device)
    sign = 1.0 if onward else -1.0
    total = _follow(flow, cells, centre, sign, inside)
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
        back += enters[start][_follow(flow, cell, place, -1.0, ~inside).isfinite()].sum()
    return float(back / total) if float(total) > 0 else 0.0
