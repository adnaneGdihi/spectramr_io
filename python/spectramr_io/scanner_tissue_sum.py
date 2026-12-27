"""The samples of the coherences ``scanner_tissue`` follows by tissue, as non-uniform transforms.

A sample sees of a cell the amplitude of its tissue, the decay, off-resonance and coils at the cell's
place, and a phase linear in that place. The first three together are fitted by a few of the rows
themselves (``scanner_factor.skeleton``), each a weighted image; the last is the transform.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.nufft_3d import points_of
from spectramr_io.scanner_tissue_check import Check, accepted
from spectramr_io.scanner_tissue_fit import Cells, Rows, Seen, expansion

__all__ = ["add"]

#: Volumes transformed at once, and coherences fitted at once.
_VOLUMES, _TOGETHER = 16, 8192
#: Complex values of one coil, sample and coherence each that are held while they are added up.
_HELD = 1 << 26
#: A coherence is left out of the images that hold less than this of the strongest one.
_WEAK = 1e-5


def add(
    out: Any, got: dict, times: Any, pose: Any, seen: Seen, cells: Cells, step: Any,
    centre: Any, shape: tuple[int, int, int], readouts: Any, densities: Any = None,
) -> float:  # fmt: skip
    """Adds the samples of the coherences ``got`` to ``out`` ``(coil, readout, sample)``, zeros.
    ``times`` ``(readout, sample)`` s, ``step`` the cell in m and ``centre`` its origin, along z, y
    and x. ``densities`` ``(density, cell)`` within [-1, 1]: ``out`` is ``(density * coil, readout, sample)``,
    the object with its proton density times each of them. Returns by how much a checked sample may
    be off over the largest one, which adds the sizes over all cells and so holds for each."""
    import numpy as np

    readout = got["readout"]
    keep = np.ones(len(readout), bool) if readouts is None else np.asarray(readouts)[readout]
    if not keep.any():
        return 0.0
    together = min(_TOGETHER, max(1, _HELD // (len(out) * out.shape[2])))
    # Readouts apart, which see fewer poses each.
    parts = np.array_split(np.flatnonzero(keep), math.ceil(keep.sum() / together))
    fov = [step[2 - i] * shape[2 - i] for i in range(3)]
    where = got["k"][:, None, :3] + got["q"][readout, ::4]
    size = np.abs(got["amplitude"]).sum(1) / (1.0 + np.square(where * fov).sum(2).min(1))
    peak, most, off = 0.0, 0, np.zeros(len(times))
    # The part of the largest sample first: the others are fitted until they are small beside it.
    for some in sorted(parts, key=lambda v: -size[v].max()):
        part = {n: got[n][some] for n in ("readout", "k", "tau_s", "past_s", "amplitude")}
        part["q"] = got["q"]
        left, peak, images = _part(
            out, part, times, pose, seen, cells, step, centre, shape, peak, densities
        )
        off[np.unique(part["readout"])] += left  # the parts of one readout add up
        most = max(most, images)
    return accepted(float(off.max()), float(out.abs().amax()), most)


def _part(
    out: Any, got: dict, times: Any, pose: Any, seen: Seen, cells: Cells, step: Any,
    centre: Any, shape: tuple[int, int, int], peak: float, densities: Any,
) -> tuple[float, float, int]:  # fmt: skip
    """``add`` of coherences that are fitted together. Returns by how much a checked sample may be
    off, a sample they reach at least, or ``peak``, and the number of images."""
    import numpy as np
    import torch

    device = out.device
    on = lambda v: torch.as_tensor(v, device=device)  # noqa: E731
    readout, k, tau = got["readout"], on(got["k"]), got["tau_s"]
    window = np.rint(times * 1e12)
    if (window == window[0]).all():
        window = np.zeros(len(window), int)
    else:
        window = np.unique(window, axis=0, return_inverse=True)[1]
    # Dephasing and off-resonance part unless a sample depends on their sum.
    apart = cells.t2_prime_s is None and cells.spread is None
    past = got["past_s"] if seen.poses is not None and got["past_s"].any() else None
    key = np.stack(
        [pose[readout], np.rint(tau * 1e12) * (not apart), window.reshape(-1)[readout]], 1
    )
    _, at, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
    here = readout[at]
    rows = Rows(
        on(got["amplitude"]), on(pose[readout]), on(tau), None if past is None else on(past),
        on(group.reshape(-1)), on(pose[here]), on(tau[at] * (not apart)), on(times[here]),
    )  # fmt: skip

    q = on(got["q"])[on(readout)]
    turns = k[:, None, 3]
    if seen.poses is None:
        where = k[:, None, :3] + q
    else:
        rot, shift = (v[on(pose[readout])] for v in seen.poses)
        where = k[:, None, :3] + q @ rot  # R^T q
        turns = turns + (q @ (shift[:, :, None] * 1e-3))[..., 0]
    # What a cell returns, as in the sequence engine: cells turn with the object, so in its frame.
    cell = k.new_tensor(step[1:])  # in double precision: the last sample lies on the edge
    inside = ((where[..., [1, 0]] * cell).abs() <= 0.5 * (1.0 + 1e-9)).all(-1)
    size = torch.sinc(where[..., 2] * step[0]) * inside
    # A spoiler may turn many times across a cell; whole turns are one phase for all of them.
    at = torch.stack([where[..., 2 - i] * step[i] for i in range(3)])
    whole = torch.where(at.abs() > 1.0, at.round(), 0.0)
    turns = turns - sum(whole[i] * centre[i] for i in range(3))
    angle = -2.0 * math.pi * (turns - turns.round())
    share = torch.polar(size.abs(), angle + math.pi * (size < 0)).to(torch.complex64)
    origin = at.new_tensor(centre)[:, None]
    place = torch.stack(torch.unravel_index(cells.index, shape)).double() - origin
    # ``share`` holds the phase of the whole turns.
    check = Check(seen, rows, cells, readout, at - whole, share, place, peak)
    images, weights, left = expansion(seen, rows, cells, check)
    if seen.poses is None:
        images = images * seen.fields(None, cells)[1][0]
    weights = weights * share[..., None]
    points = points_of(at - whole, shape, centre)
    many = torch.arange(len(images), device=device).split(max(1, _VOLUMES // len(out)))
    size = torch.stack([weights[:, :, some].abs().square().sum(-1).amax(1) for some in many])
    seen_by = (size > _WEAK**2 * size.sum(0).amax()).cpu()
    samples = out.new_zeros((len(out), *share.shape))
    for some, strong in zip(many, seen_by, strict=True):
        mine = strong.nonzero().flatten().to(device)
        if not len(mine):
            continue
        volume = out.new_zeros((len(some), len(out), math.prod(shape)))
        held = images[some]
        if densities is not None:
            held = (held[:, None] * densities[:, None]).flatten(1, 2)
        volume[:, :, cells.index] = held
        terms = points.lines(mine).forward(volume.flatten(0, 1).unflatten(1, shape))
        terms = terms.unflatten(1, (len(mine), -1)).unflatten(0, (len(some), -1))
        samples[:, mine] += torch.einsum("ncsm,smn->csm", terms, weights[mine][:, :, some])
    _add_up(out, samples, readout, _HELD)
    return left * check.peak, check.peak, len(images)


def _add_up(out: Any, samples: Any, readout: Any, held: int) -> None:
    """Adds the ``samples`` ``(coil, coherence, sample)`` of every ``readout`` ``(coherence,)``, sorted,
    to its row of ``out``, with no more than ``held`` values, or one per readout, side by side at a
    time: ``index_add_`` has no fixed order on a GPU."""
    import numpy as np
    import torch

    on = lambda v: torch.as_tensor(v, device=out.device)  # noqa: E731
    used, row = np.unique(readout, return_inverse=True)
    slot = np.arange(len(readout)) - np.searchsorted(readout, readout)
    deep = max(1, held // (len(out) * len(used) * out.shape[2]))
    for first in range(0, int(slot.max()) + 1, deep):
        some = np.flatnonzero((slot >= first) & (slot < first + deep))
        wide = int(slot[some].max()) + 1 - first
        apart = out.new_zeros((len(out), len(used), wide, out.shape[2]))
        apart[:, on(row[some]), on(slot[some] - first)] = samples[:, on(some)]
        out[:, on(used)] += apart.sum(2)
        del apart  # before the next block is made
