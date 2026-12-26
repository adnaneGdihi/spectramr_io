"""The samples of the coherences ``scanner_tissue`` follows by tissue, as non-uniform transforms.

A sample sees of a cell the amplitude of its tissue, the decay, off-resonance and coils at the cell's
place, and a phase linear in that place. The first three together are fitted by a few of the rows
themselves (``scanner_factor.skeleton``), each a weighted image; the last is the transform.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.nufft_3d import points_of
from spectramr_io.scanner_tissue_check import Check
from spectramr_io.scanner_tissue_fit import Cells, Rows, Seen, expansion

__all__ = ["add"]

#: Volumes transformed at once, and coherences fitted at once.
_VOLUMES, _TOGETHER = 16, 8192
#: A coherence is left out of the images that hold less than this of the strongest one.
_WEAK = 1e-5


def add(
    out: Any, got: dict, times: Any, pose: Any, seen: Seen, cells: Cells, step: Any,
    centre: Any, shape: tuple[int, int, int], readouts: Any, peak: float = 0.0,
) -> tuple[float, float]:  # fmt: skip
    """Adds the samples of the coherences ``got`` to ``out`` ``(coil, readout, sample)``. ``times``
    ``(readout, sample)`` s, ``step`` the cell in m and ``centre`` its origin, along z, y and x.
    Returns by how much a checked sample may be off over the largest one, and a sample they reach
    at least, or ``peak``."""
    import numpy as np
    import torch

    device, readout = out.device, got["readout"]
    keep = np.ones(len(readout), bool) if readouts is None else np.asarray(readouts)[readout]
    if keep.sum() > _TOGETHER:  # readouts apart, which see fewer poses each
        fov = [step[2 - i] * shape[2 - i] for i in range(3)]
        parts = np.array_split(np.flatnonzero(keep), math.ceil(keep.sum() / _TOGETHER))
        where = got["k"][:, None, :3] + got["q"][got["readout"], ::4]
        size = np.abs(got["amplitude"]).sum(1) / (1.0 + np.square(where * fov).sum(2).min(1))
        left = 0.0
        # The part of the largest sample first: the others are measured against it.
        for some in sorted(parts, key=lambda v: -size[v].max()):
            part = {n: got[n][some] for n in ("readout", "k", "tau_s", "past_s", "amplitude")}
            part["q"] = got["q"]
            off, peak = add(out, part, times, pose, seen, cells, step, centre, shape, None, peak)
            left = max(left, off)
        return left, peak
    if not keep.any():
        return 0.0, peak
    on = lambda v: torch.as_tensor(v, device=device)  # noqa: E731
    readout, k, tau = readout[keep], on(got["k"][keep]), got["tau_s"][keep]
    window = np.rint(times * 1e12)
    if (window == window[0]).all():
        window = np.zeros(len(window), int)
    else:
        window = np.unique(window, axis=0, return_inverse=True)[1]
    # Dephasing and off-resonance part unless a sample depends on their sum.
    apart = cells.t2_prime_s is None and cells.spread is None
    past = got["past_s"][keep] if seen.poses is not None and got["past_s"].any() else None
    key = np.stack(
        [pose[readout], np.rint(tau * 1e12) * (not apart), window.reshape(-1)[readout]], 1
    )
    _, at, group = np.unique(key, axis=0, return_index=True, return_inverse=True)
    here = readout[at]
    rows = Rows(
        on(got["amplitude"][keep]), on(pose[readout]), on(tau), None if past is None else on(past),
        on(group.reshape(-1)), on(pose[here]), on(tau[at] * (not apart)), on(times[here]),
    )  # fmt: skip

    q, line = on(got["q"])[on(readout)], on(readout)
    turns = k[:, None, 3]
    if seen.poses is None:
        where = played = k[:, None, :3] + q
    else:
        rot, shift = (v[on(pose[readout])] for v in seen.poses)
        where = k[:, None, :3] + q @ rot  # R^T q
        played = where @ rot.mT
        turns = turns + (q @ (shift[:, :, None] * 1e-3))[..., 0]
    # What a cell of finite size returns at the k its scanner plays, as in the sequence engine.
    cell = k.new_tensor(step[1:])  # in double precision: the last sample lies on the edge
    inside = ((played[..., [1, 0]] * cell).abs() <= 0.5 * (1.0 + 1e-9)).all(-1)
    size = torch.sinc(played[..., 2] * step[0]) * inside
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
        volume[:, :, cells.index] = images[some]
        terms = points.lines(mine).forward(volume.flatten(0, 1).unflatten(1, shape))
        terms = terms.unflatten(1, (len(mine), -1)).unflatten(0, (len(some), -1))
        samples[:, mine] += torch.einsum("ncsm,smn->csm", terms, weights[mine][:, :, some])
    # The coherences of a readout side by side: ``index_add_`` has no fixed order on a GPU.
    first = np.searchsorted(readout, readout)
    slot = np.arange(len(readout)) - first
    apart = out.new_zeros((len(out), out.shape[1], int(slot.max()) + 1, out.shape[2]))
    apart[:, line, on(slot)] = samples
    out += apart.sum(2)
    return left, check.peak
