"""The samples of the coherences ``scanner_tissue`` follows by tissue, as non-uniform transforms.

A sample sees of a cell the amplitude of its tissue, the decay, off-resonance and coils at the cell's
place, and a phase linear in that place. The first three together are fitted by a few of the rows
themselves (``scanner_factor.skeleton``), each a weighted image; the last is the transform.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.nufft_3d import phasor, points_of
from spectramr_io.scanner_tissue_check import Check, accepted
from spectramr_io.scanner_tissue_direct import images_of, summed, worth
from spectramr_io.scanner_tissue_fit import Cells, Rows, Seen, expansion

__all__ = ["add"]

#: Volumes transformed at once, and coherences fitted at once.
_VOLUMES, _TOGETHER = 16, 8192
#: Complex values of one coil, sample and coherence each that are held while they are added up.
_HELD = 1 << 26
#: A coherence is left out of the images that hold less than this of the strongest one.
_WEAK = 1e-5
#: Samples of a readout the fit of ``densities`` evaluates; the weights of the others are interpolated.
_NODES = 13
#: Images a fit of one pose needs above which poses are not fitted together.
_JOINT = 8.0
#: Off-resonance phase from the middle of a readout to its ends that they follow to 2e-7, rad.
_SMOOTH_RAD = 3.0


def add(
    out: Any, got: dict, times: Any, pose: Any, seen: Seen, cells: Cells, step: Any,
    centre: Any, shape: tuple[int, int, int], readouts: Any, members: Sequence[Any] = (),
    densities: Any = None,
) -> float:  # fmt: skip
    """Adds the samples of the coherences ``got`` to ``out`` ``(coil, readout, sample)``, zeros.
    ``times`` ``(readout, sample)`` s, ``step`` the cell in m and ``centre`` its origin, along z, y
    and x. Returns by how much a checked sample may be off over the largest one. With ``members`` each of
    them, places in ``cells``, is an object of its own: ``out`` holds the coils of the first, then
    those of the next; the check is that of all together. With ``densities`` ``(density, cell)`` within
    [-1, 1] instead, ``out`` is ``(density * coil, readout, sample)``, the object with its proton density
    times each of them; the check adds the sizes over all cells and so holds for each."""
    import numpy as np

    readout = got["readout"]
    keep = np.ones(len(readout), bool) if readouts is None else np.asarray(readouts)[readout]
    if not keep.any():
        return 0.0
    coils = len(out) // max(len(members), 1)
    together = min(_TOGETHER, max(1, _HELD // (coils * out.shape[2])))
    # Readouts apart, which see fewer poses each.
    parts = np.array_split(np.flatnonzero(keep), math.ceil(keep.sum() / together))
    images = 0.0 if densities is None else images_of(seen, cells, times)
    direct = densities is not None and worth(cells, images)
    if images > _JOINT and seen.poses is not None and not direct:
        # Poses that see so much of a field share nothing: each is fitted by itself.
        parts = [v for w in parts for v in np.split(w, np.diff(pose[readout[w]]).nonzero()[0] + 1)]
    fov = [step[2 - i] * shape[2 - i] for i in range(3)]
    where = got["k"][:, None, :3] + got["q"][readout, ::4]
    size = np.abs(got["amplitude"]).sum(1) / (1.0 + np.square(where * fov).sum(2).min(1))
    peak, most, off = 0.0, 0, np.zeros(len(times))
    # The part of the largest sample first: the others are fitted until they are small beside it.
    for some in sorted(parts, key=lambda v: -size[v].max()):
        part = {n: got[n][some] for n in ("readout", "k", "tau_s", "past_s", "amplitude")}
        part["q"] = got["q"]
        left, peak, images = _part(
            out,
            part,
            times,
            pose,
            seen,
            cells,
            step,
            centre,
            shape,
            peak,
            members,
            densities,
            direct,
        )
        off[np.unique(part["readout"])] += left  # the parts of one readout add up
        most = max(most, images)
    return accepted(float(off.max()), float(out.abs().amax()), most)


def _part(
    out: Any, got: dict, times: Any, pose: Any, seen: Seen, cells: Cells, step: Any,
    centre: Any, shape: tuple[int, int, int], peak: float, members: Sequence[Any] = (),
    densities: Any = None,
    direct: bool = False,
) -> tuple[float, float, int]:  # fmt: skip
    """``add`` of coherences that are fitted together. Returns by how much a checked sample may be
    off, a sample they reach at least, or ``peak``, and the number of images. ``direct``: summed over
    the cells instead, without a fit."""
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
    # The echoes of a train or a spread across a voxel have kinks in time, which no polynomial follows.
    instants, between = times[here], None
    smooth = densities is not None and not direct and cells.spread is None and (tau == 0).all()
    if smooth and times.shape[1] > 2 * _NODES and _turned(seen, cells, instants) < _SMOOTH_RAD:
        some, between = _interpolation(instants)
        instants = instants[:, some]
    rows = Rows(
        on(got["amplitude"]), on(pose[readout]), on(tau), None if past is None else on(past),
        on(group.reshape(-1)), on(pose[here]), on(tau[at] * (not apart)), on(instants),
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
    if direct:
        got = summed(seen, rows, cells, at - whole, share, place, densities)
        _add_up(out, got, readout, _HELD)
        return 0.0, peak, 0
    # ``share`` holds the phase of the whole turns.
    fitted = (at - whole, share)
    if between is not None:
        fitted = fitted[0][:, :, some], share[:, some]
    check = Check(seen, rows, cells, readout, *fitted, place, peak)
    images, weights, left = expansion(seen, rows, cells, check)
    if between is not None:
        with exact_products(weights):
            weights = torch.einsum("st,rtn->rsn", on(between).to(weights), weights)
    if seen.poses is None:
        images = images * seen.fields(None, cells)[1][0]
    weights = weights * share[..., None]
    if members:
        straight = _straight(at - whole)
        sums = (_Folded if straight and shape[0] == 1 else _Lines)(
            at - whole, shape, centre, weights, readout
        )
        coils = len(out) // len(members)
        for i, own in enumerate(members):
            volume = out.new_zeros((len(images), coils, math.prod(shape)))
            volume[:, :, cells.index[own]] = images[:, :, own]
            mine = sums.samples(volume.unflatten(2, shape))
            _add_up(out[i * coils : (i + 1) * coils], mine, sums.readout, _HELD)
        return left * check.peak, check.peak, len(images)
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
        with exact_products(terms):
            samples[:, mine] += torch.einsum("ncsm,smn->csm", terms, weights[mine][:, :, some])
    _add_up(out, samples, readout, _HELD)
    return left * check.peak, check.peak, len(images)


def _turned(seen: Seen, cells: Cells, times: Any) -> float:
    """The largest off-resonance phase from the middle to the ends of the readouts ``times``, rad."""
    hz = float(seen.b0.abs().max() + cells.ppm_hz.abs().max())
    return math.pi * hz * float((times[:, -1] - times[:, 0]).max())


def _interpolation(times: Any) -> tuple[Any, Any]:
    """``(nodes, matrix (sample, node))``: :data:`_NODES` samples near the Chebyshev points of the
    readouts ``times`` ``(row, sample)``, which share their spacing, and the polynomial through them."""
    import numpy as np

    count = times.shape[1]
    want = 0.5 * (count - 1) * (1.0 - np.cos(math.pi * np.arange(_NODES) / (_NODES - 1)))
    want[_NODES // 2] = count // 2  # the centre of k-space, where the largest sample lies
    nodes = np.unique(np.rint(want).astype(np.int64))
    t = times[0] - times[0, 0]
    t = t / t[-1]
    gap = t[nodes][:, None] - t[nodes][None]
    np.fill_diagonal(gap, 1.0)
    away = t[:, None, None] - t[nodes][None, None]
    away = np.broadcast_to(away, (count, len(nodes), len(nodes))).copy()
    away[:, np.arange(len(nodes)), np.arange(len(nodes))] = 1.0
    return nodes, (away / gap[None]).prod(2)


def _straight(k: Any) -> bool:
    """Whether every line of ``k`` ``(3, lines, nx)`` is one along x, and all have the same ``k`` there."""
    import torch

    off = torch.stack([(k[:2] - k[:2, :, :1]).abs().amax(), (k[2] - k[2, :1]).abs().amax()])
    return float(off.amax()) <= 1e-7


class _Lines:
    """The samples of the coherences of several objects that share their images' weights
    ``(coherence, sample, image)``, at ``k`` ``(3, coherence, sample)`` in cycles per cell."""

    def __init__(self, k: Any, shape: Any, centre: Any, weights: Any, readout: Any) -> None:
        self.readout, self._points = readout, points_of(k, shape, centre)
        self._weights = weights.permute(2, 0, 1).flatten(1).contiguous()

    def samples(self, volumes: Any) -> Any:
        """``(coil, coherence, sample)`` of ``volumes`` ``(image, coil, L, h, w)``."""
        first, *more = (
            self._points.forward(v) * w for v, w in zip(volumes, self._weights, strict=True)
        )
        for term in more:
            first += term
        return first.unflatten(1, (len(self.readout), -1))


class _Folded:
    """``_Lines`` of one layer in straight lines. There a coherence is known by its readout and its line in
    ky: kz is a phase. Those of one readout on one line, hundreds in a balanced scan, share the transform,
    so their weights are added first."""

    def __init__(self, k: Any, shape: Any, centre: Any, weights: Any, readout: Any) -> None:
        import torch

        lines = (k[1, :, 0] * 1e7).round() * 1e-7
        weights = weights * phasor(k[0, :, 0], 1, centre[0])[:, :, None]
        row = torch.as_tensor(readout, device=k.device).double()
        pair, of = torch.unique(torch.stack([row, lines]), dim=1, return_inverse=True)
        # A product, as ``index_add_`` has no fixed order on a GPU.
        member = torch.zeros((pair.shape[1], len(of)), dtype=weights.dtype, device=k.device)
        member[of, torch.arange(len(of), device=k.device)] = 1.0
        with exact_products(weights):
            total = (member @ weights.flatten(1)).unflatten(1, weights.shape[1:])
        self._weights = total.permute(2, 0, 1).contiguous()
        self._ey, self._ex = (
            phasor(v, n, c)
            for v, n, c in zip((pair[1], k[2, 0]), shape[1:], centre[1:], strict=True)
        )
        self.readout = pair[0].long().cpu().numpy()

    def samples(self, volumes: Any) -> Any:
        """``(coil, line, sample)`` of ``volumes`` ``(image, coil, 1, h, w)``."""
        with exact_products(volumes):
            lines = self._ey @ (volumes[:, :, 0] @ self._ex.T)
        return (lines * self._weights[:, None]).sum(0)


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
