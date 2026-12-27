"""How far the expansion of ``scanner_tissue_fit`` may put a sample off, over the largest sample.

Some samples of some readouts, those next to an echo among them, are evaluated without the
expansion, in every occupied cell: what all coherences put off in a cell is added by phase, and the
cells are added by size. That bounds the error of those samples, and no cell is unseen: a few cells
of an unusual field show as they are.
Then every readout is evaluated in the worst cells and in random ones, which stand for the others.
"""

from __future__ import annotations

import math
from typing import Any

from spectramr_io.dispatch import exact_products

__all__ = ["Check", "accepted", "echoes", "refuse"]

#: The most the fit may put a checked sample off, over the largest sample.
CHECKED = 1e-3

#: Values computed for the readouts, how many of them at most, and values held at once.
_BUDGET, _READOUTS, _CHUNK = 1 << 22, 8, 1 << 23
#: Random cells, and samples between the ends of a readout, of the check of every readout.
_CELLS, _INSTANTS = 192, 2
#: Coherences and cells handed back to be fitted on.
_WORST = 64
#: Samples at an echo that are fitted and checked.
_ECHOES = 12


def refuse(what: str) -> ValueError:
    return ValueError(f"play by tissue: {what}; use method='cells'")


def accepted(off: float, largest: float, images: int) -> float:
    """``off``, what so many ``images`` may put a checked sample off, over the ``largest``, or a refusal."""
    left = off / max(largest, 1e-30)
    if left <= CHECKED:
        return left
    raise refuse(
        f"{images} images do not span what the readouts see of the field, decay and motion of "
        f"this object: a sample may be off by {left:.1e} of the largest, more than {CHECKED:.0e}"
    )


def echoes(rows: Any, cells: Any, weight: Any) -> Any:
    """The samples on either side of an instant at which a coherence is in phase again,
    ``tau + t = 0``, and up to two and a half of the shortest decays away, those of the largest
    ``weight`` ``(coherence,)`` first. The decay has a kink there with T2', and its lobes with a
    spread across a voxel, however short; without either no sample stands out."""
    import torch

    if cells.t2_prime_s is None and cells.spread is None:
        return torch.zeros(0, dtype=torch.long, device=weight.device)
    since = rows.tau[:, None] + rows.t[rows.group]
    nx = since.shape[1]
    # The last sample before the instant and the next one, for a readout that holds it.
    before = (since <= 0).sum(1) - 1
    held = (before >= 0) & (since[:, -1] >= 0)
    each = (weight * held).double()
    fast = [] if cells.spread is None else [cells.spread.abs().amax()]
    fast += [] if cells.t2_prime_s is None else [1.0 / cells.t2_prime_s.amin()]
    dwell = rows.t[0, -1] - rows.t[0, 0] if nx > 1 else rows.t[0, 0]
    step = (0.5 * (nx - 1) / (torch.stack(fast).amax() * dwell)).nan_to_num(1.0)
    step = step.clamp(1, nx).round().long()
    away = torch.tensor([*range(-5, 1), *range(6)], device=weight.device) * step
    away[6:] += 1
    beside = (before + away[:, None]).clamp(0, nx - 1)
    best = (each @ torch.nn.functional.one_hot(beside, nx).sum(0).double()).topk(min(_ECHOES, nx))
    return best.indices[best.values > 0]


class Check:
    """``line`` ``(coherence,)`` numpy, the readout of each; ``at`` ``(3, coherence, sample)`` its
    place in cycles per cell along z, y and x, ``share`` ``(coherence, sample)`` what a sample takes
    of it, and ``place`` ``(3, cell)`` the cells from the origin of ``at``. ``peak`` is a sample
    already known to be reached."""

    def __init__(
        self, seen: Any, rows: Any, cells: Any, line: Any, at: Any, share: Any, place: Any,
        peak: float,
    ) -> None:  # fmt: skip
        import numpy as np
        import torch

        self.seen, self.rows, self.cells, self.share = seen, rows, cells, share
        device, g = share.device, torch.Generator().manual_seed(2)
        nx, count, whole = share.shape[1], share.shape[0], len(cells.pd)
        size = rows.amp.abs().square().sum(1).sqrt()
        seen_of = size * share.abs().amax(1)
        # The coherence that gives the largest sample, near k = 0, and where.
        wide = place.amax(1) - place.amin(1) + 1.0
        off = (at * wide[:, None, None]).norm(dim=0)
        top = (size[:, None] * share.abs() / (1.0 + off.square())).flatten().argmax()
        late = rows.tau.abs().argmax()
        top, late, strength = int(top), int(late), seen_of.double().cpu().numpy()
        near, centre = divmod(top, nx)
        drawn = torch.randperm(count, generator=g)[:_READOUTS].tolist()
        asked = dict.fromkeys(line[i] for i in (near, late, 0, count - 1, *drawn))
        budget, held, scale = max(_BUDGET // (3 * whole), 32), [], []
        for readout in list(asked)[:_READOUTS]:
            mine = (line == readout).nonzero()[0]
            mine = mine[strength[mine].argsort()[::-1]]
            # The strongest coherences, and as much for the others by their amplitude.
            some = mine[: budget if held else max(1, budget // 2)]
            if not len(some) or (held and len(some) < len(mine)):
                break
            held.append(torch.from_numpy(some.copy()))
            scale.append(float(strength[mine].sum() / max(strength[some].sum(), 1e-30)))
            budget -= len(some)
        self.some = torch.cat(held).to(device)
        # (readout, coherence): which are added up.
        self.of_readout = torch.block_diag(
            *(torch.full((1, len(v)), s) for v, s in zip(held, scale, strict=True))
        ).to(share)
        ends, echo = torch.tensor([0, nx - 1, centre], device=device), echoes(rows, cells, seen_of)
        self.times = torch.cat([ends[2:], ends[:2], echo[echo != centre]])
        between = torch.randint(nx, (_INSTANTS,), generator=g).to(device)
        self.instants = torch.cat([ends[:2], echo, between])
        self.others = torch.randperm(whole, generator=g)[:_CELLS].to(device)
        self.line = np.unique(line, return_inverse=True)[1]
        self.coils = None if seen.poses is not None else seen.fields(None, cells)[1][0].abs()
        self.at, self.place = at.float(), place.float()
        self.peak = max(
            peak,
            self._sample(self.some[: len(held[0])], self.times[[0, *range(3, len(self.times))]]),
        )

    def _true(self, some: Any, times: Any, cells: Any) -> Any:
        """``(coherence, sample, coil or 1, cell)``."""
        rows = self.rows
        start = rows.start(self.seen, some, cells)
        return rows.factor(self.seen, rows.group[some], times, cells) * start[:, None, None]

    def _wave(self, some: Any, times: Any, place: Any) -> Any:
        """``(coherence, sample, cell)``: what a sample takes of a coherence, with its phase."""
        import torch

        with exact_products(place):
            turns = torch.einsum("ars,ax->rsx", self.at[:, some][:, :, times], place)
        angle = -2.0 * math.pi * (turns - turns.round())
        return torch.polar(torch.ones_like(angle), angle) * self.share[some][:, times][..., None]

    def _parts(self, some: Any, times: Any, coils: int, cells: int) -> Any:
        return some.split(max(1, _CHUNK // (len(times) * coils * cells)))

    def _wide(self) -> int:
        return 1 if self.seen.poses is None else len(self.seen.coils)

    def _sample(self, some: Any, times: Any) -> float:
        """The largest of the coils' samples at ``times`` in one readout."""
        import torch

        total = 0.0
        for part in self._parts(some, times, self._wide(), len(self.cells.pd)):
            true, wave = self._true(part, times, self.cells), self._wave(part, times, self.place)
            with exact_products(wave):
                total = total + torch.einsum("rscx,rsx->scx", true, wave)
        if self.coils is not None:
            total = total * self.seen.fields(None, self.cells)[1][0]
        return float(total.sum(2).abs().amax())

    def of(self, weights: Any, images: Any) -> tuple[float, Any, Any]:
        """``(bound, cells, coherences)``: of the ``weights`` ``(coherence, sample, n)`` and
        ``images`` ``(n, coil or 1, cell)``, and where they are worst."""
        import numpy as np
        import torch

        size = self._readouts(
            self.some, self.times, self.cells, self.place, self.of_readout, weights, images
        )
        with exact_products(size):
            bound = (size.sum(3) if self.coils is None else size[:, :, 0] @ self.coils.mT).amax()
        by_cell = size.amax(2).sum((0, 1))
        worst = by_cell.topk(min(_WORST, len(by_cell))).indices
        # What the random cells hold stands for all: ``share`` is how many each stands for.
        at = torch.cat([worst, self.others])
        share = by_cell.new_ones(len(at))
        share[len(worst) :] = len(by_cell) / len(self.others)
        coils = 1.0 if self.coils is None else self.coils[:, at]
        rows, off = [], by_cell.new_zeros(int(self.line.max()) + 1)
        every = torch.arange(len(weights), device=at.device)
        images, cells, first = images[..., at], self.cells.take(at), 0
        for part in self._parts(every, self.instants, images.shape[1], len(at)):
            mine = self.line[first : first + len(part)]
            first += len(part)
            readouts = np.unique(mine)
            adds = torch.from_numpy(mine == readouts[:, None]).to(images)
            place = self.place[:, at]
            size = self._readouts(part, self.instants, cells, place, adds, weights, images, rows)
            # A readout may go on in the next part.
            to = torch.from_numpy(readouts).to(at.device)
            off[to] += (size * coils * share).sum(3).amax((1, 2))
        low = torch.cat(rows).topk(min(_WORST, len(weights))).indices
        return float(torch.maximum(bound, off.amax())) / max(self.peak, 1e-30), worst, low

    def _readouts(
        self, some: Any, times: Any, cells: Any, place: Any, adds: Any, weights: Any, images: Any,
        each: list[Any] | None = None,
    ) -> Any:  # fmt: skip
        """``(readout, sample, coil or 1, cell)``: how much the coherences ``some`` together are off
        in ``cells`` at ``place``. ``adds`` ``(readout, coherence)`` says which are added up. ``each``
        takes what every coherence is off by itself."""
        total, first = 0.0, 0
        for part in self._parts(some, times, images.shape[1], images.shape[2]):
            miss = self._miss(part, times, cells, weights, images)
            if each is not None:
                each.append(miss.abs().sum(3).amax((1, 2)))
            miss = miss * self._wave(part, times, place)[:, :, None]
            now = adds[:, first : first + len(part)]
            with exact_products(miss):
                total = total + (now @ miss.flatten(1)).unflatten(1, miss.shape[1:])
            first += len(part)
        return total.abs()

    def _miss(self, some: Any, times: Any, cells: Any, weights: Any, images: Any) -> Any:
        import torch

        with exact_products(images):
            fit = torch.einsum("rsn,ncx->rscx", weights[some][:, times], images)
        return self._true(some, times, cells) - fit
