"""What the readouts see of the cells of a play by tissue, as a few weighted images.

A sample sees of a cell the amplitude of its tissue, the decay, off-resonance and coils at the cell's
place, and a phase linear in that place. The first three together are fitted by a few of the rows
themselves (``scanner_factor.skeleton``) on some of the cells, and the fit is checked on all of them
(``scanner_tissue_check``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from spectramr_io import scanner_errors
from spectramr_io.dispatch import exact_products
from spectramr_io.scanner_factor import skeleton
from spectramr_io.scanner_tissue_check import echoes

__all__ = ["Cells", "Rows", "Seen", "expansion"]

#: What the expansion may put a checked sample off, over the largest, without being fitted again.
AIM = 5e-4
#: Coherences and cells it is fitted on, tried one after the other with the worst of the ones before,
#: and the relative error it may leave on them, which adds up where the cells of a readout cancel.
_SIZES = (*((256, 256, 3e-5),) * 2, *((256, 256, 1e-5),) * 2, *((512, 1024, 3e-6),) * 2,
          *((1024, 2048, 3e-6),) * 2)  # fmt: skip
#: Samples of a readout fitted, and cells spread over the range of a map.
_SAMPLES, _COVER = 12, 24
#: Combinations of the cells the rows are chosen by, of which at most three eighths are.
_SKETCHES = (128, 384, 1024)
#: Values fitted at once, and poses the fields are kept for.
_CHUNK, _KEPT_POSES = 1 << 25, 8


@dataclass(frozen=True)
class Cells:
    """Occupied cells: their place at rest (mm), the maps their signal follows from, their tissue."""

    where: Any
    pd: Any
    t2_s: Any
    ppm_hz: Any
    t2_prime_s: Any
    spread: Any
    kind: Any
    index: Any

    def take(self, at: Any) -> Cells:
        values = (getattr(self, name) for name in self.__dataclass_fields__)
        return Cells(*(None if v is None else v[..., at] for v in values))


class Seen:
    """The off-resonance and coils the cells see in each pose, and what follows from them."""

    def __init__(self, coils: Any, b0: Any, poses: tuple[Any, Any] | None, grid: tuple) -> None:
        import torch

        self.coils, self.b0, self.poses, self.grid = coils, b0, poses, grid
        parts = torch.view_as_real(coils.resolve_conj()).movedim(-1, 1).flatten(0, 1)
        self.kept: dict[Any, tuple[Cells, Any]] = {}
        self.volumes = None if poses is None else torch.cat([b0[None], parts])

    def fields(self, pose: Any, cells: Cells, coils: bool = True) -> tuple[Any, Any]:
        """Off-resonance ``(pose or 1, cell)`` Hz and coils ``(pose or 1, coil, cell)`` complex64."""
        import torch

        if self.poses is None:
            seen = self.coils.flatten(1)[:, cells.index][None] if coils else None
            return self.b0.flatten()[cells.index][None].double(), seen
        rot, shift = self.poses
        volumes = self.volumes if coils else self.volumes[:1]
        if len(rot) <= _KEPT_POSES:  # asked for again and again, so kept for every pose
            kept = self.kept.get((id(cells), coils))
            if kept is None:
                where = rot @ cells.where + shift[:, :, None]
                kept = cells, scanner_errors.field_at(volumes, where, self.grid)
                self.kept[id(cells), coils] = kept
            pick, out = pose, kept[1]
        else:
            used, pick = torch.unique(pose, return_inverse=True)
            where = rot[used] @ cells.where + shift[used][:, :, None]
            out = scanner_errors.field_at(volumes, where, self.grid)
        parts = out[:, 1:].unflatten(1, (-1, 2)).movedim(2, -1).contiguous() if coils else None
        return out[pick, 0].double(), torch.view_as_complex(parts)[pick] if coils else None

    def reach(self, cells: Cells) -> list[float]:
        """The largest ``|x|, |y|, |z|`` of a cell at rest (m), and by how much the off-resonance of
        one differs between the poses (Hz)."""
        import torch

        out = cells.where.abs().amax(1) * 1e-3
        change = out.new_zeros(1)
        if self.poses is not None:
            few = cells.take(slice(None, None, max(1, len(cells.pd) // 256)))
            hz, _ = self.fields(
                torch.arange(len(self.poses[0]), device=out.device), few, coils=False
            )
            change = (hz.amax(0) - hz.amin(0)).amax()[None]
        return torch.cat([out, change]).tolist()

    def before(self, pose: Any, tau: Any, past: Any, cells: Cells) -> Any:
        """``(row, cell)``: the phase at the pulse of a coherence dephased for ``tau``, of which
        ``past`` ``(row, pose)`` in every pose of the object."""
        hz, _ = self.fields(pose, cells, coils=False)
        turns = (hz + cells.ppm_hz) * tau[:, None]
        if past is not None:
            earlier = past.abs().amax(0).nonzero().flatten()
            if len(earlier):
                then, _ = self.fields(earlier, cells, coils=False)
                turns = turns + past[:, earlier] @ then - past.sum(1)[:, None] * hz
        return _turned(turns)

    def since(self, pose: Any, tau: Any, t: Any, cells: Cells) -> tuple[Any, Any]:
        """``(row, cell)``, what the time ``t`` since the pulse makes of the cells, and their coils."""
        import torch

        hz, coils = self.fields(pose, cells)
        t = t[:, None]
        rate, total = t / cells.t2_s, tau[:, None] + t
        if cells.t2_prime_s is not None:
            rate = rate + total.abs() / cells.t2_prime_s
        size = torch.exp(-rate).float() * cells.pd
        if cells.spread is not None:
            size = size * torch.sinc(cells.spread[:, None] * total).prod(0).float()
        return size * _turned((hz + cells.ppm_hz) * t), coils


def _turned(turns: Any) -> Any:
    """``exp(-2 pi i turns)`` as complex64."""
    import torch

    angle = (-2.0 * math.pi * (turns - turns.round())).float()
    return torch.polar(torch.ones_like(angle), angle)


@dataclass(frozen=True)
class Rows:
    """Every coherence a readout sees: its amplitude ``(coherence, tissue)``, pose, dephasing and
    its share in every pose at the pulse, and the ``group`` it is in. Those of one group see the
    same after the pulse: per group the pose, the dephasing (0 where it does not matter) and the
    times ``(group, sample)`` since the pulse."""

    amp: Any
    pose: Any
    tau: Any
    past: Any
    group: Any
    at_pose: Any
    at_tau: Any
    t: Any

    def start(self, seen: Seen, some: Any, cells: Cells) -> Any:
        """``(some, cell)`` at the pulse."""
        past = None if self.past is None else self.past[some]
        return self.amp[some][:, cells.kind] * seen.before(
            self.pose[some], self.tau[some], past, cells
        )

    def image(self, seen: Seen, some: Any, at: Any, cells: Cells, fitted: bool = False) -> Any:
        """``(some, coil, cell)``: what the samples ``at`` see, one of every coherence of ``some``.
        ``fitted``: with the coils as in ``factor``."""
        g = self.group[some]
        out, coils = seen.since(self.at_pose[g], self.at_tau[g], self.t[g, at], cells)
        out = (out * self.start(seen, some, cells))[:, None]
        return out if fitted and seen.poses is None else out * coils

    def factor(self, seen: Seen, some: Any, at: Any, cells: Cells) -> Any:
        """``(group, sample, coil, cell)`` after it; one coil for a patient at rest, whose coils are
        the same in every row."""
        many = lambda v: v[some][:, None].expand(-1, len(at)).flatten()  # noqa: E731
        t = self.t[some][:, at].flatten()
        out, coils = seen.since(many(self.at_pose), many(self.at_tau), t, cells)
        out = out[:, None] if seen.poses is None else out[:, None] * coils
        return out.unflatten(0, (-1, len(at)))


def _spread_over(v: Any, count: int) -> Any:
    """Cells whose values of ``v`` lie evenly between the ends of its range, both ends among them:
    cells of an unusual value are met however few they are."""
    import torch

    values, order = v.contiguous().sort()
    share = torch.linspace(0, 1, count, dtype=values.dtype, device=v.device)
    want = values[0] + share * (values[-1] - values[0])
    at = torch.searchsorted(values, want).clamp(1, max(1, len(v) - 1)) if len(v) > 1 else want * 0
    if len(v) > 1:
        at = at - (want - values[at - 1] < values[at] - want).long()
    return order[at.long()]


def _choice(weight: Any, cells: Cells, seen: Seen, table: Rows, size: tuple[int, int]) -> tuple:
    """Coherences, samples and cells to fit the expansion on: the strongest and random ones, and of
    the cells some of every tissue and some all over the range of what sets their phase and decay.
    ``weight`` ``(coherence,)``."""
    import torch

    device, g, (most, many) = weight.device, torch.Generator().manual_seed(0), size

    def drawn(n: int, size: int) -> Any:
        return torch.randperm(n, generator=g)[:size].to(device)

    strong = torch.argsort(weight, descending=True)[:most]
    rows = torch.unique(torch.cat([strong, drawn(len(weight), most)]))
    nx = table.t.shape[1]
    even = torch.linspace(0, nx - 1, min(nx, _SAMPLES), device=device).round().long()
    samples = torch.unique(torch.cat([even, echoes(table, cells, weight)]))
    x, y, z = cells.where
    far = torch.stack([x, y, z, x + y, x - y])
    ends = [far.argmin(1), far.argmax(1)]
    hz = seen.b0.flatten()[cells.index].double() + cells.ppm_hz
    rate = None if cells.t2_prime_s is None else 1.0 / cells.t2_prime_s
    spread = None if cells.spread is None else cells.spread.norm(dim=0)
    ends += [_spread_over(v, _COVER) for v in (hz, rate, spread) if v is not None]
    # A shuffled stable sort by tissue, of which every tissue's first eight are taken.
    order = drawn(len(x), len(x))
    # Half of the random cells by proton density, for a small bright object on a large faint one.
    bright = cells.pd.abs().double().cumsum(0)
    at = torch.rand(many // 2, generator=g, dtype=bright.dtype).to(device) * bright[-1]
    bright = torch.searchsorted(bright, at).clamp_max(len(x) - 1)
    ends += [order[: many - many // 2], bright]
    order = order[torch.argsort(cells.kind[order], stable=True)]
    kind = cells.kind[order].contiguous()
    first = torch.searchsorted(kind, kind)
    return rows, samples, torch.cat([*ends, order[torch.arange(len(x), device=device) - first < 8]])


def _fitted(
    seen: Seen, rows: Rows, cells: Cells, some: Any, samples: Any, picked: Any, tolerance: float
) -> tuple:
    """The ``expansion`` fitted on so many coherences ``some`` and cells ``picked``."""
    import torch

    nx, count = rows.t.shape[1], len(rows.group)
    few = cells.take(picked)
    start = rows.start(seen, torch.arange(count, device=some.device), few)
    table = rows.factor(seen, rows.group[some], samples, few) * start[some][:, None, None]
    parts, table = table.shape[2:], table.flatten(2).flatten(0, 1)
    # Random combinations of the cells tell the rows apart as well as the cells do.
    draw = torch.Generator().manual_seed(1)
    for width in _SKETCHES:
        mixed = torch.randn((table.shape[1], width), generator=draw).to(table) / math.sqrt(width)
        with exact_products(table):
            mixed = table @ mixed
        chosen, error = skeleton(mixed.to(torch.complex128), tolerance, 3 * width // 8)
        if error <= tolerance:
            break
    # Small, so solved on the host in double precision: rows = lower @ basis.
    basis, upper = torch.linalg.qr(table[chosen].to(torch.complex128).cpu().mH)
    mix = torch.linalg.inv(upper.mH).to(table)
    inverse = basis.to(table).unflatten(0, parts)
    # The coherences of every group side by side, so that one product serves them all.
    order = torch.argsort(rows.group, stable=True)
    group, held = rows.group[order], torch.bincount(rows.group, minlength=len(rows.at_tau))
    place = torch.arange(count, device=order.device) - (held.cumsum(0) - held)[group]
    weights = rows.amp.new_empty((count, nx, len(chosen)))
    every = torch.arange(nx, device=order.device)
    # What one group takes: the factor, its product with the basis, and that with the coherences.
    wide = max(math.prod(parts), (parts[1] + int(held.max())) * len(chosen))
    size = max(1, _CHUNK // (nx * wide))
    for first in range(0, len(held), size):
        now = torch.arange(first, min(first + size, len(held)), device=order.device)
        mine = (group >= first) & (group < first + size)
        at, where = group[mine] - first, place[mine]
        side = weights.new_zeros((len(now), int(held[now].max()), len(picked)))
        side[at, where] = start[order[mine]]
        with exact_products(side):
            after = torch.einsum("gmcr,crn->grmn", rows.factor(seen, now, every, few), inverse)
            weights[order[mine]] = (side @ after.flatten(2))[at, where].unflatten(1, (nx, -1))
    at_row, at_sample = some[chosen // len(samples)], samples[chosen % len(samples)]
    # In every cell, in parts: a row of a moving object holds its coils too.
    some = torch.arange(len(at_row), device=order.device)
    wide = _CHUNK // (len(cells.pd) * parts[0])
    images = [
        rows.image(seen, at_row[v], at_sample[v], cells, True) for v in some.split(max(1, wide))
    ]
    with exact_products(mix):
        return torch.einsum("nm,mcr->ncr", mix, torch.cat(images)), weights


def expansion(seen: Seen, rows: Rows, cells: Cells, check: Any) -> tuple[Any, Any, float]:
    """``(images (n, coil or 1, cell), weights (coherence, sample, n), bound)``: a sample sees
    ``weights`` of the images, which are orthonormal on the cells the expansion is chosen on, so
    what a transform leaves out is not multiplied. ``check`` bounds what they put a sample off
    (``scanner_tissue_check``); where it is worst is fitted too, until ``AIM`` is met or for as often
    as ``_SIZES`` goes on."""
    import torch

    weight = rows.amp.abs().square().sum(1)
    more = [weight.new_zeros(0, dtype=torch.long)] * 2
    for *size, tolerance in _SIZES:
        some, samples, picked = _choice(weight, cells, seen, rows, size)
        picked, some = (torch.unique(torch.cat(v)) for v in zip((picked, some), more, strict=True))
        images, weights = _fitted(seen, rows, cells, some, samples, picked, tolerance)
        left, *worst = check.of(weights, images)
        if left <= AIM:
            break
        more = [torch.cat(v) for v in zip(more, worst, strict=True)]
    return images, weights, left
