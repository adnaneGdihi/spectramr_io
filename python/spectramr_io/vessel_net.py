r"""Vessels that branch and join: a net of round tubes with one smooth lumen, and the flow in it.
SIMULATED.

A :class:`VesselNet` is a set of paths. A path that begins or ends inside another one is joined to it
there; every other end is free: blood enters where a path starts and leaves where it ends, in given
shares or by area. Loops are allowed, as in the circle of Willis.

**The lumen.** With ``d_i`` the distance from the axis of part ``i`` of radius ``R_i``, the wall is where the
smooth minimum of ``d_i - R_i`` is 0, which rounds the crotch of a junction by ``fillet``.

**The flow.** The velocity is ``-k grad p`` with ``div(k grad p) = 0``, no flux through the wall and
``k = R^2 - r^2`` across the lumen (``laminar``) or ``k = 1`` (``plug``). In a straight round tube that is
Poiseuille's parabola, and a loop splits its flow as Poiseuille's resistances ``8 mu L / (pi R^4)`` do. At a
junction the flow divides smoothly along streamlines; inertia (separation, secondary flow) is not
modelled. The equation is solved for the flux through every face between two cells of the grid of the
layers, carried on beyond them over the whole net, so what enters a cell leaves it and every section of
the net carries its flow to the tolerance of the solver.

A part may taper or widen (``Path.scale``). A stenosis in ``jets`` narrows the lumen itself, by ``Jet.scale`` along its part. Where vessels are apart
(a circle of Willis without its communicating arteries) each piece takes in what its ends let out.

``flow_trace`` follows the blood through these faces.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io._kept import Kept
from spectramr_io.pulse_wave import PulseWave
from spectramr_io.vessel_flap import Flap, sides
from spectramr_io.vessel_flow import Jet, Vessel
from spectramr_io.vessel_path import Path

__all__ = [
    "Grid",
    "Lumen",
    "NetFlow",
    "VesselNet",
    "check",
    "largest_cell_mm",
    "lumen",
    "solve",
    "summed",
]

#: Relative residual at which the flow is solved.
_TOLERANCE = 1e-10
#: Cells and pieces of paths compared at once.
_PAIRS = 1 << 23
#: Lumens by net, grid and device.
_LUMENS = Kept(4)


@dataclass(frozen=True, eq=False)
class VesselNet:
    """``parts`` by name, each a ``Path`` in the direction of its blood (in a loop: the direction meant,
    the flow decides). ``inflow`` and ``outflow`` weigh the free ends by the name of their part, and are scaled
    to a sum of 1; a free end that is not named there is refused, unless the mapping is empty, which
    divides by the area of the lumen. ``fillet`` is the rounding of the junctions over the least radius.

    ``jets`` are stenoses; ``Jet.vessel`` names a part, ``centre_mm`` the place along it (None: its middle).
    The speeds given for the net are those on the axis of its first part with a free start, away from a
    stenosis.

    ``waves`` gives free ends a waveform of their own, of which only the shape counts: ``outflow`` is then the share
    of the mean flow over the beat. The ends without one take what the others leave of the waveform of the net.

    ``pulse`` delays the waveform with the way from the start of the net (``pulse_wave``); ``flaps`` part the lumen of a
    vessel in two (``vessel_flap``). ``reservoir`` names parts whose walls take up blood in systole and give it back in diastole
    (``wall_reservoir``): then every end keeps its waveform, and one that names none has that of the net."""

    parts: Mapping[str, Path]
    inflow: Mapping[str, float] = field(default_factory=dict)
    outflow: Mapping[str, float] = field(default_factory=dict)
    fillet: float = 0.5
    jets: tuple[Jet, ...] = ()
    waves: Mapping[str, Vessel] = field(default_factory=dict)
    pulse: PulseWave | None = None
    flaps: tuple[Flap, ...] = ()
    reservoir: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.parts or not all(isinstance(p, Path) for p in self.parts.values()):
            raise ValueError("VesselNet: parts must hold at least one Path by name")
        if not 0 < self.fillet <= 1:
            raise ValueError(f"VesselNet: fillet must be in (0, 1], got {self.fillet}")
        for jet in self.jets:
            if jet.vessel not in self.parts or jet.peak_cm_s is not None:
                raise ValueError(
                    f"VesselNet: a jet needs one of the parts {sorted(self.parts)} and no peak_cm_s, "
                    f"got {jet}"
                )
        if len({jet.vessel for jet in self.jets}) < len(self.jets):
            raise ValueError("VesselNet: at most one jet to a part")
        if unknown := sorted({f.part for f in self.flaps} - set(self.parts)):
            raise ValueError(
                f"VesselNet: a flap needs one of the parts {sorted(self.parts)}, got {unknown}"
            )
        if len({f.swing for f in self.flaps}) > 1:
            raise ValueError("VesselNet: the flaps of a net have one swing")
        if self.reservoir and not (self.waves and set(self.reservoir) <= set(self.parts)):
            raise ValueError(
                f"VesselNet: a reservoir names some of the parts {sorted(self.parts)} of a net with waves, got {self.reservoir}"
            )
        starts, ends = self._free()
        if not starts or not ends:
            raise ValueError(
                "VesselNet: a net needs a free start (inflow) and a free end (outflow)"
            )
        object.__setattr__(self, "inflow", self._shares("inflow", starts))
        object.__setattr__(self, "outflow", self._shares("outflow", ends))
        if self.waves and not set(self.waves) < set(ends):
            raise ValueError(
                f"VesselNet: waves are of free ends {ends}, of which one at least goes without, got {sorted(self.waves)}"
            )

    def _free(self) -> tuple[list[str], list[str]]:
        """The parts whose start, and whose end, lies in no other part."""

        def free(name: str, point: np.ndarray) -> bool:
            for other, path in self.parts.items():
                a, b = path.points_mm[:-1], path.points_mm[1:]
                t = ((point - a) * (b - a)).sum(1) / ((b - a) ** 2).sum(1)
                near = a + np.clip(t, 0, 1)[:, None] * (b - a)
                far = np.linalg.norm(near - point, axis=1)
                i = int(far.argmin())
                wide = path.radius_mm * path.scale_at(
                    path.places_mm[i] + t.clip(0, 1)[i] * np.linalg.norm(b[i] - a[i])
                )
                if other != name and far[i] < wide:
                    return False
            return True

        return tuple(
            [n for n, p in self.parts.items() if free(n, p.points_mm[at])] for at in (0, -1)
        )

    def joins(self) -> list[tuple[str, float, str, float]]:
        """``(part, its place in mm, other part, its place)`` of every place where one part begins or ends in
        another, both ways round."""
        out = []
        for name, path in self.parts.items():
            for place, point in (
                (0.0, path.points_mm[0]),
                (path.dense(0.1)[0][-1], path.points_mm[-1]),
            ):
                for other, across in self.parts.items():
                    along, at = across.dense(0.1)[:2]
                    far = np.linalg.norm(at - point, axis=1)
                    here = across.radius_mm * across.scale_at(along[far.argmin()])
                    if other != name and far.min() < here:
                        there = float(along[far.argmin()])
                        out += [
                            (name, float(place), other, there),
                            (other, there, name, float(place)),
                        ]
        return out

    def _shares(self, what: str, names: list[str]) -> dict[str, float]:
        given = dict(getattr(self, what))
        if not given:
            given = {n: self.parts[n].radius_mm ** 2 for n in names}
        if set(given) != set(names):
            raise ValueError(
                f"VesselNet: {what} must name the free ends {names}, got {sorted(given)}"
            )
        if not all(math.isfinite(v) and v > 0 for v in given.values()):
            raise ValueError(f"VesselNet: the shares of {what} must be positive, got {given}")
        total = sum(given.values())
        return {n: given[n] / total for n in names}

    @property
    def reference(self) -> str:
        return next(iter(self.inflow))

    @property
    def swing(self) -> float:
        """``Flap.swing``, the same for all flaps of the net."""
        return self.flaps[0].swing if self.flaps else 0.0

    @property
    def fillet_mm(self) -> float:
        return self.fillet * min(p.radius_mm for p in self.parts.values())

    def record(self) -> dict:
        """What defines the net, as plain values."""
        return {
            "parts": {n: p.record() for n, p in self.parts.items()},
            "inflow": self.inflow, "outflow": self.outflow, "fillet": self.fillet,
            "jets": [[j.vessel, j.narrowing, j.centre_mm, j.length_mm] for j in self.jets],
        } | ({"waves": {n: asdict(v) for n, v in self.waves.items()}} if self.waves else {}) | (
            {"pulse": asdict(self.pulse)} if self.pulse else {}
        ) | ({"flaps": [asdict(f) for f in self.flaps]} if self.flaps else {}) | (
            {"reservoir": list(self.reservoir)} if self.reservoir else {}
        )  # fmt: skip

    def least_mm(self) -> dict[str, float]:
        """The least diameter of each part."""
        held = {j.vessel: 1.0 - j.narrowing for j in self.jets}
        least = {n: 1.0 if p.scale is None else float(p.scale.min()) for n, p in self.parts.items()}
        return {n: 2 * p.radius_mm * least[n] * held.get(n, 1.0) for n, p in self.parts.items()}


@dataclass(frozen=True)
class Grid:
    """The cells of a stack of layers: ``shape`` ``(layers, h, w)``, ``first_mm`` the centre ``(x, y, z)`` of
    the first cell, ``size_mm`` of a cell along x, y and z."""

    shape: tuple[int, int, int]
    first_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]

    def flat(self, at: Any) -> Any:
        """The flat index of the cells ``at`` ``(n, 3)`` (x, y, z), -1 outside the stack."""
        nz, ny, nx = self.shape
        inside = (at >= 0).all(1) & (at < at.new_tensor([nx, ny, nz])).all(1)
        return ((at[:, 2] * ny + at[:, 1]) * nx + at[:, 0]).masked_fill(~inside, -1)


@dataclass(frozen=True, eq=False)
class Lumen:
    """The ``n`` cells of a net, sorted: ``at`` int64 ``(n, 3)`` their place ``(x, y, z)`` on the grid,
    also outside it, ``depth_mm`` how deep inside the wall they lie, ``radius_mm`` of the vessel there,
    ``part`` the nearest part and ``along_mm`` the place along it. ``flap`` are the ``vessel_flap.Sides`` of a net with flaps."""

    at: Any
    depth_mm: Any
    radius_mm: Any
    part: Any
    along_mm: Any
    flap: Any = None


def _pieces(net: VesselNet, device: Any) -> dict[str, Any]:
    """The straight pieces of all parts in one list."""
    import torch

    rows: dict[str, list] = {k: [] for k in ("a", "d", "len", "s", "part", "cut0", "cut1")}
    starts, ends = set(net.inflow), set(net.outflow)
    for i, (name, path) in enumerate(net.parts.items()):
        a, d = path.points_mm[:-1], np.diff(path.points_mm, axis=0)
        n = np.linalg.norm(d, axis=1)
        first, last = np.arange(len(a)) == 0, np.arange(len(a)) == len(a) - 1
        for key, v in zip(rows, (a, d, n, np.cumsum(n) - n, np.full(len(a), i),
                                 first & (name in starts), last & (name in ends)), strict=True):  # fmt: skip
            rows[key].append(v)
    out = {k: torch.as_tensor(np.concatenate(v), device=device) for k, v in rows.items()}
    out["radius"] = torch.tensor(
        [p.radius_mm for p in net.parts.values()], dtype=torch.float64, device=device
    )
    return out


def _field(net: VesselNet, pieces: dict, points: Any) -> tuple[Any, Any, Any, Any]:
    """``(depth, radius, part, along)`` of ``points`` ``(m, 3)`` in mm; depth is negative outside."""
    import torch

    a, d, n = pieces["a"], pieces["d"], pieces["len"]
    part, radius = pieces["part"].expand(len(points), -1), pieces["radius"]
    t = ((points @ d.T) - (a * d).sum(1)) / n**2
    held = t.clamp(0, 1)
    far = (points[:, None] - a - held[..., None] * d).norm(dim=2)
    best = far.new_full((len(points), len(radius)), math.inf).scatter_reduce(1, part, far, "amin")
    # Past a free end the vessel is cut flat.
    past = ((t < 0) & pieces["cut0"]) | ((t > 1) & pieces["cut1"])
    past &= far <= best.gather(1, part)
    cut = torch.zeros_like(best).scatter_reduce(1, part, past.to(best), "amax") > 0
    radius = radius.expand_as(best)
    if net.jets or any(p.scale is not None for p in net.parts.values()):
        radius = radius * _scaled(net, pieces, far, held)
    out = (best - radius).masked_fill(cut, math.inf)
    two = min(2, out.shape[1])
    (low, *more), (own, *others) = (v.unbind(1) for v in out.topk(two, 1, largest=False))
    value, r = low, radius.gather(1, own[:, None])[:, 0]
    if more:
        k = net.fillet_mm
        h = (1 - (more[0] - low) / k).clamp_min(0).nan_to_num(0.0)
        value = low - h**2 * k / 4
        r = torch.lerp(r, radius.gather(1, others[0][:, None])[:, 0], h**2 / 2)
    nearest = far.masked_fill(part != own[:, None], math.inf).argmin(1, keepdim=True)
    along = (pieces["s"] + held * n).gather(1, nearest)[:, 0]
    return -value, r, own, along


def _scaled(net: VesselNet, pieces: dict, far: Any, held: Any) -> Any:
    """``(point, part)`` the radius over ``Path.radius_mm``, at the place nearest to each point."""
    import torch

    out = far.new_ones((len(far), len(net.parts)))
    jets = {jet.vessel: jet for jet in net.jets}
    for i, (name, path) in enumerate(net.parts.items()):
        jet = jets.get(name)
        if jet is None and path.scale is None:
            continue
        own = far.masked_fill(pieces["part"] != i, math.inf).argmin(1, keepdim=True)
        if path.scale is not None:
            low = far.new_tensor(path.scale)
            j = (own - (pieces["part"] < i).sum())[:, 0]
            out[:, i] = torch.lerp(low[j], low[j + 1], held.gather(1, own)[:, 0])
        if jet is None:
            continue
        along = (pieces["s"] + held * pieces["len"]).gather(1, own)[:, 0]
        length = pieces["len"][pieces["part"] == i].sum()
        centre = length / 2 if jet.centre_mm is None else jet.centre_mm
        u = ((along - centre) * 2 / jet.length_mm).clamp(-1, 1)
        out[:, i] *= 1 - jet.narrowing * torch.cos(math.pi / 2 * u) ** 2
    return out


def lumen(net: VesselNet, grid: Grid, device: Any) -> Lumen:
    """The cells of ``grid``, carried on over the whole net, whose centre lies in the lumen. The last few are kept:
    painting a net, its blood at rest and its flow ask for the same one. Do not write into it."""
    return _LUMENS.of(net, (grid, str(device)), lambda: make_lumen(net, grid, device))


def make_lumen(net: VesselNet, grid: Grid, device: Any) -> Lumen:
    """:func:`lumen`, not kept: for a net that is asked for once."""
    import torch

    pieces = _pieces(net, device)
    reach = max(p.widest_mm for p in net.parts.values()) + net.fillet_mm
    first, size = (np.asarray(v, dtype=np.float64) for v in (grid.first_mm, grid.size_mm))
    every = np.concatenate([p.points_mm for p in net.parts.values()])
    low = np.floor((every.min(0) - reach - first) / size).astype(int)
    count = np.ceil((every.max(0) + reach - first) / size).astype(int) - low + 1
    on = lambda v: torch.as_tensor(v, device=device)  # noqa: E731
    chunk = max(1, _PAIRS // len(pieces["len"]))

    def seen(at: Any) -> list[Any]:
        rows = [_field(net, pieces, on(first) + p * on(size)) for p in at.split(chunk)]
        return [torch.cat(v) for v in zip(*rows, strict=True)]

    # Blocks of cells first: most of the box holds no vessel.
    block = 4
    axes = [torch.arange(-(-int(n) // block), device=device) for n in count[::-1]]
    corner = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1).flatten(0, 2).flip(1) * block
    half = float(np.linalg.norm(size)) * block / 2
    near = seen(on(low) + corner + (block - 1) / 2)[0] > -half
    # A block past a cut end may still hold cells before it.
    ends = torch.cat([pieces["a"][pieces["cut0"]], (pieces["a"] + pieces["d"])[pieces["cut1"]]])
    middle = on(first) + (on(low) + corner + (block - 1) / 2) * on(size)
    near |= (torch.cdist(middle, ends) < reach + half).any(1)
    inner = torch.stack(
        torch.meshgrid(*[torch.arange(block, device=device)] * 3, indexing="ij"), -1
    )
    at = (corner[near][:, None] + inner.flatten(0, 2).flip(1)).flatten(0, 1) + on(low)
    depth, radius, part, along = seen(at)
    inside, flap = depth > 0, None
    if net.flaps:
        flap = sides(net, on(first) + at * on(size), part, along)
        inside &= ~flap.sheet
    at = at[inside]
    order = _key(at, on(low), on(count + block)).argsort()
    own = tuple(v[inside][order] for v in (depth, radius, part, along))
    return Lumen(at[order], *own, None if flap is None else flap.of(inside).of(order))


def _key(at: Any, low: Any, count: Any) -> Any:
    here = at - low
    return (here[:, 2] * count[1] + here[:, 1]) * count[0] + here[:, 0]


@dataclass(frozen=True, eq=False)
class NetFlow:
    """The flow of a net per unit of speed on the axis of its reference part. ``cells`` is its
    :class:`Lumen`; ``next`` int64 ``(3, 2, n)`` the cell across the lower and the upper face along x, y and z,
    -1 at a wall; ``speed`` float64, alike, the velocity through that face along the axis. ``stored`` ``(n,)`` in cm/s
    is what a growth of the lumen by 1/s adds to the speed on the axis, along the flow of each cell. ``by_wave``
    ``(group, 3, 2, n)`` is the part of ``speed`` that the ends of each waveform take (``vessel_waves.groups_of``) and
    ``ends_by_wave`` what the parts with a free end carry of it."""

    cells: Lumen
    next: Any
    speed: Any
    size_mm: tuple[float, float, float]
    iterations: int
    net: VesselNet
    ends: dict[str, float]
    reference_mm2: float
    stored: Any = None
    by_wave: Any = None
    ends_by_wave: tuple[dict[str, float], ...] = ()

    @property
    def unit(self) -> Any:
        """The velocity in the middle of each cell ``(3, n)``."""
        return self.speed.mean(1)

    @property
    def dwell(self) -> Any:
        """How far the axis moves while the blood in a cell is replaced, mm; infinite at rest."""
        import torch

        h = self.speed.new_tensor(self.size_mm)[:, None, None]
        through = (self.speed.abs() / h).sum((0, 1)) / 2
        return torch.where(through > 1e-9, 1 / through.clamp_min(1e-9), math.inf)

    def carried(self) -> dict[str, float]:
        """What each part carries along its direction over the flow of the reference part: a part with a free end
        its share, any other what crosses its middle."""
        return self._crossing(self.speed, self.ends)

    def carried_by_wave(self) -> list[dict[str, float]]:
        """:meth:`carried` of the flow to the ends of each waveform."""
        return [self._crossing(v, e) for v, e in zip(self.by_wave, self.ends_by_wave, strict=True)]

    def _crossing(self, speed: Any, ends: dict[str, float]) -> dict[str, float]:
        import torch

        cells = self.cells
        face = math.prod(self.size_mm) / self.speed.new_tensor(self.size_mm)
        rows = []
        for i, path in enumerate(self.net.parts.values()):
            middle = float(np.linalg.norm(np.diff(path.points_mm, axis=0), axis=1).sum()) / 2
            own, past = cells.part == i, cells.along_mm >= middle
            across = (self.next >= 0) & own & ~past & own[self.next] & past[self.next]
            out = speed * speed.new_tensor([-1.0, 1.0])[:, None] * face[:, None, None]
            rows.append((out * across).sum())
        flow = torch.stack(rows) / self.reference_mm2
        return dict(zip(self.net.parts, flow.tolist(), strict=True)) | ends


def _next(at: Any) -> Any:
    """The number of the cell across each face ``(3, 2, n)``, -1 where there is none."""
    import torch

    low, high = at.amin(0) - 1, at.amax(0) + 1
    count = high - low + 1
    key = _key(at, low, count)
    step = [torch.ones_like(count[0]), count[0], count[0] * count[1]]
    rows = []
    for s in step:
        for sign in (-1, 1):
            want = key + sign * s
            i = torch.searchsorted(key, want).clamp_max(len(key) - 1)
            rows.append(torch.where(key[i] == want, i, -1))
    return torch.stack(rows).unflatten(0, (3, 2))


def _connected(next_: Any) -> Any:
    """The least cell number that each cell reaches."""
    import torch

    own = torch.arange(next_.shape[-1], device=next_.device)
    label = own
    while True:
        beside = torch.where(next_ >= 0, label[next_], own).amin((0, 1))
        new = torch.minimum(label, beside)
        new = new.scatter_reduce(0, label, new, "amin")  # the root learns what its cells saw
        for _ in range(4):
            new = new[new]
        if torch.equal(new, label):
            return label
        label = new


def summed(of: Any) -> Any:
    """``f(v)``: the sums of ``v`` ``(m,)`` over the entries with the same number ``of`` ``(m,)``, from 0 on.
    ``scatter_add_`` and ``index_add_`` have no fixed order on a GPU, so a flow would differ from run to run."""
    import torch

    order, count = of.argsort(stable=True), torch.bincount(of)
    row = of[order]
    slot = torch.arange(len(of), device=of.device) - (count.cumsum(0) - count)[row]
    most = int(count.max()) if len(of) else 0
    member = torch.full((len(count), most), len(of), device=of.device)
    member[row, slot] = order  # what is not filled takes the 0 behind the last entry
    return lambda v: torch.cat([v, v.new_zeros(1)])[member].sum(1)


def solve(
    net: VesselNet, grid: Grid, device: Any, *, profile: str, name: str = "net", walls: bool = False
) -> NetFlow:
    """The flow of ``net`` on ``grid``; with ``walls`` also that of a lumen which grows."""
    import torch

    check(net, grid, name)
    cells = lumen(net, grid, device)
    size = torch.tensor(grid.size_mm, dtype=torch.float64, device=device)
    next_ = _next(cells.at)
    if cells.flap is not None:
        next_ = next_.masked_fill(cells.flap.apart(next_, cells.part), -1)
    r, depth = cells.radius_mm, cells.depth_mm
    k = (
        torch.ones_like(r)
        if profile == "plug"
        else (depth * (2 * r - depth)).clamp_min(1e-3 * r**2)
    )
    if cells.flap is not None and profile != "plug":
        k = cells.flap.slowed(k, r)
    there = next_ >= 0
    other = k[next_]
    face = size.prod() / size
    gain = torch.where(there, 2 * k * other / (k + other), 0.0) * (face / size)[:, None, None]
    free = gain
    if cells.flap is not None:
        gain = gain * cells.flap.eased(next_, size)
    piece = _connected(next_)
    source, taken, ends = _sources(net, cells, size, k, piece, name)
    group, of_group = _groups(cells, piece)
    full = math.pi * net.parts[net.reference].radius_mm ** 2 * (1.0 if profile == "plug" else 0.5)

    def through(entering: Any, gain: Any = gain) -> tuple[Any, int]:
        pressure, count = _pressure(gain, next_, entering, group, of_group, name)
        out = gain * (pressure - pressure[next_])  # what leaves through each face
        return out * out.new_tensor([-1.0, 1.0])[None, :, None] / face[:, None, None], count

    speed, iterations = through(source)
    speed = speed * full / taken
    stored = None
    if walls:
        # Every cell keeps its volume a second; the free ends let out that much less.
        leaving = (-source).clamp_min(0.0)
        of = torch.unique(piece, return_inverse=True)[1]
        add = summed(of)
        total = lambda v: add(v)[of]  # noqa: E731
        volume = torch.full_like(source, float(size.prod()))
        grown = through(leaving / total(leaving).clamp_min(1e-300) * total(volume) - volume)[
            0
        ].mean(1)
        unit = speed.mean(1)
        square = unit.square().sum(0)
        stored = (
            torch.where(square > 1e-8, (grown * unit).sum(0) / square.clamp_min(1e-8), 0.0) / 10
        )
    flow = NetFlow(cells, next_, speed, grid.size_mm, iterations, net, ends, full, stored)
    if not net.waves and not net.swing:
        return flow
    from spectramr_io.vessel_waves import groups_of

    if net.waves and int(piece.unique().numel()) > 1:
        raise ValueError(f"{name!r}: the waves of a net need all its parts in one piece")
    parts = [
        _sources(net, cells, size, k, piece, name, only=ends_) for _, ends_ in groups_of(net)
    ]
    rest = [through(source)[0] * full / taken for source, *_ in parts[1:]]
    carried = [{p: v * float(own) / float(taken) for p, v in e.items()} for _, own, e in parts]
    if net.swing:
        rest.append(net.swing * (through(source, free)[0] * full / taken - speed))
        carried.append(dict.fromkeys(ends, 0.0))
    if net.reservoir:
        # What enters goes into the walls of these parts, alike in every cell.
        entering = source.clamp_min(0.0)
        index = [list(net.parts).index(n) for n in net.reservoir]
        own = torch.isin(cells.part, torch.tensor(index, device=cells.part.device)).to(source)
        rest.append(through(entering - own * (entering.sum() / own.sum()))[0] * full / taken)
        kept = {p: v if p in net.inflow else 0.0 for p, v in ends.items()}
        carried[0] = {p: v - kept[p] for p, v in carried[0].items()}
        carried.append(kept)
    by_wave = torch.stack([speed - sum(rest), *rest])
    return replace(flow, by_wave=by_wave, ends_by_wave=tuple(carried))


def largest_cell_mm(diameters_mm: Iterable[float]) -> float:
    """The longest side of a cell that holds tubes of ``diameters_mm`` in one piece, down to 0.01 mm: a tube of a
    diameter of ``sqrt(3)`` cells is joined face to face however it lies."""
    return math.floor(min(diameters_mm) / math.sqrt(3) * 100 + 1e-9) / 100


def check(net: VesselNet, grid: Grid, name: str) -> None:
    """Refuses a ``net`` that ``grid`` cannot hold in one piece."""
    side = max(grid.size_mm)
    thin = {n: d for n, d in net.least_mm().items() if d < math.sqrt(3) * side}
    if thin:
        shown = {n: round(d, 2) for n, d in thin.items()}
        raise ValueError(
            f"{name!r}: the diameters {shown} mm need cells of at most {largest_cell_mm(thin.values()):.2f} mm "
            f"along every axis, got {[round(v, 2) for v in grid.size_mm]}; take a finer matrix or thinner "
            "layers (several to a partition)"
        )


def _sources(
    net: VesselNet, cells: Lumen, size: Any, k: Any, label: Any, name: str,
    only: tuple[str, ...] | None = None,
) -> tuple[Any, float, dict[str, float]]:  # fmt: skip
    """What enters each cell, over the last cells before each free end, what the reference part takes in, and
    what every part with a free end carries over that; of the flow to the ends ``only``, if given."""
    import torch

    ends, weights, roots = [], [], []
    for i, (part, path) in enumerate(net.parts.items()):
        length = float(np.linalg.norm(np.diff(path.points_mm, axis=0), axis=1).sum())
        for shares, piece, sign in ((net.inflow, 0, 1.0), (net.outflow, -1, -1.0)):
            if part not in shares:
                continue
            d = np.diff(path.points_mm, axis=0)[piece]
            thick = float(np.abs(d / np.linalg.norm(d)) @ size.cpu().numpy())
            past = cells.along_mm if sign > 0 else length - cells.along_mm
            # The last centres may lie a whole step before the end, give or take a rounding.
            at = (cells.part == i) & (past <= thick * (1 + 1e-6))
            weight = k * at
            ends.append((part, sign, shares[part]))
            weights.append(weight / weight.sum().clamp_min(1e-300))
            roots.append(torch.where(at, label, -1).amax())
    held: dict[int, list[float]] = {}
    of = torch.stack(roots).tolist()
    if bare := [
        f"{'start' if s > 0 else 'end'} of {p}"
        for r, (p, s, _) in zip(of, ends, strict=True)
        if r < 0
    ]:
        raise ValueError(
            f"{name!r}: no cell lies at the {', '.join(bare)}; take thinner layers or a finer matrix"
        )
    for root, (_, sign, share) in zip(of, ends, strict=True):
        held.setdefault(root, [0.0, 0.0])[0 if sign > 0 else 1] += share
    if not all(a and b for a, b in held.values()):
        raise ValueError(f"{name!r} has a piece with no free start, or with no free end")
    if only is not None:
        ends = [(p, s, v if s > 0 or p in only else 0.0) for p, s, v in ends]
        held = {root: [into, sum(net.outflow[n] for n in only)] for root, (into, _) in held.items()}
    # Each piece takes in what its ends let out.
    into = [
        share * held[root][1] / held[root][0] if sign > 0 else -share
        for root, (_, sign, share) in zip(of, ends, strict=True)
    ]
    source = (torch.stack(weights) * k.new_tensor(into)[:, None]).sum(0)
    taken = into[ends.index((net.reference, 1.0, net.inflow[net.reference]))]
    return source, taken, {p: abs(v) / taken for (p, _, _), v in zip(ends, into, strict=True)}


def _groups(cells: Lumen, piece: Any) -> tuple[Any, Any]:
    """Stretches of the vessels about a diameter long, numbered from 0, the coarse level of the solver: that of each
    cell, and the ``piece`` of the net that each one lies in."""
    import torch

    along = (cells.along_mm / (2 * cells.radius_mm)).long()
    rows, group = torch.unique(torch.stack([piece, cells.part, along]), dim=1, return_inverse=True)
    return group, torch.unique(rows[0], return_inverse=True)[1]


def _pressure(
    gain: Any, next_: Any, source: Any, group: Any, of_group: Any, name: str
) -> tuple[Any, int]:
    """The pressure of the flow with the conductances ``gain`` of the faces: conjugate gradients, preconditioned
    by the diagonal and by the net as a graph of its ``group``, each in the piece ``of_group``."""
    import torch

    total = gain.sum((0, 1))
    diagonal = torch.where(total > 0, total, 1.0)
    n = int(group.max()) + 1
    beside = (group * n + group[next_]).flatten()
    pair, of = torch.unique(torch.cat([beside, group * (n + 1)]), return_inverse=True)
    coarse = torch.zeros(n * n, dtype=gain.dtype, device=gain.device)
    coarse[pair] = summed(of)(torch.cat([-gain.flatten(), total]))
    coarse = coarse.view(n, n)
    # A pressure that is constant over a piece drives nothing. These are all the null vectors, and lifting them
    # needs no bound that tells a rounded 0 from a small eigenvalue.
    flat = torch.nn.functional.one_hot(of_group).to(coarse)
    flat = flat / flat.sum(0).sqrt()
    inverse = torch.linalg.inv(coarse + coarse.diagonal().mean() * flat @ flat.T)
    inverse = (inverse + inverse.T) / 2

    to_groups = summed(group)

    def better(r: Any) -> Any:
        return r / diagonal + (inverse @ to_groups(r))[group]

    x, r = torch.zeros_like(source), source.clone()
    z = better(r)
    p, rz, scale = z, r @ z, source.norm()
    most = 4 * int(math.sqrt(len(source))) + 2000
    for i in range(1, most + 1):
        ap = total * p - (gain * p[next_]).sum((0, 1))
        a = rz / (p @ ap)
        x, r = x + a * p, r - a * ap
        if i % 8 == 0 and bool(r.norm() <= _TOLERANCE * scale):
            return x, i
        z = better(r)
        new = r @ z
        p, rz = z + (new / rz) * p, new
    raise RuntimeError(f"the flow of {name!r} did not converge in {most} iterations")
