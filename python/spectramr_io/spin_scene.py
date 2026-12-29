"""The cells of an object as the spins of ``spin_engine``: which are alike, where they lie, and how they move.
SIMULATED."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np

from spectramr_io import scanner_errors
from spectramr_io.nuclei import GAMMA_MHZ_T
from spectramr_io.spin_engine import Part
from spectramr_io.spin_exchange import Materials
from spectramr_io.spin_pulses import FullOperators, HardPulses, absorption, powers_of
from spectramr_io.spin_travel import Cells, Rest
from spectramr_io.tissue_maps import total_ppm

__all__ = ["Layer", "Profile", "Scene", "pulses_of", "resting_parts", "tissue"]

#: Bytes the states of the spins that are played together may take.
_BYTES = 2 << 30


class Profile:
    """The flip angle of every pulse over its nominal one along z: ``profile_scales`` of ``name`` over
    ``extent_mm``, or the whole pulse within ``slice_mm`` and none outside for ``uniform``. A pulse without a
    gradient along z acts everywhere."""

    def __init__(self, seq: Any, name: str, slice_mm: float, extent_mm: float, device: Any) -> None:
        import torch

        from spectramr_io import _native

        rows = _native.sequence_pulses(seq.native)
        self.selects = torch.tensor([p["gz"] != 0.0 for p in rows], device=device)
        self.half, self.table = 0.5e-3 * slice_mm * (1 + 1e-9), None
        if name != "uniform":
            self.half = 0.5e-3 * extent_mm
            z = np.linspace(-0.5 * extent_mm, 0.5 * extent_mm, 1025)
            values = scanner_errors.profile_scales(seq, name, z)
            self.table = torch.tensor(values, dtype=torch.float64, device=device)

    def __call__(self, i: int, z_m: Any) -> Any:
        import torch

        inside = z_m.abs() <= self.half
        if self.table is None:
            return torch.where(self.selects[i], inside.double(), 1.0)
        at = ((z_m / self.half).clamp(-1, 1) + 1) * 512
        low = at.floor().long().clamp(max=1023)
        row = self.table[:, i]
        scale = row[low] + (at - low) * (row[low + 1] - row[low])
        return torch.where(self.selects[i], scale * inside, 1.0)


@dataclass(frozen=True)
class Scene:
    """What all parts of a play share. ``periods`` and ``readouts`` are those of ``sequence_states``, ``starts`` the
    times of the pulses in s and ``rest`` a pair as ``read_periods`` gives. ``z_mm`` are the bins of a slice from
    its centre, each ``bin_mm`` thick, and ``share`` the weight of one."""

    seq: Any
    field_t: float
    periods: list[dict]
    readouts: list[dict]
    starts: list[float]
    rest: tuple[list[dict], list[dict]]
    profile: Profile | None
    full: bool
    physics: Any
    z_mm: np.ndarray
    bin_mm: float
    share: float
    centre_mm: float

    @property
    def held(self) -> int:
        return max(len(p["keys"]) for p in self.periods)


@dataclass(frozen=True)
class Layer:
    """One layer: its ``maps`` at ``z_mm`` with ``pools`` or None, the scanner's ``b0`` and ``b1`` ``(h, w)``, ``coils``
    ``(coil, h, w)``, T2' in ms and ``spread`` ``(3, h, w)`` or None, and the places ``where`` ``(3, h, w)`` mm. ``grid``
    and the stacks ``fields`` (``b0``, ``b1`` ``(L, h, w)``, ``coils`` ``(coil, L, h, w)``) are for ``field_at``."""

    maps: Any
    pools: Any
    z_mm: float
    b0: Any
    b1: Any
    coils: Any
    t2_prime: Any
    spread: Any
    where: Any
    grid: tuple = ()
    fields: tuple = ()


def _values(name: str, v: Any, like: Any) -> Any:
    """A number or a map ``(h, w)`` as a float64 map."""
    import torch

    v = torch.as_tensor(v, dtype=torch.float64, device=like.device)
    if v.ndim not in (0, 2) or (v.ndim == 2 and v.shape != like.shape):
        raise ValueError(f"play: {name} must be a number or a map {tuple(like.shape)}")
    if not bool((torch.isfinite(v) & (v >= 0)).all()):
        raise ValueError(f"play: {name} must be finite and not negative")
    return v.expand(like.shape)


def tissue(layer: Layer, at: Any, scene: Scene) -> tuple[Materials, Any, Any, Any]:
    """The distinct tissues of the cells ``at``: ``(materials, first, families, line)``. The material of family ``f`` of
    cell ``c`` is ``first[c] + f``, its share ``families[c, f]``, and ``line`` ``(material, 2)`` the T2 in us and the centre
    in Hz of the bound pool or None."""
    import torch

    from spectramr_io.tissue_flow import PARTITION

    maps, pools, label = layer.maps, layer.pools, scene.physics.label

    def cells(t: Any) -> Any:
        """``(..., h, w)`` as float64 ``(cell, ...)``."""
        return t.double().flatten(-2)[..., at].movedim(-1, 0)

    adc = maps.adc if maps.adc_known else maps.adc.new_zeros(maps.adc.shape)
    if pools is None:
        t1, t2, m0 = (cells(v[None]) for v in (maps.t1_ms, maps.t2_ms, torch.ones_like(maps.pd)))
        shift, rate, families = [0.0], None, None
    else:
        if pools.grid != tuple(maps.pd.shape) or pools.share.device != maps.pd.device:
            raise ValueError("play: the pools must lie on the grid and device of the maps")
        t1, t2, m0 = (cells(v) for v in (pools.t1_ms, pools.t2_ms, pools.share))
        shift = [v * GAMMA_MHZ_T * scene.field_t for v in pools.shift_ppm]
        rate = None if pools.rate is None else cells(pools.rate)
        families = None if pools.families is None else cells(pools.families)
    n = m0.shape[1]
    if pools is not None and pools.diffusion is not None:
        d = cells(pools.diffusion)
    elif getattr(maps, "diffusion", None) is not None:
        d = cells(maps.diffusion)[:, None, None].expand(-1, 1, n, -1)
    else:
        one = cells(adc)[:, None, None, None] * adc.new_tensor([1.0, 1, 1, 0, 0, 0]).double()
        d = one.expand(-1, 1, n, -1)
    if families is None:
        families = torch.ones((len(at), d.shape[1]), dtype=torch.float64, device=at.device)
    bound = None if pools is None else pools.bound
    parts = [t1, t2, m0, d.flatten(1)]
    if rate is not None:
        parts.append(rate.flatten(1))
    if label is not None:
        flow = _values("cbf", label.cbf, maps.pd) / 6000.0 / PARTITION
        parts += [
            cells(flow)[:, None],
            cells(_values("transit_s", label.transit_s, maps.pd))[:, None],
        ]
    if bound is not None:
        parts += [
            cells(bound.t2_us)[:, None],
            cells(bound.ppm)[:, None] * GAMMA_MHZ_T * scene.field_t,
        ]
    rows, of = torch.unique(torch.cat(parts, 1), dim=0, return_inverse=True)
    count = families.shape[1]
    found = iter(rows.split([p.shape[1] for p in parts], 1))
    each = lambda v: v.repeat_interleave(count, 0)  # noqa: E731
    t1, t2, m0 = (each(next(found)) for _ in range(3))
    d = next(found).unflatten(1, (count, n, 6)).flatten(0, 1)
    rate = None if rate is None else each(next(found)).unflatten(1, (n, n))
    delivered = {} if label is None else {k: each(next(found))[:, 0] for k in ("flow", "transit")}
    line = None if bound is None else each(torch.cat((next(found), next(found)), 1))
    made = Materials(
        t1 * 1e-3, t2 * 1e-3, rows.new_tensor(shift).expand(len(m0), -1), m0, d, rate,
        None if bound is None else bound.index, **delivered,
    )  # fmt: skip
    return made, of * count, families, line


def pulses_of(
    scene: Scene, layer: Layer, made: Materials, of: Any, line: Any, hz: Any, b1: Any, z_m: Any
) -> Any:
    """What turns the spins ``of`` that are off resonance by ``hz`` at ``z_m`` from the centre."""
    bound = None
    if line is not None:
        bound = made.bound, line[of, 0], line[of, 1], layer.pools.bound.lineshape
    if scene.full:
        return FullOperators(
            scene.seq,
            scene.field_t,
            scene.periods,
            made,
            of,
            hz,
            b1,
            z_m + 1e-3 * scene.centre_mm,
            bound,
        )
    powers = None
    if bound is not None:
        bound = bound[0], absorption(bound[3], bound[1], -(hz + bound[2]))
        powers = powers_of(scene.seq, scene.field_t)
    return HardPulses(scene.periods, scene.profile, bound, powers)


def _room(spins: int, pools: int, held: int) -> int:
    """How many sets of ``spins`` are played together: their states before, after and in the making."""
    return max(1, _BYTES // (8 * 3 * 3 * pools * spins * held))


def _chunks(columns: int, spins: int, pools: int, held: int) -> Iterator[slice]:
    size = _room(spins, pools, held)
    for begin in range(0, columns, size):
        yield slice(begin, min(columns, begin + size))


def _frequency(maps: Any, at: Any, field_t: float) -> Any:
    return total_ppm(maps).double().flatten()[at] * GAMMA_MHZ_T * field_t


def _read(layer: Layer, at: Any, **kw: Any) -> Cells:
    t2p, spread = layer.t2_prime, layer.spread
    return Cells(
        pd=layer.maps.pd.flatten()[at], coils=layer.coils.flatten(1)[:, at],
        t2_prime=None if t2p is None else t2p.double().flatten()[at] * 1e-3,
        spread=None if spread is None else spread.double().flatten(1)[:, at], **kw,
    )  # fmt: skip


def resting_parts(scene: Scene, layer: Layer, at: Any) -> Iterator[Part]:
    """The cells ``at`` of ``layer`` at rest."""
    import torch

    made, first, families, line = tissue(layer, at, scene)
    hz = _frequency(layer.maps, at, scene.field_t) + layer.b0.double().flatten()[at]
    b1 = layer.b1.double().flatten()[at]
    apart = scene.full or line is not None
    rows = torch.cat((torch.stack((first.double(), b1, hz if apart else 0 * hz), 1), families), 1)
    kinds, column = torch.unique(rows, dim=0, return_inverse=True)
    z = torch.as_tensor(scene.z_mm + layer.z_mm - scene.centre_mm, device=at.device) * 1e-3
    count, bins = families.shape[1], len(z)
    where = layer.where.double().flatten(1)[:, at].mT * 1e-3
    for some in _chunks(len(kinds), count * bins, made.m0.shape[1], scene.held):
        mine = kinds[some]
        n = len(mine)
        of = (mine[:, :1].long() + torch.arange(count, device=at.device))[..., None].expand(
            -1, -1, bins
        )
        spread = lambda v: v[:, None, None].expand(-1, count, bins).flatten()  # noqa: E731
        b1_, hz_ = spread(mine[:, 1]), spread(mine[:, 2])
        z_ = z.expand(n, count, bins).flatten()
        weight = (mine[:, 3:, None] * scene.share).expand(-1, -1, bins).flatten().float()
        mask = (column >= some.start) & (column < some.stop)
        chosen = torch.nonzero(mask).flatten()
        cells = _read(
            layer, at[chosen], column=column[chosen] - some.start, xyz=where[chosen], hz=hz[chosen]
        )
        of = of.flatten()
        pulses = pulses_of(scene, layer, made, of, line, hz_, b1_, z_)
        yield Part(
            made, of, weight, count * bins, pulses, Rest(cells, z_, b1_), scene.physics.label
        )
