r"""Diffusion of a voxel as pools: crossing fibres, water inside and outside axons, kurtosis and
restriction, exact for every b-tensor of a sequence. SIMULATED.

A population of fibres with direction ``n`` and axon share ``f`` is two Gaussian pools with the same
diffusivity ``d`` along ``n``: water in axons, with (almost) none across, and water between them,
with :math:`d(1-f)` across (a tortuosity rule, taken as an assumption). ``d`` follows from ``f`` and the
ADC of the maps, so the mean diffusivity stays what it was. Other tissues are two isotropic pools
whose diffusivities :math:`D(1\pm\sqrt{K/3})` have the kurtosis ``K``, or water in spheres and
water outside them. There is no exchange between pools, no orientation dispersion inside a
population, and T1 and T2 are the same in all.

``fibre_pools`` returns a :class:`~spectramr_io.tissue_maps.Slab`, whose layers ``scan`` adds;
``fibre_adc`` is the apparent map for ``play``, exact at one b-tensor.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from spectramr_io.dispatch import exact_products
from spectramr_io.fibre_layout import LAYOUTS, strongest
from spectramr_io.late_lesions import column
from spectramr_io.restricted_diffusion import cylinder_diffusivity, sphere_diffusivity
from spectramr_io.tissue_maps import Slab, TissueMaps, decay_exponent, slab
from spectramr_io.tissue_ops import with_nuclei

__all__ = [
    "AXON_SHARE",
    "KURTOSIS",
    "FibreTruth",
    "Microstructure",
    "fibre_adc",
    "fibre_pools",
    "fibre_truth",
]

#: Share of the water of a tissue with fibres that is inside axons. All assumptions.
AXON_SHARE = {
    "white_matter": 0.6,
    "cerebellum_brainstem": 0.4,
    "oedema": 0.35,
    "ms_lesion": 0.35,
    "ms_enhancing": 0.35,
    "stroke": 0.6,
}
#: Kurtosis of the tissues without fibres; 0 for a tissue not listed. All assumptions.
KURTOSIS = {
    "cortical_grey": 0.6,
    "deep_grey": 0.7,
    "tumour_rim": 0.6,
    "tumour_core": 0.3,
    "muscle": 0.3,
    "liver": 0.6,
    "prostate_peripheral": 0.5,
    "prostate_transition": 0.7,
    "prostate_cancer": 1.0,
    **column("kurtosis"),
}
#: Diffusivity of water inside an axon or a cell, mm^2/s, for the restriction. An assumption.
INSIDE = 2.0e-3
#: Directions over which the kurtosis is averaged.
_DIRECTIONS = 128


@dataclass(frozen=True)
class Microstructure:
    """What the voxels hold. ``layout`` is one of ``fibre_layout.LAYOUTS``; ``populations`` the most
    fibre directions in a cell. ``axon_share`` and ``kurtosis`` change single entries of
    :data:`AXON_SHARE` and :data:`KURTOSIS`. ``axon_radius_um`` gives the water in axons the apparent
    diffusivity of a cylinder in place of 0, and ``cells`` ``{tissue: (share, radius_um)}`` puts that share
    of a tissue without fibres into spheres; both need ``timing``, the ``(delta_ms, Delta_ms)`` of
    the gradient pulses."""

    layout: str = "anatomical"
    seed: int | None = None
    populations: int = 3
    axon_share: Mapping[str, float] | None = None
    kurtosis: Mapping[str, float] | None = None
    axon_radius_um: float | None = None
    cells: Mapping[str, tuple[float, float]] | None = None
    timing: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if self.layout not in LAYOUTS:
            raise ValueError(
                f"fibres: layout must be one of {sorted(LAYOUTS)}, got {self.layout!r}"
            )
        if self.populations not in (1, 2, 3):
            raise ValueError(f"fibres: populations must be 1, 2 or 3, got {self.populations!r}")
        if self.timing is None and (self.axon_radius_um is not None or self.cells):
            raise ValueError("fibres: restriction needs timing=(delta_ms, Delta_ms) of the pulses")
        for what, table, top in (
            ("axon_share", self.axon_share or {}, 0.95),
            ("kurtosis", self.kurtosis or {}, 2.5),
        ):
            if bad := {k: v for k, v in table.items() if not 0 <= v <= top}:
                raise ValueError(f"fibres: {what} must lie in [0, {top}], got {bad}")
        if bad := {k: v for k, v in (self.cells or {}).items() if not 0 < v[0] < 1}:
            raise ValueError(f"fibres: the share of cells must lie between 0 and 1, got {bad}")
        if both := set(self.cells or {}) & {*AXON_SHARE, *(self.axon_share or {})}:
            raise ValueError(f"fibres: {sorted(both)} have fibres; cells are for other tissues")


@dataclass(frozen=True)
class FibreTruth:
    """``directions`` ``(P, 3, h, w)`` as ``(x, y, z)`` and ``fractions`` ``(P, h, w)`` of the populations,
    largest first, 0 outside fibre tissue; ``axon_share`` ``(h, w)``; ``fa`` and ``md`` (mm^2/s) of the
    mean tensor and ``mk``, the kurtosis averaged over the sphere. The first two are of the voxel's
    mean diffusion tensor, which a fit at small b finds."""

    directions: Any
    fractions: Any
    axon_share: Any
    fa: Any
    md: Any
    mk: Any
    simulated: bool = True


def _table(maps: TissueMaps, base: Mapping, changes: Mapping | None) -> Any:
    """The value of each tissue as a map; a name that is no tissue of ``maps`` raises."""
    import torch

    if unknown := set(changes or {}) - set(maps.label_names):
        raise ValueError(f"fibres: no tissue {sorted(unknown)}; there are {maps.label_names}")
    merged = with_nuclei({**base, **(changes or {})})
    value = [float(merged.get(name, 0.0)) for name in maps.label_names]
    return torch.tensor(value, dtype=torch.float32, device=maps.pd.device)[maps.labels.long()]


def _pools(maps: TissueMaps, micro: Microstructure) -> tuple[Any, Any, Any, Any, Any]:
    """``(shares (N, h, w), tensors (N, 6, h, w), directions, fractions, axon share)``."""
    import torch

    if not isinstance(maps, TissueMaps) or isinstance(maps, Slab):
        raise ValueError("fibres: needs the TissueMaps of one slice; map it over the slices")
    if maps.diffusion is not None:
        raise ValueError("fibres: these maps already hold a diffusion tensor")
    if not maps.adc_known:
        raise ValueError("fibres need an ADC map, and maps.adc_known is false")
    f = _table(maps, AXON_SHARE, micro.axon_share)
    fibre = f > 0
    directions, fractions = LAYOUTS[micro.layout](maps, micro.seed)
    directions, fractions = strongest(directions, fractions, micro.populations)
    fractions = torch.where(fibre, fractions, 0.0)

    inside = 0.0
    if micro.axon_radius_um is not None and micro.timing is not None:
        inside = cylinder_diffusivity(micro.axon_radius_um, INSIDE, micro.timing)
    # The mean diffusivity of the two pools is the ADC of the maps.
    along = (3 * maps.adc - 2 * f * inside) / (f + (1 - f) * (3 - 2 * f))
    across = torch.stack([torch.full_like(f, inside), along * (1 - f)])
    outer = torch.stack(
        [directions[:, i] * directions[:, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))],
        1,
    )  # fmt: skip
    eye = f.new_tensor([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])[:, None, None]
    # (compartment, population, 6, h, w)
    tensors = across[:, None, None] * eye + (along - across)[:, None, None] * outer
    shares = torch.stack([f, 1 - f])[:, None] * fractions

    low, high, part = _isotropic(maps, micro)
    iso = torch.stack([low, high])[:, None] * eye
    tensors[:, 0] = torch.where(fibre, tensors[:, 0], iso)
    shares[:, 0] = torch.where(fibre, shares[:, 0], torch.stack([part, 1 - part]))
    return shares.flatten(0, 1), tensors.flatten(0, 1), directions, fractions, f


def _isotropic(maps: TissueMaps, micro: Microstructure) -> tuple[Any, Any, Any]:
    """``(D of the first pool, D of the second, share of the first)`` of tissue without fibres."""
    import torch

    spread = (_table(maps, KURTOSIS, micro.kurtosis) / 3).sqrt()
    low, high = maps.adc * (1 - spread), maps.adc * (1 + spread)
    part = torch.full_like(spread, 0.5)
    if not micro.cells or micro.timing is None:
        return low, high, part
    timing = micro.timing
    d = {k: sphere_diffusivity(radius, INSIDE, timing) for k, (_, radius) in micro.cells.items()}
    held = _table(maps, {}, d)
    share = _table(maps, {}, {k: v[0] for k, v in micro.cells.items()})
    rest = (maps.adc - share * held) / (1 - share)
    if bool(((share > 0) & (maps.pd > 0) & (rest <= 0)).any()):
        raise ValueError(
            "fibres: water in cells diffuses faster than the ADC of their tissue; give smaller cells "
            "or a smaller share"
        )
    has = share > 0
    return torch.where(has, held, low), torch.where(has, rest, high), torch.where(has, share, part)


def fibre_pools(maps: TissueMaps, micro: Microstructure | None = None) -> Slab:
    """The pools of one slice as a Slab for ``scan``, each with its diffusion tensor. Apply it last: the
    other patient operations refuse the result, and ``play`` takes ``spin_compartments.fibre_compartments`` instead. A scan costs one scan per pool, six for
    three populations."""
    import torch

    micro = micro or Microstructure()
    shares, tensors, _, _, _ = _pools(maps, micro)
    used = ((shares > 0) & (maps.pd > 0)).flatten(1).any(1).tolist()
    keep = [i for i, u in enumerate(used) if u] or [0]
    note = {**maps.record, "pools": "fibres", "fibres": _note(micro), "simulated": "SIMULATED"}
    return slab([
        # A Slab adds the mean of its layers, so each pool carries that many times its share.
        replace(
            maps, pd=len(keep) * shares[i] * maps.pd, diffusion=tensors[i].contiguous(), record=note,
            adc=torch.stack([tensors[i, q] for q in range(3)]).mean(0),
        )
        for i in keep
    ])  # fmt: skip


def _note(micro: Microstructure) -> dict:
    return {
        "layout": micro.layout, "seed": micro.seed, "populations": micro.populations,
        "axon_share": {**AXON_SHARE, **(micro.axon_share or {})},
        "kurtosis": {**KURTOSIS, **(micro.kurtosis or {})}, "axon_radius_um": micro.axon_radius_um,
        "cells": dict(micro.cells or {}), "timing_ms": micro.timing, "values": "assumption",
    }  # fmt: skip


def fibre_adc(maps: TissueMaps, b_tensor: Any, micro: Microstructure | None = None) -> TissueMaps:
    r"""``maps`` whose ADC is the apparent one of the pools at ``b_tensor`` ``(3, 3)`` s/mm^2 (that of a
    sequence is ``scan(...).b_tensor``): :math:`-\ln S(B)/S(0) / \mathrm{tr} B`, exact at that
    b-tensor only, and usable by ``play``."""
    import torch

    b = [[float(v) for v in row] for row in b_tensor]
    trace = sum(b[i][i] for i in range(3))
    if not (math.isfinite(trace) and trace > 0):
        raise ValueError(f"fibre_adc: b_tensor must be finite and of positive trace, got {b}")
    micro = micro or Microstructure()
    shares, tensors, _, _, _ = _pools(maps, micro)
    signal = sum(
        s.double() * torch.exp(-decay_exponent(replace(maps, diffusion=t), trace, b))
        for s, t in zip(shares, tensors, strict=True)
    )
    note = {**maps.record, "fibre_adc": {**_note(micro), "b_tensor": b}}
    return replace(maps, adc=(-torch.log(signal) / trace).to(maps.adc), record=note)


def fibre_truth(maps: TissueMaps, micro: Microstructure | None = None) -> FibreTruth:
    """The truth of :func:`fibre_pools` with the same arguments."""
    import torch

    from spectramr_io.diffusion.sphere import hemisphere

    shares, tensors, directions, fractions, f = _pools(maps, micro or Microstructure())
    mean = (shares[:, None] * tensors).sum(0)
    md = mean[:3].mean(0)
    size = (mean[:3] ** 2).sum(0) + 2 * (mean[3:] ** 2).sum(0)
    fa = (1.5 * (size - 3 * md**2).clamp_min(0) / size.clamp_min(1e-30)).sqrt()
    n = torch.as_tensor(hemisphere(_DIRECTIONS), dtype=torch.float32, device=maps.pd.device)
    x, y, z = n.unbind(1)
    weight = torch.stack([x * x, y * y, z * z, 2 * x * y, 2 * x * z, 2 * y * z], 1)
    mk = torch.zeros_like(md)
    for part in weight.split(16):
        with exact_products(tensors):
            d = torch.einsum("mq,pqyx->pmyx", part, tensors)
        first = (shares[:, None] * d).sum(0)
        second = (shares[:, None] * d**2).sum(0)
        mk += (3 * (second / first.clamp_min(1e-12) ** 2 - 1)).clamp_min(0).sum(0)
    return FibreTruth(
        directions * (fractions > 0)[:, None], fractions, f, fa, md,
        torch.where(md > 0, mk / _DIRECTIONS, 0.0),
    )  # fmt: skip
