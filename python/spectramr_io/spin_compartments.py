r"""The pools of a cell, from the maps of the patient modules, for ``play(..., physics=SpinPhysics(pools=...))``.
SIMULATED.

:func:`exchanging_pools` takes the bound and dissolved pools of ``tissue_pools``, :func:`fibre_compartments` the axons
and the water between them of ``tissue_fibres``, :func:`perfused_pools` the capillary blood of ``tissue_flow.ivim`` and
:func:`tensor_pool` one diffusion tensor per cell. Another tissue is a ``spin_physics.CellPools`` of its own.

Two pools of shares :math:`p_1, p_2` that water leaves after the residence times :math:`\tau_1, \tau_2` are in
equilibrium for :math:`p_1/\tau_1 = p_2/\tau_2`: one time gives the other.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.dispatch import exact_products
from spectramr_io.spin_physics import BoundPool, CellPools

__all__ = [
    "exchanging_pools",
    "fibre_compartments",
    "perfused_pools",
    "tensor_pool",
    "watson_angles",
]

#: Rings and directions on each that a dispersed population is played as.
_RINGS, _ROUND = 3, 4


def _two_way(share: Any, from_: int, to: int, residence_ms: float | None) -> Any:
    """``rate`` ``(P, P, h, w)`` of two pools that exchange, ``residence_ms`` the time in the first; None: none."""
    import torch

    if residence_ms is None:
        return None
    if not (math.isfinite(residence_ms) and residence_ms > 0):
        raise ValueError(
            f"spin_compartments: a residence time must be positive, got {residence_ms}"
        )
    rate = share.new_zeros((len(share), len(share), *share.shape[1:]))
    both = (share[from_] > 0) & (share[to] > 0)
    out = torch.where(both, 1e3 / residence_ms, 0.0)
    rate[from_, to] = out
    rate[to, from_] = out * share[from_] / torch.where(both, share[to], 1.0)
    return rate


def exchanging_pools(maps: Any, pools: Any) -> CellPools:
    """Water, the bound pool and every line of the solutes of ``pools``, a ``tissue_pools.TissuePools``. ``pd`` stays the
    protons of water, and the T1 of ``maps`` the one that is observed: that of water alone follows from it, as in
    ``saturation_scan``. T2 of ``maps`` is that of water; the bound pool takes none of its transverse magnetisation."""
    import torch

    if float(pools.field_t) != float(maps.field_t):
        raise ValueError(
            f"exchanging_pools: the pools are of {pools.field_t} T, the maps of {maps.field_t} T"
        )
    rows = pools.by_line().double()
    if rows.shape[1:] != maps.pd.shape or rows.device != maps.pd.device:
        raise ValueError("exchanging_pools: the pools must lie on the grid and device of the maps")
    lines = [(s.t1_ms, s.t2_ms, ppm) for s in pools.solutes.values() for ppm in s.positions]
    one = torch.ones_like(rows[0])
    share = torch.stack([one, rows[0], *rows[4::2]])
    back = torch.stack([0 * one, rows[1], *rows[5::2]])  # from each pool to water
    t1 = torch.stack([one, pools.bound_t1_ms * one, *(v[0] * one for v in lines)])
    seen = 1.0 / maps.t1_ms.double()
    gap = 1.0 / t1[1:] - seen
    linked = (share[1:] * back[1:] > 0) & (maps.pd > 0)
    if bool((linked & (gap + 1e-3 * back[1:] <= 0)).any()):
        raise ValueError("exchanging_pools: a pool relaxes too slowly for the T1 that is observed")
    met = gap + 1e-3 * back[1:]
    loss = torch.where(
        linked, share[1:] * 1e-3 * back[1:] * gap / torch.where(linked, met, 1.0), 0.0
    )
    own = seen - loss.sum(0)
    if bool(((own <= 0) & (maps.pd > 0)).any()):
        raise ValueError(
            "exchanging_pools: the T1 that is observed is longer than these pools allow"
        )
    t1[0] = 1.0 / torch.where(own > 0, own, seen)
    t2 = torch.stack(
        [maps.t2_ms.double(), 1e-3 * rows[2].clamp_min(1e-3), *(v[1] * one for v in lines)]
    )
    count = len(share)
    rate = share.new_zeros((count, count, *maps.pd.shape))
    rate[1:, 0] = back[1:]
    rate[0, 1:] = back[1:] * share[1:]
    d = maps.adc.double() if maps.adc_known else 0 * one
    diffusion = share.new_zeros((1, count, 6, *maps.pd.shape))
    diffusion[:, :, :3] = d
    return CellPools(
        share=share, t1_ms=t1, t2_ms=t2, shift_ppm=(0.0, 0.0, *(v[2] for v in lines)), rate=rate, diffusion=diffusion,
        bound=BoundPool(1, rows[2], rows[3], pools.lineshape),
        record={**pools.record, "kind": "exchanging_pools", "simulated": "SIMULATED"},
    )  # fmt: skip


def watson_angles(dispersion: float) -> tuple[np.ndarray, np.ndarray]:
    r"""``(cosine, azimuth)`` of the directions, of equal weight, that stand for a Watson distribution
    :math:`e^{\kappa\cos^2\theta}` about an axis; ``dispersion`` is the orientation dispersion index
    :math:`\frac{2}{\pi}\arctan(1/\kappa)`, 0 for none. The mean of :math:`\cos^2\theta`, which makes the mean tensor,
    is exact."""
    if not 0 <= dispersion < 1:
        raise ValueError(f"fibre_compartments: dispersion must lie in [0, 1), got {dispersion}")
    if dispersion == 0:
        return np.ones(1), np.zeros(1)
    kappa = 1.0 / math.tan(0.5 * math.pi * dispersion)
    # Away from the axis as 1 - cos: a narrow bundle lies near 0.
    depth = min(1.0, 40.0 / kappa)
    u = 1.0 - (np.arange(200_000) + 0.5) / 200_000 * depth
    density = np.exp(kappa * (u * u - 1.0))
    total = np.cumsum(density)
    second = float((density * u * u).sum() / total[-1])
    at = (np.arange(_RINGS) + 0.5) / _RINGS
    ring = u[np.searchsorted(total / total[-1], at)]
    # The rings keep their order; their spread about the axis is scaled to the exact second moment.
    off = (1.0 - ring**2) * (1.0 - second) / (1.0 - ring**2).mean()
    if off.max() > 1.0:
        off = np.full(_RINGS, 1.0 - second)
    cosine = np.sqrt(1.0 - off)
    turn = (np.arange(_ROUND) + np.arange(_RINGS)[:, None] / _RINGS) * 2 * math.pi / _ROUND
    return np.repeat(cosine, _ROUND), turn.ravel()


def _dispersed(tensors: Any, directions: Any, dispersion: float) -> Any:
    """``tensors`` ``(C, N, 6, h, w)``, each round its ``directions`` ``(N, 3, h, w)``, for every direction of the
    dispersed population: ``(C, N, M, 6, h, w)``."""
    import torch

    cosine, turn = watson_angles(dispersion)
    if len(cosine) == 1:
        return tensors[:, :, None]
    n = directions.double()
    # An axis across: from the smallest component of the direction.
    helper = torch.zeros_like(n).scatter_(1, n.abs().argmin(1, keepdim=True), 1.0)
    e1 = torch.linalg.cross(n, helper, dim=1)
    e1 = e1 / e1.norm(dim=1, keepdim=True).clamp_min(1e-12)
    e2 = torch.linalg.cross(n, e1, dim=1)
    sine = np.sqrt(1.0 - cosine**2)
    m = torch.stack(
        [
            c * n + s * (math.cos(a) * e1 + math.sin(a) * e2)
            for c, s, a in zip(cosine, sine, turn, strict=True)
        ],
        1,
    )
    pairs = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))
    outer = lambda v: torch.stack([v[..., a, :, :] * v[..., b, :, :] for a, b in pairs], -3)  # noqa: E731
    trace = tensors[:, :, :3].sum(2)
    row = torch.stack([(1.0 if a == b else 2.0) * n[:, a] * n[:, b] for a, b in pairs], 1)
    along = (row * tensors).sum(2)
    across = 0.5 * (trace - along)
    eye = tensors.new_tensor([1.0, 1, 1, 0, 0, 0])[:, None, None]
    return across[:, :, None, None] * eye + (along - across)[:, :, None, None] * outer(m)


def fibre_compartments(
    maps: Any, micro: Any = None, *, residence_ms: float | None = None, dispersion: float = 0.0,
    t1_ms: tuple[float, float] | None = None, t2_ms: tuple[float, float] | None = None,
) -> CellPools:  # fmt: skip
    """The tissue of ``tissue_fibres.fibre_pools``: in every population of fibres the water in axons and that between them
    (in other tissue its two isotropic pools). ``residence_ms`` is the time water stays in an axon before it exchanges
    with that outside of its own population; None: it stays. ``dispersion`` is the orientation dispersion index of a population.
    ``t1_ms`` and ``t2_ms`` ``(inside, outside)`` are for tissue with fibres, in place of those of ``maps``."""
    import torch

    from spectramr_io.tissue_fibres import Microstructure, _note, _pools

    micro = micro or Microstructure()
    shares, tensors, directions, _, axon = _pools(maps, micro)
    shares, tensors = shares.double().unflatten(0, (2, -1)), tensors.double().unflatten(0, (2, -1))
    fibre = axon > 0
    # Both compartments of a population have the same direction and the same split in a cell.
    families = shares.sum(0)
    split = shares[:, 0] / torch.where(families[0] > 0, families[0], 1.0)
    split = torch.where(families[0] > 0, split, 0.5)
    spread = _dispersed(tensors, directions, dispersion)
    if dispersion:
        spread = torch.where(fibre, spread, tensors[:, :, None])
    count = spread.shape[2]
    families = (families[:, None] / count).expand(-1, count, -1, -1).flatten(0, 1)

    def of_compartments(name: str, given: tuple[float, float] | None, own: Any) -> Any:
        if given is None:
            return own.double().expand(2, -1, -1).clone()
        if len(given) != 2 or not all(math.isfinite(v) and v > 0 for v in given):
            raise ValueError(f"fibre_compartments: {name} must be two positive times, got {given}")
        return torch.stack([torch.where(fibre, float(v), own.double()) for v in given])

    rate = _two_way(split, 0, 1, residence_ms)
    if rate is not None:
        rate = rate * fibre
    return CellPools(
        share=split, t1_ms=of_compartments("t1_ms", t1_ms, maps.t1_ms), t2_ms=of_compartments("t2_ms", t2_ms, maps.t2_ms),
        rate=rate, diffusion=spread.movedim(0, 2).flatten(0, 1), families=families,
        record={**_note(micro), "kind": "fibre_compartments", "residence_ms": residence_ms, "dispersion": dispersion,
                "t1_ms": t1_ms, "t2_ms": t2_ms, "simulated": "SIMULATED"},
    )  # fmt: skip


def perfused_pools(
    maps: Any, *, fraction: Any = None, d_star: float | None = None, t1_ms: float | None = None,
    t2_ms: float | None = None, residence_ms: float | None = None,
) -> CellPools:  # fmt: skip
    """Tissue and the blood of its capillaries, as ``tissue_flow.ivim`` takes them. ``t1_ms`` and ``t2_ms`` are those of the
    blood (None: of the tissue), ``residence_ms`` the time its water stays in the capillary (None: it stays)."""
    import torch

    from spectramr_io.tissue_flow import D_STAR, _d_star, _fraction

    if not maps.adc_known:
        raise ValueError("perfused_pools needs an ADC map, and maps.adc_known is false")
    f, d = _fraction(maps, fraction).double(), _d_star(D_STAR if d_star is None else d_star)
    share = torch.stack([1.0 - f, f])
    times = [
        torch.stack(
            [own.double(), own.double() if given is None else torch.full_like(f, float(given))]
        )
        for own, given in ((maps.t1_ms, t1_ms), (maps.t2_ms, t2_ms))
    ]
    diffusion = f.new_zeros((1, 2, 6, *f.shape))
    diffusion[0, 0, :3], diffusion[0, 1, :3] = maps.adc.double(), d
    record = {
        "kind": "perfused_pools", "d_star": d, "t1_ms": t1_ms, "t2_ms": t2_ms, "residence_ms": residence_ms,
        "fraction": "assumption" if fraction is None else "given", "simulated": "SIMULATED",
    }  # fmt: skip
    return CellPools(
        share=share, t1_ms=times[0], t2_ms=times[1], rate=_two_way(share, 1, 0, residence_ms), diffusion=diffusion,
        record=record,
    )  # fmt: skip


def tensor_pool(maps: Any, tensor: Any = None) -> CellPools:
    """One pool with a diffusion tensor: ``tensor`` as ``tissue_micro.diffusion_tensor`` gives it ``(h, w, 3, 3)``, or
    that of ``maps.diffusion``. Give ``play`` the maps without it."""
    import torch

    if tensor is None:
        if maps.diffusion is None:
            raise ValueError("tensor_pool: these maps hold no diffusion tensor; give one")
        rows = maps.diffusion.double()
    else:
        if tuple(tensor.shape) != (*maps.pd.shape, 3, 3):
            raise ValueError(
                f"tensor_pool: tensor must be {(*maps.pd.shape, 3, 3)}, got {tuple(tensor.shape)}"
            )
        with exact_products(tensor):
            rows = torch.stack(
                [tensor[..., a, b] for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
            ).double()
    return CellPools(
        share=torch.ones_like(maps.pd)[None].double(), t1_ms=maps.t1_ms[None], t2_ms=maps.t2_ms[None],
        diffusion=rows[None, None], record={"kind": "tensor_pool", "simulated": "SIMULATED"},
    )  # fmt: skip


def tensor_physics(layers: Any) -> Any:
    """What a play of ``layers`` that hold a diffusion tensor takes for one given no ``physics``."""
    import torch

    from spectramr_io.spin_physics import SpinPhysics

    def isotropic(m: Any) -> Any:
        d = m.adc if m.adc_known else 0 * m.adc
        return torch.stack([d, d, d, 0 * d, 0 * d, 0 * d])

    return SpinPhysics(pools=tuple(
        tensor_pool(replace(m, diffusion=isotropic(m)) if m.diffusion is None else m) for m in layers
    ))  # fmt: skip
