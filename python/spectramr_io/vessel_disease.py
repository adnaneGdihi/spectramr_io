"""Diseases of arteries in a net of vessels: a saccular aneurysm and an atherosclerotic plaque. SIMULATED.

**Aneurysm.** :func:`with_aneurysm` adds a ball, open to an artery through a neck, to a ``VesselNet``; the flow
of the net then runs into it and turns slowly there, as far as the flow of ``vessel_net``, which has no inertia,
can say: no jet strikes the dome and no vortex forms. Sizes: maximum diameter 6.29 +- 4.63 mm, neck 3.66 +-
1.37 mm in 446 people with an unruptured one (Hackett 2023, doi:10.3389/fsurg.2023.1148274), drawn log-normal,
cut at :data:`~spectramr_io.vessel_anatomy.SPREAD` standard deviations.

**Plaque.** A ``Jet`` narrows the lumen of a net; the drawn vessel then ends at the narrow wall and the
tissue behind it is what lay there before. :func:`paint_diseased_net` fills the space with plaque, further
outwards by a share of the wall that grew out, with a lipid core under a fibrous cap and a rim of calcium.
The lumen stays round and in the middle of the vessel; real plaques are often to one side. All of it is an ASSUMPTION; the T2
of the lipid core lies below the 42 ms that sets lipid apart in doi:10.1186/1532-429X-18-S1-W10.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.net_volume import paint_nets, stack_grid
from spectramr_io.tissue_ops import fill
from spectramr_io.vessel_anatomy import SPREAD
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_net import VesselNet, lumen, make_lumen
from spectramr_io.vessel_path import Path

__all__ = ["PLAQUE_VALUES", "SITES", "Plaque", "paint_diseased_net", "with_aneurysm"]

#: Places of an aneurysm on the circle of Willis: the share of the way along the part, and where it points.
SITES: dict[str, tuple[float, tuple[float, float, float]]] = {
    "communicating": (0.5, (0.0, -0.5, -0.85)),
    "middle_left": (0.5, (0.3, -0.8, 0.5)),
    "middle_right": (0.5, (-0.3, -0.8, 0.5)),
    "carotid_left": (0.8, (0.5, 0.85, 0.0)),
    "carotid_right": (0.8, (-0.5, 0.85, 0.0)),
    "basilar": (1.0, (0.0, 0.0, 1.0)),
}
#: Diameter of the sac and width of the neck, mean and standard deviation, mm.
_DOME, _NECK = (6.29, 4.63), (3.66, 1.37)

#: T1 and T2 in ms, PD and ADC in mm^2/s of the parts of a plaque at 3 T. ASSUMPTIONS.
PLAQUE_VALUES = {
    "plaque_fibrous": {"t1_ms": 1000.0, "t2_ms": 55.0, "pd": 0.75, "adc": 1.4e-3, "ppm": 0.0},
    "plaque_lipid": {"t1_ms": 900.0, "t2_ms": 36.0, "pd": 0.70, "adc": 1.0e-3, "ppm": 0.0},
    "plaque_calcium": {"t1_ms": 1000.0, "t2_ms": 1.0, "pd": 0.10, "adc": 0.3e-3, "ppm": 0.0},
}


def _log_normal(seed: int | None, what: str, mean: float, sd: float) -> float:
    if seed is None:
        return mean
    z = np.random.default_rng(_native.derive_seed(int(seed), "vessel_disease", [what]))
    spread = math.sqrt(math.log(1 + (sd / mean) ** 2))
    return mean * math.exp(
        spread * float(np.clip(z.standard_normal(), -SPREAD, SPREAD)) - spread**2 / 2
    )


def _apart(path: Path, point: np.ndarray) -> float:
    return float(np.linalg.norm(path.dense(0.2)[1] - point, axis=1).min())


def with_aneurysm(
    net: VesselNet,
    part: str,
    *,
    at_mm: float | None = None,
    direction: Sequence[float] | None = None,
    dome_mm: float | None = None,
    neck_mm: float | None = None,
    seed: int | None = None,
) -> VesselNet:
    """``net`` with a sac on ``part``: the parts ``<part>_neck`` and ``<part>_sac``.

    ``at_mm`` is the place along the part and ``direction`` ``(x, y, z)`` where the sac points; without them,
    those of :data:`SITES`. ``dome_mm`` is the diameter of the sac and ``neck_mm`` the width of its opening:
    the published means, or drawn with ``seed``. A sac that would touch an artery which does not
    join this one is refused."""
    if part not in net.parts:
        raise ValueError(f"with_aneurysm: no part {part!r}; the net has {sorted(net.parts)}")
    if f"{part}_sac" in net.parts:
        raise ValueError(f"with_aneurysm: {part!r} has an aneurysm already")
    if (at_mm is None or direction is None) and part not in SITES:
        raise ValueError(
            f"with_aneurysm: give at_mm and direction for {part!r}; known places: {sorted(SITES)}"
        )
    dome = _log_normal(seed, "dome", *_DOME) if dome_mm is None else float(dome_mm)
    neck = _log_normal(seed, "neck", *_NECK) if neck_mm is None else float(neck_mm)
    if neck_mm is None:
        neck = min(neck, 0.9 * dome)
    if not 0 < neck < dome < 60:
        raise ValueError(f"with_aneurysm: needs 0 < neck < dome < 60 mm, got {neck}, {dome}")
    parent = net.parts[part]
    s, axis, tangent = parent.dense(0.1)
    share, towards = SITES.get(part, (0.0, (0.0, 0.0, 1.0)))
    place = share * s[-1] if at_mm is None else float(at_mm)
    if not 0 <= place <= s[-1]:
        raise ValueError(f"with_aneurysm: at_mm must be in [0, {s[-1]:.1f}], got {place}")
    i = int(np.abs(s - place).argmin())
    way = np.asarray(towards if direction is None else direction, dtype=np.float64)
    if way.shape != (3,) or not np.isfinite(way).all() or not np.linalg.norm(way) > 0:
        raise ValueError(f"with_aneurysm: direction must be a vector (x, y, z), got {direction}")
    way /= np.linalg.norm(way)
    r, half = dome / 2, neck / 2
    point = axis[i]
    # The wall of the artery cuts the ball in a circle as wide as the neck.
    centre = point + way * (parent.radius_mm + math.sqrt(r * r - half * half))
    joined = {b for a, _, b, _ in net.joins() if a == part} | {part}
    for name, other in net.parts.items():
        if name not in joined and _apart(other, centre) < other.radius_mm + r:
            raise ValueError(
                f"with_aneurysm: a sac of {dome:.1f} mm there runs into {name!r}; take a smaller dome_mm or "
                "another direction"
            )
    # Both ends of either path lie in another part, so that neither lets blood in or out.
    aside = 0.3 * parent.radius_mm * tangent[i]
    more = {
        f"{part}_neck": Path([point - aside, centre, point + aside], half),
        f"{part}_sac": Path([centre - 0.2 * half * way, centre + 0.2 * half * way], r),
    }
    return replace(net, parts={**net.parts, **more})


@dataclass(frozen=True)
class Plaque:
    """The plaque of a stenosis. ``outward`` is how far the outer wall has grown out, as a share of the
    radius of the vessel; ``cap_mm`` the thickness of the fibrous cap over the lipid core; ``lipid``
    and ``calcium`` the shares of the way round that each takes; ``angle`` where the lipid begins (radians)."""

    outward: float = 0.15
    cap_mm: float = 0.6
    lipid: float = 0.4
    calcium: float = 0.2
    angle: float = 0.0

    def __post_init__(self) -> None:
        shares = self.lipid >= 0 and self.calcium >= 0 and self.lipid + self.calcium <= 1
        if not shares or not 0 <= self.outward <= 0.5 or not self.cap_mm >= 0:
            raise ValueError(
                "Plaque: needs lipid + calcium in [0, 1], outward in [0, 0.5] and cap_mm of 0 or more, "
                f"got {self}"
            )


def _around(path: Path, points: Any, along: Any) -> Any:
    """The angle in turns ``[0, 1)`` of ``points`` ``(n, 3)`` about the axis at ``along``."""
    import torch

    s, axis, tangent = (torch.as_tensor(v, device=points.device) for v in path.dense(0.2))
    i = torch.searchsorted(s, along).clamp_max(len(s) - 1)
    off, t = points - axis[i], tangent[i]
    helper = torch.zeros_like(t).scatter_(1, t.abs().argmin(1, keepdim=True), 1.0)
    u = torch.linalg.cross(t, helper)
    u = u / u.norm(dim=1, keepdim=True)
    v = torch.linalg.cross(t, u)
    return torch.atan2((off * v).sum(1), (off * u).sum(1)) / (2 * math.pi) % 1.0


def _plaque_cells(net: VesselNet, jet: Jet, plaque: Plaque, layers: Any) -> dict[str, Any]:
    """The flat cells of each part of the plaque at ``jet``, those of the lumen among them."""
    import torch

    grid = stack_grid(layers)
    path = net.parts[jet.vessel]
    grown = path.radius_mm * plaque.outward
    wide = {**net.parts, jet.vessel: replace(path, radius_mm=path.radius_mm + grown)}
    cells = make_lumen(replace(net, parts=wide, jets=()), grid, layers[0].pd.device)
    index = grid.flat(cells.at)
    s = path.dense(0.1)[0][-1]
    centre = s / 2 if jet.centre_mm is None else jet.centre_mm
    u = (cells.along_mm - centre) * 2 / jet.length_mm
    top = torch.cos(math.pi / 2 * u.clamp(-1, 1)) ** 2
    own = (index >= 0) & (cells.part == list(net.parts).index(jet.vessel)) & (u.abs() < 1)
    own &= cells.depth_mm > grown * (1 - top)
    index, top = index[own], top[own]
    radius = path.radius_mm + grown - cells.depth_mm[own]
    inner = path.radius_mm * (1 - jet.narrowing * top)
    outer = path.radius_mm + grown * top
    first, size = (cells.depth_mm.new_tensor(v) for v in (grid.first_mm, grid.size_mm))
    points = first + cells.at[own] * size
    turn = (_around(path, points, cells.along_mm[own]) - plaque.angle / (2 * math.pi)) % 1.0
    deep = (radius - inner) / (outer - inner).clamp_min(1e-9)
    lipid = (turn < plaque.lipid) & (radius > inner + plaque.cap_mm) & (deep < 0.85)
    hard = (turn >= plaque.lipid) & (turn < plaque.lipid + plaque.calcium) & (deep > 0.5)
    return {
        "plaque_fibrous": index[~lipid & ~hard],
        "plaque_lipid": index[lipid],
        "plaque_calcium": index[hard],
    }


def paint_diseased_net(
    layers: Any,
    name: str,
    net: VesselNet,
    *,
    plaques: Mapping[str, Plaque] | None = None,
    replaces: Sequence[str] = (),
) -> tuple[Any, ...]:
    """``layers`` with ``net`` as :func:`~spectramr_io.net_volume.paint_nets` paints it, its aneurysms marked in
    ``lesion`` and a plaque at the jet of every part that ``plaques`` names.

    ``record["vessel_diseases"][name]`` holds what is there and its volume in the layers. The values of a plaque are those of 3 T
    at every field."""
    import torch

    plaques = dict(plaques or {})
    jets = {jet.vessel: jet for jet in net.jets}
    if bare := sorted(set(plaques) - set(jets)):
        raise ValueError(
            f"paint_diseased_net: {bare} have a plaque and no stenosis; give the net a Jet there"
        )
    painted = paint_nets(layers, {name: net}, replaces=replaces)
    grid = stack_grid(painted)
    device = painted[0].pd.device
    voxel = math.prod(grid.size_mm)
    blood = painted[0].label_names.index("blood")
    open_ = torch.stack([m.labels == blood for m in painted]).view(-1)
    lesion, said = torch.zeros_like(open_), {}
    if sacs := [n for n in net.parts if n.endswith("_sac")]:
        cells = lumen(net, grid, device)
        index = grid.flat(cells.at)
        for sac in sacs:
            own = index[(cells.part == list(net.parts).index(sac)) & (index >= 0)]
            lesion[own] = True
            said[sac] = {
                "disease": "aneurysm", "dome_mm": 2 * net.parts[sac].radius_mm,
                "neck_mm": 2 * net.parts[sac.removesuffix("_sac") + "_neck"].radius_mm,
                "volume_mm3": len(own) * voxel,
            }  # fmt: skip
    masks: dict[str, Any] = {}
    for part, plaque in plaques.items():
        volume = {}
        for tissue, index in _plaque_cells(net, jets[part], plaque, painted).items():
            index = index[~open_[index]]
            masks.setdefault(tissue, torch.zeros_like(open_))[index] = True
            volume[tissue] = len(index) * voxel
        said[f"{part}_plaque"] = {
            "disease": "plaque", "narrowing": jets[part].narrowing, "plaque": repr(plaque),
            "volume_mm3": volume, "values": "assumption, 3 T",
        }  # fmt: skip
    out = []
    for i, m in enumerate(painted):
        here = lesion.view(grid.shape)[i]
        for tissue, mask in masks.items():
            own = mask.view(grid.shape)[i]
            values = {k: m.pd.new_tensor(v) for k, v in PLAQUE_VALUES[tissue].items()}
            m = fill(m, own, values, tissue)
            here = here | own
        told = {**m.record.get("vessel_diseases", {}), name: said}
        marked = torch.where(here, torch.ones_like(m.lesion), m.lesion)
        out.append(replace(m, lesion=marked, record={**m.record, "vessel_diseases": told}))
    return tuple(out)
