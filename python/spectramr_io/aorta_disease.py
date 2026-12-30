"""Diseases of the aorta: aneurysm, dissection, coarctation and a narrow or two-leaflet valve, in the anatomy and in the flow. SIMULATED.

:func:`diseased_aorta` changes a healthy net (``aorta_anatomy.thoracic_net``, ``whole_aorta_net`` or, for an aneurysm of the abdomen,
``vessel_anatomy.aortic_net``) by one row of :data:`DISEASES` at a ``severity`` from 0 to 1. :func:`paint_aorta` puts it into the layers and
:func:`aorta_flow` gives its flow. What each severity means is an ASSUMPTION unless a source is named:

* ``ascending_aneurysm``: a spindle of 40 to 65 mm in the ascending aorta, that bulges to the front and the right.
* ``abdominal_aneurysm``: a spindle of 30 to 70 mm between the renal and the iliac arteries, with clot on the wall around a lumen of 24 to 38 mm.
* ``dissection_a``, ``dissection_b``: a flap from the ascending aorta, or from behind the left subclavian artery, down to the diaphragm, with
  a tear at either end. The false lumen takes 45 to 70 % of the section (69 % at abdominal levels in 16 people, from the areas in Liu 2018,
  doi:10.1038/s41598-018-27249-9). The flap does not move. :data:`TEARS` sets how the lumens share the flow, chosen so that they come out as in
  those people: a fast true lumen, and a slow false one with a third of the flow or less that runs back between the beats.
* ``coarctation``: the isthmus narrowed by 35 to 58 % of its diameter; above a severity of 0.5 two collateral arteries pass it.
* ``valve_stenosis``: an opening of 45 down to 20 % of the ring, some 210 to 94 mm2 in a man. ``bicuspid_valve``: one of 60 to 30 % whose
  jet runs to the outer wall.

The flow at the free ends keeps its shares: the heart and the organs do not answer to the disease. T1 and T2 of the flap and the clot are ASSUMPTIONS at 3 T.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from spectramr_io.aorta_anatomy import landmarks_mm, paint_in_chest
from spectramr_io.aortic_streams import ValveJet
from spectramr_io.net_volume import net_cells, stack_grid
from spectramr_io.tissue_ops import fill
from spectramr_io.vessel_anatomy import paint_in_abdomen
from spectramr_io.vessel_flap import Flap
from spectramr_io.vessel_flow import Jet
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_volume import _checked, vessel_flow

__all__ = [
    "DISEASES", "TEARS", "WALL_VALUES", "DiseasedAorta", "aorta_flow", "diseased_aorta", "paint_aorta", "paint_wall", "with_spindle",
]  # fmt: skip

#: T1 and T2 in ms, PD and ADC in mm^2/s at 3 T. ASSUMPTIONS.
WALL_VALUES = {
    "aortic_flap": {"t1_ms": 1100.0, "t2_ms": 45.0, "pd": 0.75, "adc": 1.3e-3, "ppm": 0.0},
    "aortic_clot": {"t1_ms": 1150.0, "t2_ms": 60.0, "pd": 0.80, "adc": 1.0e-3, "ppm": 0.0},
    "pulmonary_clot": {"t1_ms": 1150.0, "t2_ms": 60.0, "pd": 0.80, "adc": 1.0e-3, "ppm": 0.0},
}
#: ``Flap.tear_loss_mm`` and ``Flap.swing`` of a dissection. ASSUMPTIONS, chosen on the flows of Liu 2018, table 3.
TEARS = {"tear_loss_mm": 400.0, "swing": 0.5}
#: Height in the thorax down to which a dissection reaches, mm.
FLOOR_MM = -110.0


@dataclass(frozen=True, eq=False)
class DiseasedAorta:
    """The ``net`` of a sick aorta, the ``streams`` that ``with_exchange`` adds to its flow, ``outer`` the net out to the wall where clot
    lies between it and the lumen, and what the ``record`` says."""

    net: VesselNet
    streams: tuple[Any, ...] = ()
    outer: VesselNet | None = None
    record: dict = field(default_factory=dict)


def with_spindle(
    net: VesselNet, at_mm: float, diameter_mm: float, length_mm: float, towards: tuple[float, float, float] = (0.0, 0.0, 0.0),
    part: str = "aorta",
) -> VesselNet:  # fmt: skip
    """``net`` whose ``part`` widens to ``diameter_mm`` at the place ``at_mm`` over ``length_mm``. Its axis goes ``towards`` a side
    ``(x, y, z)`` by what the radius gains, times the length of that vector. The other parts are pushed aside with its wall."""
    path = net.parts[part]
    s, at, _ = path.dense(2.0)
    more = diameter_mm / 2 - path.radius_mm * float(path.scale_at(at_mm))
    if not more > 0 or not 0 < at_mm < s[-1] or not length_mm > 0:
        raise ValueError(
            f"with_spindle: a spindle in {part!r} at {at_mm:.0f} mm must be wider than the vessel there "
            f"({diameter_mm - 2 * more:.1f} mm) and lie in its {s[-1]:.0f} mm, got {diameter_mm:g} mm"
        )
    bump = np.cos(math.pi / 2 * np.clip((s - at_mm) * 2 / length_mm, -1, 1)) ** 2
    move = (more * bump)[:, None] * np.asarray(towards, dtype=np.float64)
    parts = dict(net.parts)
    for name, other in net.parts.items():
        gap = other.points_mm[:, None] - at
        near = np.linalg.norm(gap, axis=2).argmin(1)
        off = gap[np.arange(len(near)), near]
        # What begins on the axis moves with it.
        out = off / np.maximum(np.linalg.norm(off, axis=1), path.radius_mm)[:, None]
        parts[name] = replace(other, points_mm=other.points_mm + move[near] + (more * bump)[near, None] * out)
    parts[part] = Path(at + move, path.radius_mm, path.scale_at(s) + more * bump / path.radius_mm)
    return replace(net, parts=parts)


def _between(severity: float, low: float, high: float) -> float:
    return low + (high - low) * severity


def _ascending(net: VesselNet, severity: float) -> DiseasedAorta:
    wide, place = _between(severity, 40.0, 65.0), landmarks_mm(net.parts["aorta"])["ascending"]
    out = with_spindle(net, place, wide, 90.0, (-0.45, -0.35, 0.0))
    return DiseasedAorta(out, record={"diameter_mm": wide, "at_mm": place})


def _abdominal(net: VesselNet, severity: float) -> DiseasedAorta:
    if not {"renal_left", "iliac_left"} <= set(net.parts):
        raise ValueError("abdominal_aneurysm: needs the aorta of an abdomen, aortic_net or whole_aorta_net")
    here = {a: at for a, _, b, at in net.joins() if b == "aorta"}
    top = max(here["renal_left"], here["renal_right"])
    bottom = min(here["iliac_left"], here["iliac_right"])
    wide, open_ = _between(severity, 30.0, 70.0), _between(severity, 24.0, 38.0)
    at, length = 0.5 * (top + bottom), bottom - top
    side = (0.45, -0.6, 0.0)
    inner, outer = (with_spindle(net, at, d, length, side) for d in (open_, wide))
    inner = replace(inner, parts={**outer.parts, "aorta": inner.parts["aorta"]})
    said = {"diameter_mm": wide, "lumen_mm": open_, "at_mm": at, "length_mm": length}
    return DiseasedAorta(inner, outer=outer, record=said)


def _dissection(kind: str) -> Callable[[VesselNet, float], DiseasedAorta]:
    def build(net: VesselNet, severity: float) -> DiseasedAorta:
        path = net.parts["aorta"]
        mark, share = landmarks_mm(path), _between(severity, 0.45, 0.7)
        start = mark["junction"] + 6.0 if kind == "A" else mark["isthmus"] + 6.0
        s, at, _ = path.dense(0.5)
        end = float(s[at[:, 2] > FLOOR_MM][-1])
        # The first tear lies where the flap leaves the wall, so that blood enters before the true lumen is narrow.
        tear = _between(severity, 16.0, 22.0)
        tears = ((start + 0.6 * tear, tear), (end - 9.0, 14.0))
        angle, turn = (10.0, 50.0) if kind == "A" else (0.0, 40.0)
        flap = Flap("aorta", start, end, share, angle_deg=angle, turn_deg=turn, tears=tears, **TEARS)
        # A dissected aorta is wider than it was.
        way = path.places_mm
        rise = np.clip(np.minimum(way - start, end - way) / 20.0, 0.0, 1.0)
        grown = replace(path, scale=path.scale_at(way) * (1.0 + 0.3 * severity * rise))
        wide = replace(net, parts={**net.parts, "aorta": grown}, flaps=(*net.flaps, flap))
        said = {"type": kind, "false_share": share, "from_mm": start, "to_mm": end, "tears_mm": tears}
        return DiseasedAorta(wide, record=said)

    return build


def _coarctation(net: VesselNet, severity: float) -> DiseasedAorta:
    path, narrow = net.parts["aorta"], _between(severity, 0.35, 0.58)
    place = landmarks_mm(path)["isthmus"]
    jet = Jet("aorta", narrow, centre_mm=place, length_mm=24.0)
    parts, extra = dict(net.parts), []
    if severity > 0.5:
        s, at, _ = path.dense(0.5)
        low = at[int(np.abs(s - place - 55.0).argmin())]
        above = net.parts["subclavian_left"].dense(0.5)[1]
        start = above[len(above) // 2]
        t = np.linspace(0.0, 1.0, 40)[:, None]
        for name, side in (("collateral_outer", (52.0, 28.0)), ("collateral_inner", (24.0, 52.0))):
            pull = 0.5 * (start + low) + [*side, 0.0]
            parts[name] = Path((1 - t) ** 2 * start + 2 * t * (1 - t) * pull + t**2 * low, 2.6)
            extra.append(name)
    said = {"narrowing": narrow, "at_mm": place, "collaterals": extra}
    return DiseasedAorta(replace(net, parts=parts, jets=(*net.jets, jet)), record=said)


def _valve(shares: tuple[float, float], tilt: float) -> Callable[[VesselNet, float], DiseasedAorta]:
    def build(net: VesselNet, severity: float) -> DiseasedAorta:
        path = net.parts["aorta"]
        ring = math.pi * (path.radius_mm * float(path.scale_at(0.0))) ** 2
        opening = _between(severity, *shares) * ring
        jet = ValveJet("aorta", opening, tilt=tilt)
        return DiseasedAorta(net, (jet,), record={"opening_mm2": opening, "tilt": tilt})

    return build


#: ``name: (healthy net, severity) -> DiseasedAorta``.
DISEASES: dict[str, Callable[[VesselNet, float], DiseasedAorta]] = {
    "ascending_aneurysm": _ascending,
    "abdominal_aneurysm": _abdominal,
    "dissection_a": _dissection("A"),
    "dissection_b": _dissection("B"),
    "coarctation": _coarctation,
    "valve_stenosis": _valve((0.45, 0.20), 0.0),
    "bicuspid_valve": _valve((0.60, 0.30), 0.9),
}


def diseased_aorta(net: VesselNet, disease: str, severity: float = 0.5) -> DiseasedAorta:
    """``net`` with a row of :data:`DISEASES` at ``severity`` 0 to 1."""
    if disease not in DISEASES:
        raise ValueError(f"diseased_aorta: unknown disease {disease!r}; known: {sorted(DISEASES)}")
    if not 0 <= severity <= 1:
        raise ValueError(f"diseased_aorta: severity must be in [0, 1], got {severity}")
    if "aorta" not in net.parts:
        raise ValueError(f"diseased_aorta: needs a net with an 'aorta', got {sorted(net.parts)}")
    if disease != "abdominal_aneurysm" and "subclavian_left" not in net.parts:
        raise ValueError(f"{disease}: needs the aorta of a thorax, thoracic_net or whole_aorta_net")
    out = DISEASES[disease](net, float(severity))
    said = {"disease": disease, "severity": float(severity), **out.record, "status": "assumption"}
    return replace(out, record=said)


#: The anatomy: the name that its aorta gets, and how a net is painted there.
_HOSTS: dict[str, tuple[str, Callable[[Any, VesselNet], tuple]]] = {
    "thorax": ("thoracic_aorta", lambda layers, net: paint_in_chest(layers, {"thoracic_aorta": net})),
    "abdomen": ("aorta", paint_in_abdomen),
}


def _host(layers: Any) -> tuple[str, Callable[[Any, VesselNet], tuple]]:
    anatomy = layers[0].record.get("anatomy")
    if anatomy not in _HOSTS:
        raise ValueError(f"aorta_disease: no aorta in anatomy {anatomy!r}; known {sorted(_HOSTS)}")
    return _HOSTS[anatomy]


def _marked(layers: tuple, where: Any, tissue: str) -> tuple:
    import torch

    out = []
    for m, own in zip(layers, where, strict=True):
        values = {k: m.pd.new_tensor(v) for k, v in WALL_VALUES[tissue].items()}
        m = fill(m, own, values, tissue)
        out.append(replace(m, lesion=torch.where(own, torch.ones_like(m.lesion), m.lesion)))
    return tuple(out)


def paint_aorta(layers: Any, sick: DiseasedAorta) -> tuple[Any, ...]:
    """``layers`` of a thorax or an abdomen with the aorta of ``sick``: its lumen as blood, its flap and its clot. Their cells are marked in ``lesion``
    and ``record["vessel_diseases"]`` says what there is."""
    layers = _checked(layers)
    return paint_wall(layers, sick, *_host(layers), "aortic_flap" if sick.outer is None else "aortic_clot")


def paint_wall(
    layers: Any, sick: DiseasedAorta, name: str, paint: Callable[[Any, VesselNet], tuple], tissue: str
) -> tuple[Any, ...]:
    """``layers`` with the net of ``sick`` painted by ``paint`` as ``name``, and as ``tissue`` what its healthy lumen holds beside it."""
    import torch

    layers = _checked(layers)
    whole = sick.outer or replace(sick.net, flaps=())
    grid = stack_grid(layers)
    wall = torch.zeros(grid.shape, dtype=torch.bool, device=layers[0].pd.device)
    wall.view(-1)[net_cells(whole, layers)] = True
    wall.view(-1)[net_cells(sick.net, layers)] = False
    painted = paint(layers, sick.net)
    if bool(wall.any()):
        painted = _marked(painted, wall, tissue)
    said = {**sick.record, "wall_ml": float(wall.sum()) * math.prod(grid.size_mm) * 1e-3}
    return tuple(
        replace(m, record={**m.record, "vessel_diseases": {**m.record.get("vessel_diseases", {}), name: said}})
        for m in painted
    )


def aorta_flow(layers: Any, sick: DiseasedAorta, vessel: Any, *, speeds: Any = None, **options: Any) -> Any:
    """The ``vessel_flow`` of ``layers`` painted by :func:`paint_aorta`, with the beat ``vessel`` (``aorta_anatomy.aortic_speeds``) and the streams
    of the disease. ``speeds`` are those of other vessels, such as ``pulmonary_arteries``."""
    from spectramr_io.vessel_separation import with_exchange

    name, _ = _host(_checked(layers))
    options.setdefault("profile", "plug")
    flow = vessel_flow(layers, speeds={**(speeds or {}), name: vessel}, **options)
    for stream in sick.streams:
        flow = with_exchange(flow, layers, sick.net, stream)
    return flow
