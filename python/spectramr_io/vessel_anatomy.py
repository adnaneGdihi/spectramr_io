"""Nets of vessels of the body: the circle of Willis, the abdominal aorta with its coeliac, superior mesenteric,
renal and common iliac arteries, and a carotid bifurcation. SIMULATED.

Calibres, angles and the division of the flow are published means; their spread between people is drawn, cut
at :data:`SPREAD` standard deviations. The course of every vessel is an ASSUMPTION, as is what says so below. In the
brain and the neck all speeds follow one waveform, so the shares do not change over the beat.

* **Circle of Willis.** Diameters in 867 people: internal carotid 5.1 and 4.8 mm (right, left), first part of the
  anterior cerebral 2.2 and 2.3, anterior communicating 1.5, basilar 3.1, first part of the posterior cerebral 2.1,
  posterior communicating 1.6 and 1.5 (Sci. Rep. 2022, doi:10.1038/s41598-022-21833-w, table 4). Middle cerebral
  3.1 +- 0.4 mm at its origin in CT angiography (Rai 2013, doi:10.1136/neurintsurg-2012-010314). Of the flow
  to the brain each middle cerebral artery takes 21 %, each anterior 12 %, each posterior
  8 %; the basilar brings 20 % and the carotids 72 % (Zarrinkoob 2015, doi:10.1038/jcbfm.2014.241). Speeds:
  275 ml/min in a carotid with a peak of 1.66 times the mean (Ford 2005, doi:10.1088/0967-3334/26/4/013).
* **Aorta.** Common iliac arteries of 11.9 +- 1.8 mm in men, 10.3 +- 1.5 mm in women (Joh 2013,
  doi:10.3349/ymj.2013.54.1.48, as tabulated in doi:10.3390/jcm15020518), 52 degrees apart (interquartile range 46 to
  59; doi:10.3390/jcm13061705); 126 +- 18 mm from the coeliac trunk to the bifurcation
  (doi:10.1007/s00276-024-03502-x), of which the renal arteries leave 30 mm below the trunk (ASSUMPTION, from
  distances in doi:10.21037/qims-2025-aw-2304), and the superior mesenteric artery 15 mm below it (ASSUMPTION; 8.6 mm
  between the two vessels in doi:10.14744/semb.2021.90698). Coeliac trunk of 7.19 +- 1.38 mm in men and 6.60 +- 1.05 in
  women (doi:10.3390/app142412033), superior mesenteric artery of 7.73 +- 1.05 and 6.71 +- 0.96 mm (doi:10.3390/app16094265).
  Renal arteries of 5.5 +- 0.6 mm: ASSUMPTION. Flow: 14 % of the cardiac output to the coeliac trunk, 16 % to the
  mesenteric arteries, 23 % to the kidneys, 13 % to the iliac arteries (doi:10.1038/s41526-024-00348-w, table 1, itself
  a set of assumed values). The waveform of a branch is the half sine of ``Vessel`` with the resistive index
  ``1 - least / largest`` of that artery: 0.71 in the renal arteries of ten people (doi:10.1186/s12968-014-0105-x),
  0.74 and 0.825 in the coeliac and the superior mesenteric one, the middle of the ranges 0.66 to 0.82 and 0.75 to 0.90 in
  doi:10.1016/j.jus.2010.09.002. The aorta below them and the iliac arteries take what is left. Not drawn: the inferior
  mesenteric and the lumbar arteries, and what the coeliac and mesenteric arteries divide into.
* **Carotid bifurcation.** Common carotid 6.1 +- 0.8 mm in women, 6.5 +- 1.0 mm in men (Krejza 2006,
  doi:10.1161/01.STR.0000206440.48756.f7); both branches 0.81 +- 0.06 of it, 48.5 +- 6.3 degrees apart, the internal one
  21.6 +- 6.7 degrees off the axis (young adults, Thomas 2005, doi:10.1161/01.STR.0000185679.62634.0a). Flow 51 to 49
  (doi:10.1038/s41526-024-00348-w, table 1). The bulb at the origin of the internal carotid is not drawn.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from spectramr_io import _native
from spectramr_io.net_volume import erase, paint_nets, stack_grid
from spectramr_io.vessel_flow import Jet, Vessel, _name, _positions, _regions
from spectramr_io.vessel_net import VesselNet, largest_cell_mm
from spectramr_io.vessel_path import Path, cerebral_paths, near_path
from spectramr_io.vessel_volume import _cell, _checked, _heights, paint_vessels

__all__ = [
    "COARSEST_MM", "ORGAN_WAVES", "SPREAD", "add_aortic_branches", "add_carotid_bifurcations", "add_circle_of_willis", "aortic_net", "carotid_net", "coarsest_mm", "paint_in_abdomen",
    "willis_net",
]  # fmt: skip

#: Standard deviations at which a drawn dimension is cut.
SPREAD = 1.5

#: The longest side of a cell, and the thickest layer, that holds each net for every seed and sex, mm: its least
#: diameter over the square root of 3 (``vessel_net.largest_cell_mm``). Communicating arteries, left out where
#: they are finer, do not count.
COARSEST_MM = {"circle_of_willis": 0.86, "aorta": 2.65, "carotid": 2.03}

#: The shape of the beat in the arteries of the abdominal organs: least over largest speed.
ORGAN_WAVES = {
    "coeliac": Vessel(1.0, 1.0 - 0.74, (0, 0, 1)),
    "mesenteric": Vessel(1.0, 1.0 - 0.825, (0, 0, 1)),
    "renal": Vessel(1.0, 1.0 - 0.71, (0, 0, 1)),
}

#: In place of a seed: every dimension at the low end of its spread.
_LEAST: Any = object()


def _draw(seed: Any, what: str) -> Any:
    """``of(mean, sd)``: successive values about ``mean``; the means without a seed."""
    import torch

    if seed is None:
        return lambda mean, sd: mean
    if seed is _LEAST:
        return lambda mean, sd: mean - SPREAD * sd
    g = torch.Generator().manual_seed(_native.derive_seed(int(seed), "vessel_anatomy", [what]))

    def of(mean: float, sd: float) -> float:
        z = float(torch.randn(1, generator=g, dtype=torch.float64))
        return mean + sd * min(max(z, -SPREAD), SPREAD)

    return of


def _bent(points: list, radius: float, step: float = 2.0) -> Path:
    """A path through ``points`` with rounded corners (Chaikin's corner cutting, ends kept)."""
    p = np.asarray(points, dtype=np.float64)
    for _ in range(3):
        cut = np.stack([0.75 * p[:-1] + 0.25 * p[1:], 0.25 * p[:-1] + 0.75 * p[1:]], 1)
        p = np.vstack([p[:1], cut.reshape(-1, 3)[1:-1], p[-1:]])
    return Path(p, radius)


def willis_net(
    semi_axes_mm: Any, seed: int | None = None, *, left_out: tuple[str, ...] = (),
    jets: tuple[Jet, ...] = (),
) -> VesselNet:  # fmt: skip
    """The circle of Willis in a brain with the pial half axes ``(x, y, z)``: ``carotid_``, ``middle_``,
    ``anterior_``, ``posterior_`` and ``communicating_`` ``left`` and ``right``, ``basilar`` and ``communicating``. ``left_out``
    names communicating arteries that this patient lacks."""
    ax, ay, az = semi_axes_mm
    of = _draw(seed, "circle_of_willis")
    spare = ("communicating", "communicating_left", "communicating_right")
    if unknown := sorted(set(left_out) - set(spare)):
        raise ValueError(f"willis_net: only {list(spare)} can be left out, got {unknown}")
    side = 0.2 * ax
    parts: dict[str, Path] = {}
    published = {
        "right": (5.1, 0.7, 2.2, 1.6), "left": (4.8, 0.6, 2.3, 1.5),
    }  # fmt: skip
    for name, sign in (("left", 1.0), ("right", -1.0)):
        carotid, sd, front, _ = published[name]
        parts[f"carotid_{name}"] = Path(
            [[sign * side, -7.0, -0.6 * az], [sign * side, -7.0, -2.0]], of(carotid, sd) / 2
        )
        parts[f"middle_{name}"] = _bent(
            [[sign * side, -7.0, -2.0], [sign * 0.45 * ax, -9.0, 0.0], [sign * (0.68 * ax + 2.5), -7.0, 0.0]],
            of(3.1, 0.4) / 2,
        )  # fmt: skip
        parts[f"anterior_{name}"] = _bent(
            [[sign * side, -7.0, -2.0], [sign * 7.0, -15.0, 0.0], [sign * 2.4, -21.0, 1.0],
             [sign * 2.4, -0.45 * ay, 8.0], [sign * 2.4, -0.45 * ay, 0.8 * az]],
            of(front, 0.4) / 2,
        )  # fmt: skip
    basilar = of(3.1, 0.5) / 2
    parts["basilar"] = Path([[0.0, 15.0, -0.6 * az], [0.0, 12.0, -4.0]], basilar)
    for name, sign in (("left", 1.0), ("right", -1.0)):
        parts[f"posterior_{name}"] = _bent(
            [[0.0, 12.0, -4.0], [sign * 9.0, 12.0, -3.0], [sign * 19.0, 20.0, 0.0],
             [sign * 19.0, 40.0, 3.0], [sign * 12.0, 60.0, 6.0]],
            of(2.1, 0.4) / 2,
        )  # fmt: skip
    # Where the other arteries pass, so that the ends lie on their axes.
    meet = {
        n: _nearest(parts[f"posterior_{n}"], [s * 11.0, 12.0, -3.0])
        for n, s in (("left", 1.0), ("right", -1.0))
    }
    for name, sign in (("left", 1.0), ("right", -1.0)):
        radius = of(published[name][3], 0.4) / 2
        if f"communicating_{name}" not in left_out:
            parts[f"communicating_{name}"] = Path(
                [[sign * side, -7.0, -5.0], meet[name].tolist()], radius
            )
    front = [
        _nearest(parts[f"anterior_{n}"], [s * 2.4, -21.0, 1.0])
        for n, s in (("left", 1.0), ("right", -1.0))
    ]
    radius = of(1.5, 0.4) / 2
    if "communicating" not in left_out:
        parts["communicating"] = Path(front, radius)
    sides = ("left", "right")
    return VesselNet(
        parts, inflow={"carotid_left": 36.0, "carotid_right": 36.0, "basilar": 20.0},
        outflow={f"{n}_{s}": v for n, v in (("middle", 21.0), ("anterior", 12.0), ("posterior", 8.0)) for s in sides},
        jets=jets,
    )  # fmt: skip


def _nearest(path: Path, point: Any) -> np.ndarray:
    """The place on the axis of ``path`` nearest to ``point``."""
    at = path.dense(0.1)[1]
    return at[np.linalg.norm(at - np.asarray(point), axis=1).argmin()]


def add_circle_of_willis(
    layers: Any, *, seed: int | None = None, jets: tuple[Jet, ...] = ()
) -> tuple[Any, ...]:
    """``layers`` of a brain with the net ``circle_of_willis`` and the sagittal sinus. ``seed`` draws the
    calibres (None: the published means). A communicating artery finer than the cells can hold is left out, as
    if this patient lacked it, and named in ``record["vessel_nets_left_out"]``; a finer other artery is refused."""
    from dataclasses import replace

    layers = _checked(layers)
    if layers[0].record.get("anatomy") != "brain":
        raise ValueError("add_circle_of_willis needs a brain")
    axes = layers[0].record["pial_semi_axes_mm"]
    thin = math.sqrt(3) * max(_cell(layers[0]))
    whole = willis_net(axes, seed)
    out = tuple(
        n for n, d in whole.least_mm().items() if n.startswith("communicating") and d < thin
    )
    net = willis_net(axes, seed, left_out=out, jets=jets)
    painted = paint_nets(layers, {"circle_of_willis": net})
    painted = tuple(
        replace(m, record={**m.record, "vessel_nets_left_out": list(out)}) for m in painted
    )
    sinus = cerebral_paths(axes)["sagittal_sinus"]
    y, x = _positions(layers[0])
    if len(near_path(sinus, y, x, _heights(layers), _cell(layers[0]))[0]):
        painted = paint_vessels(painted, {"sagittal_sinus": sinus})
    return painted


def aortic_net(
    size: float = 1.0, seed: int | None = None, *, sex: str = "male", jets: tuple[Jet, ...] = (), legs: float = 13 / 66
) -> VesselNet:  # fmt: skip
    """The abdominal aorta where the abdomen of a patient of ``body_size`` ``size`` draws it, with ``coeliac``,
    ``mesenteric``, ``renal_left``, ``renal_right``, ``iliac_left`` and ``iliac_right``. The iliac arteries begin about
    95 mm below the renal ones. These take ``legs`` of the flow, by default an
    ASSUMPTION for the smaller flow of this net alone; ``aorta_anatomy.LEGS`` has the measured shares. The arteries of the organs have the :data:`ORGAN_WAVES`."""
    known = {"male": (11.9, 1.8), "female": (10.3, 1.5)}
    organs = {
        "coeliac": {"male": (7.19, 1.38), "female": (6.60, 1.05)},
        "mesenteric": {"male": (7.73, 1.05), "female": (6.71, 0.96)},
    }
    if sex not in known:
        raise ValueError(f"aortic_net: sex {sex!r} is not one of {sorted(known)}")
    if not 0.0 < legs < 1.0:
        raise ValueError(f"aortic_net: legs {legs} must lie between 0 and 1")
    of = _draw(seed, "aorta")
    origin = 12.0
    fork = origin + 30.0 - of(126.0, 18.0)
    half = math.radians(of(52.3, 9.8) / 2)
    parts = {"aorta": Path([[9.0, 18.0, 160.0], [9.0, 18.0, fork]], 9.0)}
    for name, sign in (("left", 1.0), ("right", -1.0)):
        end = [sign * (62.0 * size - 16.0), 34.0, 2.0]
        course = (
            [[9.0, 18.0, origin], [20.0, 24.0, origin - 2.0], end]
            if sign > 0 else [[9.0, 18.0, origin], [6.0, 33.0, origin - 1.0], [-26.0, 35.5, origin - 5.0], end]
        )  # fmt: skip
        parts[f"renal_{name}"] = _bent(course, of(5.5, 0.6) / 2)
    for name, sign in (("left", 1.0), ("right", -1.0)):
        along = np.array([sign * math.sin(half), 0.0, -math.cos(half)])
        start = np.array([9.0, 18.0, fork + 2.0])
        parts[f"iliac_{name}"] = Path([start, start + 60.0 * along], of(*known[sex]) / 2)
    front, wide = {
        "coeliac": [[9.0, 18.0, origin + 30.0], [9.0, 4.0, origin + 29.0], [9.0, -12.0, origin + 25.0]],
        "mesenteric": [
            [9.0, 18.0, origin + 15.0], [9.0, 3.0, origin + 11.0], [8.0, -8.0, origin - 4.0],
            [6.0, -12.0, origin - 24.0], [4.0, -12.0, origin - 52.0],
        ],
    }, _draw(seed, "aorta_organs")  # fmt: skip
    for name, course in front.items():
        parts[name] = _bent(course, wide(*organs[name][sex]) / 2)
    shares = {"coeliac": 14.0, "mesenteric": 16.0, "renal_left": 11.5, "renal_right": 11.5}
    waves = {n: ORGAN_WAVES[n.split("_")[0]] for n in shares}
    each = sum(shares.values()) * legs / (1.0 - legs) / 2
    shares |= {"iliac_left": each, "iliac_right": each}
    return VesselNet(parts, outflow=shares, jets=jets, waves=waves)


def add_aortic_branches(
    layers: Any, *, seed: int | None = None, sex: str = "male", jets: tuple[Jet, ...] = ()
) -> tuple[Any, ...]:
    """``layers`` of an abdomen whose aorta is the net ``aorta`` of :func:`aortic_net`."""
    layers = _checked(layers)
    record = layers[0].record
    if record.get("anatomy") != "abdomen":
        raise ValueError("add_aortic_branches needs an abdomen")
    net = aortic_net(float(record.get("body_size", 1.0)), seed, sex=sex, jets=jets)
    return paint_in_abdomen(layers, net)


def paint_in_abdomen(layers: Any, net: VesselNet) -> tuple[Any, ...]:
    """``layers`` of an abdomen with ``net`` as its ``aorta``. Below the bifurcation the drawn vena cava ends as well: the
    iliac veins are not drawn."""
    import torch

    layers = _checked(layers)
    fork = float(net.parts["aorta"].points_mm[-1, 2])
    code = layers[0].label_names.index("blood")
    y, x = _positions(layers[0])
    gone = torch.zeros(stack_grid(layers).shape, dtype=torch.bool, device=y.device)
    for i, z in enumerate(_heights(layers)):
        for region in _regions(layers[i].labels == code) if z < fork + 5.0 else ():
            if _name(layers[i], region, y, x) == "vena_cava":
                gone[i] |= region
    return paint_nets(erase(layers, gone), {"aorta": net}, replaces=("aorta",))


def carotid_net(
    fork_mm: Any, seed: int | None = None, *, sex: str = "male", internal: float = 1.0,
    jets: tuple[Jet, ...] = (), turn_deg: float = 0.0,
) -> VesselNet:  # fmt: skip
    """A carotid bifurcation at ``fork_mm`` ``(x, y, z)``: ``common`` from below, ``internal`` to the side ``internal``
    (+1 or -1) of x and ``external`` to the other. ``turn_deg`` turns the plane of the fork about z, from x
    towards y. :func:`add_carotid_bifurcations` puts it into a neck; in layers of your own paint it as
    ``common_carotid``."""
    known = {"male": (6.52, 0.98), "female": (6.10, 0.80)}
    if sex not in known or internal not in (1.0, -1.0):
        raise ValueError(f"carotid_net: sex must be one of {sorted(known)} and internal 1 or -1")
    of, fork = _draw(seed, "carotid"), np.asarray(fork_mm, dtype=np.float64)
    common = of(*known[sex]) / 2
    ratio, both = of(0.81, 0.06), of(48.5, 6.3)
    inner = of(21.6, 6.7)
    parts = {"common": Path([fork - [0.0, 0.0, 60.0], fork], common)}
    along, across = math.cos(math.radians(turn_deg)), math.sin(math.radians(turn_deg))
    for name, angle, sign, share in (
        ("internal", inner, internal, ratio),
        ("external", both - inner, -internal, of(0.81, 0.06)),
    ):
        a = math.radians(angle)
        out = sign * math.sin(a)
        side = np.array([out * along, out * across, math.cos(a)])
        parts[name] = _bent(
            [fork, fork + 20.0 * side, fork + 20.0 * side + [0.0, 0.0, 40.0]], share * common
        )
    return VesselNet(parts, outflow={"internal": 51.0, "external": 49.0}, jets=jets)


def add_carotid_bifurcations(
    layers: Any, *, seed: int | None = None, sex: str = "male", fork_mm: float = 0.0,
    jets: Mapping[str, tuple[Jet, ...]] | None = None,
) -> tuple[Any, ...]:  # fmt: skip
    """``layers`` of a neck whose carotid arteries are the nets ``carotid_left`` and ``carotid_right`` of
    :func:`carotid_net`, forking at the height ``fork_mm``. The internal branch runs behind the external one, away from
    the jugular vein (ASSUMPTION). ``jets`` maps the name of a net to its stenoses."""
    layers = _checked(layers)
    record = layers[0].record
    if record.get("anatomy") != "neck":
        raise ValueError("add_carotid_bifurcations needs a neck")
    names, jets = ("carotid_left", "carotid_right"), dict(jets or {})
    if unknown := sorted(set(jets) - set(names)):
        raise ValueError(f"add_carotid_bifurcations: jets are of {list(names)}, got {unknown}")
    nets = {}
    for name in names:
        x, y, _ = record["vessels"][name]
        own = None if seed is None else _native.derive_seed(int(seed), "vessel_anatomy", [name])
        nets[name] = carotid_net(
            (x, y, fork_mm), own, sex=sex, internal=1.0, jets=jets.get(name, ()), turn_deg=90.0
        )
    return paint_nets(layers, nets, replaces=names)


def coarsest_mm(name: str, *, jets: tuple[Jet, ...] = ()) -> float:
    """The longest side of a cell, and the thickest layer, that holds the net ``name`` of ``COARSEST_MM`` for every
    seed and sex, with ``jets`` at the largest narrowing that they may have."""
    if name not in COARSEST_MM:
        raise ValueError(f"coarsest_mm: {name!r} is not one of {sorted(COARSEST_MM)}")
    if not jets:
        return COARSEST_MM[name]
    nets = {
        "circle_of_willis": lambda: [willis_net((64.0, 80.0, 60.0), _LEAST, jets=jets)],
        "aorta": lambda: [aortic_net(1.0, _LEAST, sex=s, jets=jets) for s in ("male", "female")],
        "carotid": lambda: [
            carotid_net((0.0, 0.0, 0.0), _LEAST, sex=s, jets=jets) for s in ("male", "female")
        ],
    }[name]()
    narrowed = [n.least_mm()[j.vessel] for n in nets for j in jets]
    return min(COARSEST_MM[name], largest_cell_mm(narrowed))
