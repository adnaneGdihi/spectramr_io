"""The thoracic aorta from the valve to the diaphragm, the arteries of the lungs, and the whole aorta down to the iliac
arteries, as nets of vessels in the ``thorax`` of a patient. SIMULATED.

* **Calibres.** Mean diameters of the lumen in 191 healthy adults by sex and age, from 4-D flow imaging (Ramaekers 2024,
  doi:10.1016/j.jocmr.2024.101083): root, ascending, arch, descending and suprarenal, the last taken at the diaphragm, and infrarenal; between the
  decades they are interpolated. Of 447 adults by cine imaging (Davis 2014, doi:10.1186/1532-429X-16-9): the ring, 24.4 and 21.0 mm, and the
  sinotubular junction, 0.936 and 0.855 of the ascending aorta. One draw widens or narrows the whole aorta of a patient (ASSUMPTION). Branches of
  the arch and arteries of the lungs: ASSUMPTIONS.
* **Flow.** 16 % of the output goes to the brachiocephalic, 7.6 % to the left carotid, 8.7 % to the left subclavian artery and 67 % down
  the descending aorta (six people of 28 years at rest, doi:10.1186/1532-429X-15-S1-P239). The coronary arteries are left out. Of a whole aorta the
  arteries of the abdomen share those 67 % as ``vessel_anatomy.aortic_net`` divides them.
* **Beat.** :data:`WAVE`: the peak at an eighth of the beat, the end of systole at a third, and a short reversal as the valve closes. ASSUMPTION, as
  full as makes the mean speeds of the sections those of the 191 adults above.
* **Course.** That of the drawn thorax (``record["great_vessels"]``), an ASSUMPTION.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.net_volume import erase, net_cells, paint_nets
from spectramr_io.pulse_wave import SPEED_M_S, PulseWave
from spectramr_io.vessel_anatomy import _draw, _nearest, aortic_net
from spectramr_io.vessel_flow import Vessel
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_volume import _checked

__all__ = [
    "AGES", "CALIBRES", "JUNCTION", "SHARES", "WAVE", "add_pulmonary_arteries", "add_thoracic_aorta", "aortic_speeds", "cleared_chest", "landmarks_mm", "paint_in_chest",
    "pulmonary_net", "thoracic_net", "whole_aorta_net", "wider",
]  # fmt: skip

#: Ages in years of the columns of :data:`CALIBRES`: the middles of 18-29, 30-39, 40-49, 50-59 and 60-70.
AGES = (23.5, 34.5, 44.5, 54.5, 65.0)
#: Mean diameter of the lumen in mm at :data:`AGES`, from the valve on, and the standard deviation in one group.
CALIBRES = {
    "male": {
        "ring": ((24.4,) * 5, 2.7), "sinuses": ((35.2, 36.1, 37.5, 36.1, 37.6), 2.9), "ascending": ((29.2, 30.6, 32.5, 32.4, 34.0), 2.7),
        "arch": ((25.9, 26.3, 26.7, 27.3, 29.4), 2.9), "descending": ((22.7, 24.3, 24.5, 26.0, 26.9), 2.3),
        "diaphragm": ((18.7, 20.8, 21.6, 22.9, 23.8), 1.7), "infrarenal": ((15.9, 17.7, 17.6, 18.4, 18.1), 1.5),
    },
    "female": {
        "ring": ((21.0,) * 5, 1.8), "sinuses": ((32.0, 32.3, 31.3, 31.8, 32.0), 2.5), "ascending": ((27.6, 27.8, 29.2, 31.7, 32.2), 2.8),
        "arch": ((24.8, 25.2, 26.5, 27.0, 28.3), 2.4), "descending": ((21.7, 21.8, 23.3, 24.0, 25.8), 2.4),
        "diaphragm": ((17.1, 17.7, 19.1, 21.0, 21.1), 1.3), "infrarenal": ((14.6, 14.9, 15.3, 15.1, 16.6), 1.8),
    },
}  # fmt: skip
#: The sinotubular junction over the ascending aorta.
JUNCTION = {"male": 25.0 / 26.7, "female": 21.8 / 25.5}
#: Of the flow through the valve, per cent.
SHARES = {"brachiocephalic": 16.0, "carotid_left": 7.6, "subclavian_left": 8.7, "aorta": 67.0}
#: Diameters of the branches in mm, mean and standard deviation. ASSUMPTIONS.
BRANCHES = {"brachiocephalic": (11.8, 1.4), "carotid_left": (7.2, 0.8), "subclavian_left": (9.0, 0.9)}
#: Those of the trunk and the arteries of the lungs, and the share of the output to each lung. ASSUMPTIONS.
LUNGS = {"pulmonary_trunk": (25.0, 2.8), "pulmonary_right": (19.0, 2.0), "pulmonary_left": (18.5, 2.0)}
LUNG_SHARES = {"pulmonary_right": 54.0, "pulmonary_left": 46.0}
#: The speed over the beat at 24 equal steps from the R wave on, over that at the peak.
WAVE = (0.0, 0.35, 0.80, 1.0, 0.98, 0.90, 0.75, 0.50, 0.12, -0.06, -0.03) + (0.0,) * 13
#: Output in litres a minute of a man (women of the 191 adults: 4.2 to 4.5), and the wall of a vessel that keeps its blood apart from that beside it, mm.
OUTPUT_L_MIN, WALL_MM = 5.6, 2.0


def _smooth(points: Any, step: float = 2.0) -> np.ndarray:
    """A smooth curve through ``points`` ``(m, 3)``, a point about every ``step`` mm."""
    from scipy.interpolate import CubicSpline

    p = np.asarray(points, dtype=np.float64)
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** 0.5)])
    fine = CubicSpline(s, p)(np.linspace(0.0, s[-1], 4000))
    way = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))])
    at = np.linspace(0.0, way[-1], max(4, math.ceil(way[-1] / step) + 1))
    return np.stack([np.interp(at, way, c) for c in fine.T], 1)


def _courses(record: Any) -> dict[str, np.ndarray]:
    if record.get("anatomy") != "thorax" or "great_vessels" not in record:
        raise ValueError("aorta_anatomy: needs the record of a thorax, PatientSpec('thorax', ...)")
    return {n: np.array(v)[:, :3] for n, v in record["great_vessels"].items()}


def landmarks_mm(path: Path) -> dict[str, float]:
    """The ways from the valve along the aorta to its ``junction`` with the sinuses, the ``ascending`` one at mid-height, the top of the ``arch``,
    the ``isthmus`` behind the left subclavian artery and the ``descending`` aorta level with the ascending place."""
    s, at, _ = path.dense(0.5)
    top = int(at[:, 2].argmax())
    high = at[:, 2] < at[top, 2] - 0.6 * (at[top, 2] - at[0, 2])
    ascending = s[:top][~high[:top]][0]
    return {
        "junction": 0.95 * path.radius_mm * 2, "ascending": float(ascending), "arch": float(s[top]),
        "isthmus": float(s[top]) + 42.0, "descending": float(s[top:][high[top:]][0]),
    }  # fmt: skip


def _aorta(points: np.ndarray, sex: str, age: float, seed: Any) -> Path:
    """The axis ``points`` with the calibres of the table; its radius is that of the ascending aorta."""
    z = _draw(seed, "thoracic_aorta")(0.0, 1.0)
    d = {n: float(np.interp(age, AGES, mean)) + z * sd for n, (mean, sd) in CALIBRES[sex].items()}
    d["junction"] = JUNCTION[sex] * d["ascending"]
    plain = Path(points, d["ascending"] / 2)
    s, mark = plain.places_mm, landmarks_mm(plain)
    root = mark["junction"]
    known = {
        0.0: d["ring"], 0.5 * root: d["sinuses"], root: d["junction"], mark["ascending"]: d["ascending"],
        0.5 * (mark["ascending"] + mark["arch"]): d["ascending"], mark["arch"] + 10.0: d["arch"],
        mark["isthmus"] + 25.0: d["descending"],
        mark["isthmus"] + 220.0: d["diaphragm"], mark["isthmus"] + 280.0: d["diaphragm"],
        max(s[-1], mark["isthmus"] + 400.0): d["infrarenal"],
    }  # fmt: skip
    from scipy.interpolate import PchipInterpolator

    wide = PchipInterpolator(list(known), list(known.values()))(s)
    return replace(plain, scale=wide / d["ascending"])


def _check(sex: str, age: float) -> None:
    if sex not in CALIBRES:
        raise ValueError(f"aorta_anatomy: sex {sex!r} is not one of {sorted(CALIBRES)}")
    if not 18 <= age <= 90:
        raise ValueError(f"aorta_anatomy: the calibres are of adults of 18 to 90 years, got {age}")


def _joined(aorta: Path, courses: dict, names: Any, table: dict, seed: Any, what: str) -> dict:
    """The branches ``names``, from the axis of ``aorta`` on along their courses."""
    of, out = _draw(seed, what), {}
    for name in names:
        rest = courses[name][1:]
        points = np.vstack([_nearest(aorta, courses[name][0]), rest])
        out[name] = Path(_smooth(points), of(*table[name]) / 2)
    return out


def thoracic_net(
    record: Any, seed: int | None = None, *, sex: str = "male", age: float = 45.0, rr_ms: float | None = None, **more: Any
) -> VesselNet:  # fmt: skip
    """The aorta of the thorax with this ``record``: ``aorta`` from the valve to below the diaphragm, with ``brachiocephalic``, ``carotid_left`` and
    ``subclavian_left``. ``seed`` draws the calibres (None: the means at this ``sex`` and ``age``). With ``rr_ms``, the length of a beat, the pulse
    wave travels along it at the speed of that age. ``more`` goes to ``VesselNet``, such as ``jets``."""
    _check(sex, age)
    courses = _courses(record)
    aorta = _aorta(_smooth(courses["aorta"]), sex, age, seed)
    parts = {"aorta": aorta}
    parts |= _joined(aorta, courses, BRANCHES, BRANCHES, seed, "arch")
    return VesselNet(parts, outflow=SHARES, pulse=_pulse(age, seed, rr_ms), **more)


def _pulse(age: float, seed: Any, rr_ms: float | None) -> PulseWave | None:
    if rr_ms is None:
        return None
    mean, sd = next((m, s) for up_to, m, s in SPEED_M_S if age < up_to)
    return PulseWave(_draw(seed, "pulse_wave")(mean, sd), rr_ms)


def whole_aorta_net(
    record: Any, seed: int | None = None, *, sex: str = "male", age: float = 45.0, rr_ms: float | None = None, **more: Any
) -> VesselNet:  # fmt: skip
    """:func:`thoracic_net` going on as ``vessel_anatomy.aortic_net``: from the valve to the iliac arteries, in the frame of the thorax. The two aortas meet
    at the diaphragm, where the abdomen (its slice 190 mm below that of the thorax) puts its own."""
    chest = thoracic_net(record, seed, sex=sex, age=age, rr_ms=rr_ms)
    belly = aortic_net(float(record["body_size"]), seed, sex=sex)
    drawn, own = _courses(record)["aorta"], belly.parts["aorta"].points_mm
    move = np.array([*(drawn[-1] - own[0])[:2], -STEP_MM])
    down = np.vstack([drawn, own[-1:] + move])
    aorta = _aorta(_smooth(down), sex, age, seed)
    parts = {"aorta": aorta, **{n: p for n, p in chest.parts.items() if n != "aorta"}}
    for name, path in belly.parts.items():
        if name != "aorta":
            parts[name] = replace(path, points_mm=path.points_mm + move)
    left = SHARES["aorta"] / sum(belly.outflow.values())
    shares = {n: v for n, v in SHARES.items() if n != "aorta"} | {
        n: left * v for n, v in belly.outflow.items()
    }
    return VesselNet(parts, outflow=shares, waves=belly.waves, pulse=chest.pulse, **more)


#: The slice of the abdomen lies this far below that of the thorax, as in ``connected_body``.
STEP_MM = 190.0


def pulmonary_net(record: Any, seed: int | None = None, **more: Any) -> VesselNet:
    """The arteries of the lungs in the thorax with this ``record``: ``pulmonary_trunk``, ``pulmonary_right`` and ``pulmonary_left``, each down to
    3 mm of radius in its lower lobe."""
    courses, of = _courses(record), _draw(seed, "pulmonary")
    parts = {"pulmonary_trunk": Path(_smooth(courses["pulmonary_trunk"]), of(*LUNGS["pulmonary_trunk"]) / 2)}
    for name in LUNG_SHARES:
        points, radius = _smooth(courses[name]), of(*LUNGS[name]) / 2
        far = np.linspace(0.0, 1.0, len(points))
        scale = np.interp(far, [0.0, 0.35, 1.0], [1.0, 0.85, 3.2 / radius])
        parts[name] = Path(points, radius, scale)
    return VesselNet(parts, outflow=LUNG_SHARES, **more)


def aortic_speeds(
    net: VesselNet, *, output_l_min: float = OUTPUT_L_MIN, profile: str = "plug"
) -> Vessel:
    """The ``Vessel`` that makes ``net`` carry ``output_l_min`` with the beat :data:`WAVE`, on the axis where the scale of its first part is 1."""
    if not output_l_min > 0 or profile not in ("plug", "laminar"):
        raise ValueError("aortic_speeds: needs output_l_min > 0 and profile plug or laminar")
    area = math.pi * net.parts[net.reference].radius_mm ** 2 * (1.0 if profile == "plug" else 0.5)
    mean = output_l_min * 1e6 / 60.0 / area / 10.0  # cm/s
    way = net.parts[net.reference].dense(1.0)[2][0]
    return Vessel(mean / float(np.mean(WAVE)), 0.0, tuple(way.tolist()), "wave", wave=WAVE)


def wider(path: Path, mm: Any) -> Path:
    """``path`` with a radius larger by ``mm``, a number or one to a point; its speeds keep their reference."""
    scale = np.ones(len(path.points_mm)) if path.scale is None else path.scale
    return replace(path, scale=scale + np.asarray(mm) / path.radius_mm)


def paint_in_chest(layers: Any, nets: dict[str, VesselNet]) -> tuple[Any, ...]:
    """``layers`` of a thorax with ``nets`` in the place of the vessels that it draws."""
    return paint_nets(cleared_chest(layers, nets), nets)


def cleared_chest(layers: Any, nets: dict[str, VesselNet]) -> tuple[Any, ...]:
    """``layers`` of a thorax without the vessels that ``nets`` stand for, and without blood in a wall of :data:`WALL_MM` around each, that keeps
    it apart from the chambers of the heart and the vessels beside it. Nets that ``layers`` have already stay."""
    import torch

    layers = _checked(layers)
    record = layers[0].record
    courses = _courses(record)
    blood = torch.stack([m.labels == m.label_names.index("blood") for m in layers])
    gone = torch.zeros_like(blood)
    for net in nets.values():
        around = {n: wider(p, WALL_MM) for n, p in net.parts.items()}
        # The vessels as drawn may be wider than these.
        drawn = {
            f"{n}_drawn": Path(courses[n], 1.0, np.array(record["great_vessels"][n])[:, 3] + 1.0)
            for n in net.parts if n in courses
        }  # fmt: skip
        for parts in (around, drawn):
            gone.view(-1)[net_cells(VesselNet(parts, fillet=net.fillet), layers)] = True
    for net in record.get("vessel_nets", {}).values():
        gone.view(-1)[net_cells(net, layers)] = False
    return erase(layers, gone & blood)


def add_thoracic_aorta(
    layers: Any, *, seed: int | None = None, sex: str = "male", age: float = 45.0, rr_ms: float | None = None, **more: Any
) -> tuple[Any, ...]:  # fmt: skip
    """``layers`` of a thorax whose aorta is the net ``thoracic_aorta`` of :func:`thoracic_net`."""
    net = thoracic_net(_checked(layers)[0].record, seed, sex=sex, age=age, rr_ms=rr_ms, **more)
    return paint_in_chest(layers, {"thoracic_aorta": net})


def add_pulmonary_arteries(layers: Any, *, seed: int | None = None, **more: Any) -> tuple[Any, ...]:
    """``layers`` of a thorax whose arteries of the lungs are the net ``pulmonary_arteries`` of :func:`pulmonary_net`."""
    net = pulmonary_net(_checked(layers)[0].record, seed, **more)
    return paint_in_chest(layers, {"pulmonary_arteries": net})
