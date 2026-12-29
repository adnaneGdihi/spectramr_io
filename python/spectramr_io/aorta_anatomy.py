"""The thoracic aorta from the valve to the diaphragm, the arteries of the lungs, and the whole aorta down to the iliac
arteries, as nets of vessels in the ``thorax`` of a patient. SIMULATED.

* **Calibres.** Inner diameters in 447 healthy adults by cine imaging, mean +- standard deviation in mm, men and women (Davis 2014,
  doi:10.1186/1532-429X-16-9, which gives two standard deviations): ring 24.4 +- 2.7 and 21.0 +- 1.8, sinuses 32.4 +- 3.9 and
  27.6 +- 2.9, sinotubular junction 25.0 +- 3.7 and 21.8 +- 2.7, ascending 26.7 +- 3.9 and 25.5 +- 3.7, proximal descending 20.6 +- 2.8 and
  18.9 +- 2.0, abdominal 17.6 +- 2.6 and 16.4 +- 2.0. With age they grow per decade: :data:`GROWTH`; the ring does not. The means are taken to hold at
  45 years, and one draw widens or narrows the whole aorta of a patient (ASSUMPTIONS). Branches of the arch and arteries of the lungs: ASSUMPTIONS.
* **Flow.** 16 % of the output goes to the brachiocephalic, 7.6 % to the left carotid, 8.7 % to the left subclavian artery and 67 % down
  the descending aorta (six people of 28 years at rest, doi:10.1186/1532-429X-15-S1-P239). The coronary arteries are left out. Of a whole aorta the
  arteries of the abdomen share those 67 % as ``vessel_anatomy.aortic_net`` divides them.
* **Beat.** :data:`WAVE`: the peak at an eighth of the beat, the end of systole at a third, and a short reversal as the valve closes (ASSUMPTION).
* **Course.** That of the drawn thorax (``record["great_vessels"]``), an ASSUMPTION.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np

from spectramr_io.net_volume import erase, paint_nets, stack_grid
from spectramr_io.pulse_wave import SPEED_M_S, PulseWave
from spectramr_io.vessel_anatomy import _draw, _nearest, aortic_net
from spectramr_io.vessel_flow import Vessel
from spectramr_io.vessel_net import VesselNet, lumen
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_volume import _checked

__all__ = [
    "CALIBRES", "GROWTH", "SHARES", "WAVE", "add_pulmonary_arteries", "add_thoracic_aorta", "cleared_chest", "aortic_speeds", "landmarks_mm", "paint_in_chest",
    "pulmonary_net", "thoracic_net", "whole_aorta_net", "wider",
]  # fmt: skip

#: Diameter of the lumen, mean and standard deviation in mm, from the valve on.
CALIBRES = {
    "male": {"ring": (24.4, 2.7), "sinuses": (32.4, 3.85), "junction": (25.0, 3.7), "ascending": (26.7, 3.85), "descending": (20.6, 2.8), "abdominal": (17.6, 2.55)},
    "female": {"ring": (21.0, 1.8), "sinuses": (27.6, 2.9), "junction": (21.8, 2.7), "ascending": (25.5, 3.7), "descending": (18.9, 2.0), "abdominal": (16.4, 2.0)},
}  # fmt: skip
#: Growth in mm per decade. The paper gives a range over the levels for the upper three; its middle is taken.
GROWTH = {
    "male": {"ring": 0.0, "sinuses": 1.45, "junction": 1.45, "ascending": 1.45, "descending": 1.4, "abdominal": 1.4},
    "female": {"ring": 0.0, "sinuses": 1.1, "junction": 1.1, "ascending": 1.1, "descending": 0.8, "abdominal": 1.1},
}  # fmt: skip
_AGE = 45.0
#: Of the flow through the valve, per cent.
SHARES = {"brachiocephalic": 16.0, "carotid_left": 7.6, "subclavian_left": 8.7, "aorta": 67.0}
#: Diameters of the branches in mm, mean and standard deviation. ASSUMPTIONS.
BRANCHES = {"brachiocephalic": (11.8, 1.4), "carotid_left": (7.2, 0.8), "subclavian_left": (9.0, 0.9)}
#: Those of the trunk and the arteries of the lungs, and the share of the output to each lung. ASSUMPTIONS.
LUNGS = {"pulmonary_trunk": (25.0, 2.8), "pulmonary_right": (19.0, 2.0), "pulmonary_left": (18.5, 2.0)}
LUNG_SHARES = {"pulmonary_right": 54.0, "pulmonary_left": 46.0}
#: The speed over the beat at 24 equal steps from the R wave on, over that at the peak.
WAVE = (0.0, 0.18, 0.62, 1.0, 0.95, 0.78, 0.55, 0.30, -0.08, -0.05) + (0.0,) * 14
#: Output in litres a minute of a body of size 1, and the wall of a vessel that keeps its blood apart from that beside it, mm.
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
    d = {
        n: mean + z * sd + (age - _AGE) / 10 * GROWTH[sex][n]
        for n, (mean, sd) in CALIBRES[sex].items()
    }
    plain = Path(points, d["ascending"] / 2)
    s, mark = plain.places_mm, landmarks_mm(plain)
    root = mark["junction"]
    known = {
        0.0: d["ring"], 0.5 * root: d["sinuses"], root: d["junction"], mark["ascending"]: d["ascending"],
        0.5 * (mark["ascending"] + mark["arch"]): d["ascending"],
        mark["isthmus"]: 0.5 * (d["ascending"] + d["descending"]) - 0.6, mark["isthmus"] + 25.0: d["descending"],
        max(s[-1], mark["isthmus"] + 220.0): d["abdominal"],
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
    end, own = np.array(_courses(record)["aorta"][-1]), belly.parts["aorta"].points_mm
    move = np.array([end[0] - own[0, 0], end[1] - own[0, 1], -STEP_MM])
    down = np.vstack([_courses(record)["aorta"], own[-1:] + move])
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
    net: VesselNet, *, output_l_min: float = OUTPUT_L_MIN, rr_ms: float = 900.0, profile: str = "plug"
) -> Vessel:
    """The ``Vessel`` that makes ``net`` carry ``output_l_min`` with the beat :data:`WAVE`, on the axis where the scale of its first part is 1."""
    if not output_l_min > 0 or not rr_ms > 0 or profile not in ("plug", "laminar"):
        raise ValueError("aortic_speeds: needs output_l_min > 0, rr_ms > 0 and profile plug or laminar")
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
    it apart from the chambers of the heart and the vessels beside it."""
    import torch

    layers = _checked(layers)
    record = layers[0].record
    courses, grid, device = _courses(record), stack_grid(layers), layers[0].pd.device
    gone = torch.zeros(grid.shape, dtype=torch.bool, device=device)
    for net in nets.values():
        around = {n: wider(p, WALL_MM) for n, p in net.parts.items()}
        # The vessels as drawn may be wider than these.
        drawn = {
            f"{n}_drawn": Path(courses[n], 1.0, np.array(record["great_vessels"][n])[:, 3] + 1.0)
            for n in net.parts if n in courses
        }  # fmt: skip
        for parts in (around, drawn):
            wide = VesselNet(parts, fillet=net.fillet)
            index = grid.flat(lumen(wide, grid, device).at)
            gone.view(-1)[index[index >= 0]] = True
    code = layers[0].label_names.index("blood")
    blood = torch.stack([m.labels == code for m in layers])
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
