"""The thoracic aorta from the valve to the diaphragm, the arteries of the lungs, and the whole aorta down to the iliac
arteries, as nets of vessels in the ``thorax`` of a patient. SIMULATED.

* **Calibres.** Mean diameters of the lumen in 191 healthy adults by sex and age, from 4-D flow imaging (Ramaekers 2024,
  doi:10.1016/j.jocmr.2024.101083): root, ascending, arch, descending and suprarenal, the last taken at the diaphragm, and infrarenal; between the
  decades they are interpolated. Of 447 adults by cine imaging (Davis 2014, doi:10.1186/1532-429X-16-9): the ring, 24.4 and 21.0 mm, and the
  sinotubular junction, 0.936 and 0.855 of the ascending aorta. One draw widens or narrows the whole aorta of a patient (ASSUMPTION). Branches of
  the arch: ASSUMPTIONS. Trunk and arteries of the lungs lie between the diastolic and the systolic means of 120 adults (Burman 2016, doi:10.1186/s12968-016-0230-9:
  22 and 26 mm, 16 and 19, 17 and 19); those of the lobes are ASSUMPTIONS that no division makes the section smaller.
* **Flow.** 16 % of the output goes to the brachiocephalic, 7.6 % to the left carotid, 8.7 % to the left subclavian artery and 67 % down
  the descending aorta (six people of 28 years at rest, doi:10.1186/1532-429X-15-S1-P239). The coronary arteries are left out. Of a whole aorta the
  legs take 31 % of those 67 at 24 years and 39 from 60 on: 0.9 of the 2.9 l/min above the coeliac trunk in eleven people of about 24 years (Taylor 2002, doi:10.1114/1.1476016)
  and 0.9 of 2.3 at 50 to 70 (Cheng 2003, doi:10.1016/s0021-9150(03)00099-6). The organs share the rest as ``vessel_anatomy.aortic_net`` divides it. The right lung takes 54 %, as in 126 adults (Wehrum 2016, doi:10.1186/s12968-016-0252-3).
  Upper lobes 47.7 and lower lobes 45.6 % of the blood of the lungs (scintigraphy of 11 people, Bailey, J. Nucl. Med. 2013;54(suppl. 2):625), so the middle lobe 6.7; that
  each side divides upper and lower alike, and that the lingula has a third of its lobe, are ASSUMPTIONS.
* **Beat.** :data:`WAVE`: the peak at an eighth of the beat, the end of systole at a third, and a short reversal as the valve closes. ASSUMPTION, as
  full as makes the mean speeds of the sections those of the 191 adults above. On the way to the legs the blood runs back after systole, by 13.8 % of what ran forward (nine people, just
  below the renal arteries; Mostbeck 1993, doi:10.1002/jmri.1880030411); that this takes a quarter of the beat is an ASSUMPTION.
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
from spectramr_io.vessel_flow import VESSELS, Vessel, waveform
from spectramr_io.vessel_net import VesselNet
from spectramr_io.vessel_path import Path
from spectramr_io.vessel_volume import _checked

__all__ = [
    "AGES", "CALIBRES", "JUNCTION", "LEGS", "LEGS_BACK", "SHARES", "WAVE", "add_pulmonary_arteries", "add_thoracic_aorta", "aortic_speeds", "cleared_chest", "landmarks_mm", "paint_in_chest",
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
#: Of the flow down the descending aorta, the share that passes the kidneys to the legs, at these ages in years.
LEGS = ((23.6, 0.9 / 2.9), (60.0, 0.9 / 2.3))
#: What runs back in the arteries of the legs over what runs forward.
LEGS_BACK = 0.138
#: Diameters of the branches in mm, mean and standard deviation. ASSUMPTIONS.
BRANCHES = {"brachiocephalic": (11.8, 1.4), "carotid_left": (7.2, 0.8), "subclavian_left": (9.0, 0.9)}
#: Those of the trunk and the arteries of the lungs.
LUNGS = {"pulmonary_trunk": (25.0, 2.8), "pulmonary_right": (19.0, 2.0), "pulmonary_left": (18.5, 2.0)}
#: The share of the output to each lung, per cent.
LUNG_SHARES = {"pulmonary_right": 54.0, "pulmonary_left": 46.0}
#: The arteries of the lobes: the artery that each leaves, where on it (in points of its drawn course), radius over that of the artery, share of the
#: output, and its course from there in mm. What they leave goes to the lower lobe, where the artery itself ends.
LOBES = {
    "pulmonary_right_upper": ("pulmonary_right", 2.8, 0.67, 24.2, ((-12, -1, 13), (-20, -1, 24), (-25, -2, 36))),
    "pulmonary_right_middle": ("pulmonary_right", 4.4, 0.40, 6.7, ((-6, -11, 1), (-14, -26, 1), (-22, -39, -2))),
    "pulmonary_left_upper": ("pulmonary_left", 1.3, 0.59, 15.7, ((6, -1, 11), (10, -2, 22), (14, -3, 34))),
    "pulmonary_left_lingula": ("pulmonary_left", 3.2, 0.42, 7.8, ((3, -12, 0), (6, -26, -3), (12, -42, -7))),
}  # fmt: skip
#: The radius of each artery at its first branch, behind it, behind the second and at its end over that at the fork.
NARROWER = {"pulmonary_right": (0.93, 0.83, 0.75, 0.66), "pulmonary_left": (1.0, 0.85, 0.76, 0.71)}
#: How far below the last drawn point but one the artery of a lower lobe ends, in points of its course.
LOWER_LOBE = 0.2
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


def _arch_waves() -> dict[str, Vessel]:
    """The beat in the arteries of the head and the arms. The carotid artery has that of ``VESSELS``; the brachiocephalic one brings the right carotid and
    the right subclavian artery, taken as large as the left ones. That of an arm has the beat of the heart, without flow in diastole: an ASSUMPTION."""
    head = replace(VESSELS["common_carotid"], direction=(0, 0, 1))
    steps = np.arange(len(WAVE)) / len(WAVE)
    shapes = (np.array([waveform(head, s) for s in steps]), np.array(WAVE))
    shares = (SHARES["carotid_left"], SHARES["subclavian_left"])
    both = sum(q * w / w.mean() for q, w in zip(shares, shapes, strict=True))
    return {"carotid_left": head, "brachiocephalic": Vessel(1.0, 0.0, (0, 0, 1), "wave", wave=tuple(both / both.max()))}


def _leg_wave() -> Vessel:
    """The beat on the way to the legs: the systole of :data:`WAVE`, then a quarter of the beat in which :data:`LEGS_BACK` of it runs back."""
    wave = np.maximum(WAVE, 0.0)
    after, steps = int(np.flatnonzero(wave)[-1]) + 1, len(WAVE) // 4
    back = np.sin(np.pi * np.arange(1, steps + 1) / (steps + 1))
    wave[after : after + steps] = -LEGS_BACK * wave.sum() * back / back.sum()
    return Vessel(1.0, 0.0, (0, 0, -1), "wave", wave=tuple(wave.tolist()))


def whole_aorta_net(
    record: Any, seed: int | None = None, *, sex: str = "male", age: float = 45.0, rr_ms: float | None = None, **more: Any
) -> VesselNet:  # fmt: skip
    """:func:`thoracic_net` going on as ``vessel_anatomy.aortic_net``: from the valve to the iliac arteries, in the frame of the thorax. The two aortas meet
    at the diaphragm, where the abdomen (its slice 190 mm below that of the thorax) puts its own. Its walls are a ``reservoir``, so each end keeps the beat of its own organ."""
    chest = thoracic_net(record, seed, sex=sex, age=age, rr_ms=rr_ms)
    ages, taken = zip(*LEGS, strict=True)
    belly = aortic_net(float(record["body_size"]), seed, sex=sex, legs=float(np.interp(age, ages, taken)))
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
    legs = _leg_wave()
    waves = {**_arch_waves(), **belly.waves, "iliac_left": legs, "iliac_right": legs}
    more.setdefault("reservoir", ("aorta",))
    return VesselNet(parts, outflow=shares, waves=waves, pulse=chest.pulse, **more)


#: The slice of the abdomen lies this far below that of the thorax, as in ``connected_body``.
STEP_MM = 190.0


def _between(points: np.ndarray, place: float) -> np.ndarray:
    """Where the course through ``points`` is at ``place``, counted in points."""
    return np.stack([np.interp(place, np.arange(len(points)), c) for c in points.T])


def pulmonary_net(record: Any, seed: int | None = None, **more: Any) -> VesselNet:
    """The arteries of the lungs in the thorax with this ``record``: ``pulmonary_trunk``, ``pulmonary_right`` and ``pulmonary_left`` into the lower
    lobes, and the :data:`LOBES`. No branching makes the section smaller, so the blood hardly gets faster on its way."""
    courses, of = _courses(record), _draw(seed, "pulmonary")
    parts = {"pulmonary_trunk": Path(_smooth(courses["pulmonary_trunk"]), of(*LUNGS["pulmonary_trunk"]) / 2)}
    shares, size = dict(LUNG_SHARES), np.array([record["body_size"], record["body_size"], 1.0])
    for name in LUNG_SHARES:
        drawn, radius = courses[name], of(*LUNGS[name]) / 2
        whole = Path(_smooth(np.vstack([drawn[:-1], _between(drawn, len(drawn) - 2 + LOWER_LOBE)])), radius)
        own = {n: v for n, v in LOBES.items() if v[0] == name}
        roots = {n: _nearest(whole, _between(drawn, v[1])) for n, v in own.items()}
        s = whole.places_mm
        first, second = (s[np.linalg.norm(whole.points_mm - p, axis=1).argmin()] for p in roots.values())
        wide, narrow, lower, end = NARROWER[name]
        places = [0.0, first, first + 2 * radius, second, second + 2 * radius, s[-1]]
        scale = np.interp(s, places, [1.0, wide, narrow, narrow, lower, end])
        parts[name] = replace(whole, scale=scale)
        for n, (_, _, ratio, share, way) in own.items():
            parts[n] = Path(_smooth(np.vstack([roots[n], roots[n] + np.array(way) * size])), ratio * radius)
            shares[n] = share
            shares[name] -= share
    return VesselNet(parts, outflow=shares, **more)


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
