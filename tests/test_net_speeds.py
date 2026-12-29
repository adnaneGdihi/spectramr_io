"""The speed of the blood in every net of the library, healthy: the arteries of the lungs against published phase contrast, and in
all nets no section and no cell above what its vessel has in people."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body, through
from spectramr_io import aorta_anatomy as aa
from spectramr_io import vessel_anatomy as va
from spectramr_io.vessel_flow import VESSELS, Vessel, waveform
from spectramr_io.vessel_net import Grid, NetFlow, VesselNet, solve
from spectramr_io.vessel_waves import wave_of_groups

SEEDS = (1, 2, 3, 4)
TRUNK, RIGHT, LEFT = "pulmonary_trunk", "pulmonary_right", "pulmonary_left"
#: Healthy adults, 4-D flow, 1 cm from the fork: the highest speed in cm/s and the highest flow in ml/s of the trunk, the right and the left artery,
#: mean and standard deviation. 43, 44 and 39 people of 20-39, 40-59 and 60-80 years (doi:10.1186/s12968-016-0252-3, table 4), and 19 people of
#: 39 years (doi:10.1002/mrm.25326, table 2, its l/min over 60).
PUBLISHED = {
    "20-39": {TRUNK: ((88, 17), (354, 99)), RIGHT: ((91, 18), (186, 49)), LEFT: ((85, 26), (170, 50))},
    "40-59": {TRUNK: ((88, 16), (344, 93)), RIGHT: ((79, 15), (173, 45)), LEFT: ((70, 16), (150, 46))},
    "60-80": {TRUNK: ((95, 29), (329, 93)), RIGHT: ((78, 23), (157, 41)), LEFT: ((65, 23), (134, 57))},
    "39": {TRUNK: ((84, 12), (337, 72)), RIGHT: ((88, 17), (170, 40)), LEFT: ((78, 16), (153, 37))},
}  # fmt: skip
#: Diameters at diastole and at systole, mean of 60 men and of 60 women, mm (doi:10.1186/s12968-016-0230-9, table 2).
DIAMETERS = {TRUNK: (22.05, 26.35), RIGHT: (15.65, 19.0), LEFT: (16.6, 19.25)}
#: The highest mean speed of a section over the beat, cm/s. The aorta: two standard deviations above the fastest segment of
#: ``test_aorta_published``. The lungs: above the highest speed of :data:`PUBLISHED` by one. The others: ASSUMPTIONS, near
#: the highest peak speeds that duplex scanning calls normal.
BOUNDS = {
    "aorta": 125.0, "arch": 140.0, "pulmonary": 125.0, "coeliac": 160.0, "mesenteric": 200.0, "renal": 120.0, "iliac": 110.0, "neck": 90.0, "brain": 120.0,
}  # fmt: skip
#: The fastest cell over the mean of its section away from forks, and anywhere over the fastest section of its part or of those that it joins. The
#: steps of a wall of cells make up to 1.75 of 1, and more on fewer than four cells to a diameter; at a fork the blood turns round an inner
#: corner, on finer cells as well.
STRAIGHT, FORK = 1.8, 2.5


@cache
def record(seed: int) -> Any:
    return body(step=5.0, slices=3, seed=seed)[0].record


def every_net(seed: int) -> dict[str, tuple[VesselNet, float, Vessel | None]]:
    """``(net, cell in mm, its beat)``; the speeds of :data:`VESSELS` are on the axis of a laminar flow."""
    r, sex = record(seed), ("male", "female")[seed % 2]
    return {
        "thoracic": (aa.thoracic_net(r, seed, sex=sex), 2.5, None),
        "whole_aorta": (aa.whole_aorta_net(r, seed, sex=sex), 1.6, None),
        "pulmonary": (aa.pulmonary_net(r, seed), 1.6, None),
        "abdominal": (va.aortic_net(1.0, seed, sex=sex), 1.5, VESSELS["aorta"]),
        "carotid": (va.carotid_net((0.0, 0.0, 0.0), seed, sex=sex), 1.0, VESSELS["common_carotid"]),
        "willis": (va.willis_net((68.0, 85.0, 60.0), seed), 0.5, VESSELS["circle_of_willis"]),
    }


def bound(part: str) -> float:
    kind = part.split("_")[0]
    known = {
        **dict.fromkeys(("brachiocephalic", "carotid", "subclavian"), "arch"),
        **dict.fromkeys(("common", "internal", "external"), "neck"),
        **dict.fromkeys(("middle", "anterior", "posterior", "basilar", "communicating"), "brain"),
    }
    return BOUNDS[known.get(kind, kind)]


def sections(net: VesselNet, cell_mm: float, beat: Vessel | None, profile: str) -> Iterator[tuple[str, np.ndarray, np.ndarray, float]]:  # fmt: skip
    """``(part, mean speed of its sections, fastest cell beside each that is away from a fork over that mean, fastest cell)`` in cm/s at the
    fastest moment. The mean is the flow through the cells over the area of the vessel."""
    flow = solve(
        net, Grid((4, 4, 4), (0.0, 0.0, 0.0), (cell_mm, cell_mm, cell_mm)), "cpu", profile=profile
    )
    beat = beat or aa.aortic_speeds(net, profile=profile)
    if flow.by_wave is None:
        groups, waves = (
            flow.speed[None],
            np.array([[waveform(beat, (i + 0.5) / 24) for i in range(24)]]),
        )
    else:
        groups, waves = flow.by_wave, wave_of_groups(net, beat, 24)
    middle = groups.mean(2)
    speed = torch.stack(
        [torch.tensordot(torch.as_tensor(w), middle, 1).norm(dim=0) for w in waves.T]
    ).amax(0)
    joins, along = net.joins(), flow.cells.along_mm
    for i, (name, path) in enumerate(net.parts.items()):
        own, end = flow.cells.part == i, float(path.places_mm[-1])
        at = np.linspace(2 * cell_mm, end - 2 * cell_mm, 40)
        carried = np.array([through(replace(flow, speed=g), name, at) for g in groups])
        area = math.pi * (path.radius_mm * path.scale_at(at)) ** 2
        mean = np.abs(waves.T @ carried).max(0) * flow.reference_mm2 / area
        clear = np.ones(len(at), bool)
        for part, place, other, _ in joins:
            clear &= (part != name) | (
                abs(at - place) > net.parts[other].widest_mm + path.radius_mm
            )
        beside = [float(speed[own & ((along - s).abs() <= cell_mm)].max()) for s in at[clear]]
        yield name, mean, np.array(beside) / mean[clear], float(speed[own].max())


@pytest.mark.parametrize(
    "name", ["thoracic", "whole_aorta", "pulmonary", "abdominal", "carotid", "willis"]
)
@pytest.mark.parametrize("seed", SEEDS)
def test_no_section_and_no_cell_is_faster_than_in_people(seed, name):
    net, cell_mm, beat = every_net(seed)[name]
    # The axis of a laminar flow has twice the mean.
    whole = 1.0 if beat is None else 1.5
    rows = sections(net, cell_mm, beat, "plug" if beat is None else "laminar")
    found = {part: (mean, beside, top) for part, mean, beside, top in rows}
    for part, (mean, beside, top) in found.items():
        assert mean.max() < bound(part) * (
            sharper(net) if bound(part) == BOUNDS["arch"] else 1.0
        ), part
        if part.startswith("communicating"):  # hardly any blood passes, but for its mouths
            continue
        coarse = net.least_mm()[part] < 4 * cell_mm
        assert not len(beside) or beside.max() < whole * (FORK if coarse else STRAIGHT), part
        joined = {part, *(other for own, _, other, _ in net.joins() if own == part)}
        assert top < whole * FORK * max(found[n][0].max() for n in joined), part


def sharper(net: VesselNet) -> float:
    """How much higher the peak of the arch's branches is over their mean than that of the heart. In the whole aorta the organs draw blood all
    through the beat, and with walls that do not give the other branches bring it: a limit of the model."""
    if not net.waves:
        return 1.0
    rest = wave_of_groups(net, aa.aortic_speeds(net), 24)[0]
    assert rest.min() > -0.2 * rest.max()
    ratio = float(rest.max() / rest.mean() * np.mean(aa.WAVE))
    assert ratio == pytest.approx(1.54, abs=0.02)
    return ratio


def test_a_net_that_narrows_without_branches_is_found():
    net = aa.pulmonary_net(record(3), 3)
    right = net.parts[RIGHT]
    thin = replace(right, scale=np.linspace(1.0, 3.2 / right.radius_mm, len(right.points_mm)))
    parts = {TRUNK: net.parts[TRUNK], RIGHT: thin, LEFT: net.parts[LEFT]}
    bad = VesselNet(parts, outflow=aa.LUNG_SHARES)
    top = {n: mean.max() for n, mean, *_ in sections(bad, 1.6, None, "plug")}
    assert top[RIGHT] > 4 * bound(RIGHT) and top[TRUNK] < bound(TRUNK)


@cache
def lungs() -> tuple[VesselNet, NetFlow]:
    net = aa.pulmonary_net(record(3))
    return net, solve(net, Grid((4, 4, 4), (0.0, 0.0, 0.0), (1.6, 1.6, 1.6)), "cpu", profile="plug")


@pytest.mark.parametrize("group", PUBLISHED)
def test_the_arteries_of_the_lungs_are_as_fast_as_in_healthy_adults(group):
    net, flow = lungs()
    # The output is what these people had, from the flow of the trunk; the shares of the lungs are those of the first three groups. The rest is the test.
    flow_ml_s = PUBLISHED[group][TRUNK][1][0]
    reference = flow_ml_s / (flow.reference_mm2 / 100)
    for name, ((fast, fast_sd), (most, most_sd)) in PUBLISHED[group].items():
        end = float(net.parts[name].places_mm[-1])
        at = end - 22.0 if name == TRUNK else 20.0
        here = (flow.cells.part == list(net.parts).index(name)) & (
            (flow.cells.along_mm - at).abs() < 4
        )
        top = float(flow.unit.norm(dim=0)[here].quantile(0.95)) * reference
        assert abs(top - fast) < 1.5 * fast_sd, name
        assert abs(float(through(flow, name, [at])[0]) * flow_ml_s - most) < most_sd, name


def test_the_calibres_lie_between_diastole_and_systole():
    for name, (least, most) in DIAMETERS.items():
        assert least < aa.LUNGS[name][0] <= most
    total = sum(PUBLISHED[g][n][1][0] for g in ("20-39", "40-59", "60-80") for n in (RIGHT, LEFT))
    right = sum(PUBLISHED[g][RIGHT][1][0] for g in ("20-39", "40-59", "60-80"))
    assert aa.LUNG_SHARES[RIGHT] == pytest.approx(100 * right / total, abs=2.0)


@pytest.mark.parametrize("seed", range(24))
def test_the_vessels_get_no_smaller_and_no_faster_where_they_divide(seed):
    net = aa.pulmonary_net(record(seed), seed)
    assert sum(net.outflow.values()) == pytest.approx(1.0)
    for name, share in aa.LUNG_SHARES.items():
        path, own = net.parts[name], [n for n, v in aa.LOBES.items() if v[0] == name]
        assert 100 * sum(net.outflow[n] for n in (name, *own)) == pytest.approx(share)
        area = lambda s, path=path: float(path.radius_mm * path.scale_at(np.array([s]))[0]) ** 2  # noqa: E731
        fork, left = share / area(0.0), share
        for n in own:
            place = next(at for part, _, other, at in net.joins() if (part, other) == (n, name))
            wide, flow = net.parts[n].radius_mm ** 2, 100 * net.outflow[n]
            before, behind = area(place), area(place + 2 * path.radius_mm + 1.0)
            left -= flow
            assert wide + behind > 0.99 * before
            assert max(flow / wide, left / behind) < 1.02 * fork
        assert left / area(float(path.places_mm[-1])) < 1.02 * fork
