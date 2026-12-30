"""How much blood passes the kidneys to the legs, and with it how much runs down the aorta at the peak of the beat."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import cache

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body, through
from spectramr_io import aorta_anatomy as aa
from spectramr_io.vessel_anatomy import aortic_net
from spectramr_io.vessel_net import solve
from spectramr_io.vessel_waves import wave_of_groups
from test_aorta_published import PUBLISHED, SMALL

YOUNG = 23.5
#: The highest flow of the descending aorta over that of the ascending one: 283.9 of 432.9 ml/s in ten men and nine women of 25 years, over four planes
#: down to the diaphragm (doi:10.1002/jmri.70405, fasting), and 245 of 396 in 15 people of 51 years (doi:10.1007/s10554-016-0938-5, table 2, 4-D flow).
DOWN = {YOUNG: 283.9 / 432.9, 44.5: 245 / 396}
#: The highest mean speed below the renal arteries in cm/s, mean and standard deviation (doi:10.1016/j.jocmr.2024.101083, table 4).
BELOW = {("male", YOUNG): (59.7, 8.5), ("female", YOUNG): (57.3, 8.5), ("male", 44.5): (50.3, 10.3)}

#: What the arteries of the organs take, over 66 with 13 for the legs.
ORGANS = {"coeliac": 14.0, "mesenteric": 16.0, "renal_left": 11.5, "renal_right": 11.5}


def net_of(sex, age):
    return aa.whole_aorta_net(body(step=5.0, slices=3)[0].record, sex=sex, age=age)


@cache
def beat_of(sex, age):
    """``(share of the highest ascending flow that runs down, highest mean speed below the kidneys)`` at the output of these people."""
    net = net_of(sex, age)
    flow, path = solve(net, SMALL, "cpu", profile="plug"), net.parts["aorta"]
    mark, end = aa.landmarks_mm(path), float(path.places_mm[-1])
    fork = (mark["ascending"] + mark["arch"]) / 2
    up = [mark["ascending"], fork - 5.0]
    down = np.linspace(mark["isthmus"], mark["isthmus"] + 200, 4)
    # The renal arteries leave 95 mm above the fork; clear of both.
    below = np.linspace(end - 80, end - 15, 6)
    carried = np.array(
        [through(replace(flow, speed=g), "aorta", [*up, *down, *below]) for g in flow.by_wave]
    )
    wide = np.interp(age, aa.AGES, aa.CALIBRES[sex]["ascending"][0])
    peak = math.pi * (wide / 20) ** 2 * PUBLISHED[sex, age]["ascending"][0]
    beat = aa.aortic_speeds(net, output_l_min=peak * float(np.mean(aa.WAVE)) * 60 / 1000)
    top = np.abs(wave_of_groups(net, beat, 24).T @ carried).max(0)
    area = math.pi * (path.radius_mm * path.scale_at(below)) ** 2
    speed = top[6:] * flow.reference_mm2 / area
    return top[2:6].mean() / top[:2].mean(), float(speed.mean())


@pytest.mark.parametrize(("age", "share"), [(YOUNG, 0.9 / 2.9), (75.0, 0.9 / 2.3)])
def test_the_legs_take_the_measured_share_and_the_rest_keeps_its_own(age, share):
    out, belly = net_of("female", age).outflow, aortic_net(1.0).outflow
    legs = sum(v for n, v in out.items() if n.startswith("iliac"))
    down = sum(out[n] for n in belly)
    assert legs / down == pytest.approx(share)
    assert down / sum(out.values()) == pytest.approx(0.67 / sum(aa.SHARES.values()) * 100)
    assert out["coeliac"] / out["renal_left"] == pytest.approx(
        belly["coeliac"] / belly["renal_left"]
    )


def test_blood_runs_back_after_systole_on_the_way_to_the_legs_alone():
    waves = net_of("male", 44.5).waves
    legs = np.array(waves["iliac_left"].wave)
    assert waves["iliac_right"] == waves["iliac_left"]
    assert -legs[legs < 0].sum() / legs[legs > 0].sum() == pytest.approx(0.138)
    back = np.flatnonzero(legs < 0) / len(legs)
    assert back.min() > 1 / 3 and back.max() < 2 / 3
    assert all(min(waves[n].wave or (0.0,)) >= 0 for n in ("renal_left", "carotid_left"))


def test_the_flow_down_the_aorta_is_that_of_people():
    young = np.mean([beat_of(sex, YOUNG)[0] for sex in ("male", "female")])
    assert young == pytest.approx(DOWN[YOUNG], abs=0.05)
    assert beat_of("male", 44.5)[0] == pytest.approx(DOWN[44.5], abs=0.05)


@pytest.mark.parametrize(("sex", "age"), BELOW)
def test_the_aorta_below_the_kidneys_is_not_far_too_slow(sex, age):
    mean, sd = BELOW[sex, age]
    assert mean - 2.5 * sd < beat_of(sex, age)[1] < mean


def test_the_one_level_that_stays_slow_asks_for_more_blood_than_runs_down():
    """Speed times section behind the arch over that of the ascending aorta, from one table: the women of ``test_wall_reservoir.SLOW`` ask for a
    sixth more than was measured in ``DOWN``, the men of their age do not. At the measured share they are inside two standard deviations by a hair."""
    asked = {}
    for sex in ("male", "female"):
        path = net_of(sex, YOUNG).parts["aorta"]
        start = aa.landmarks_mm(path)["isthmus"]
        s = np.linspace(start, start + 160, 81)
        area = np.mean((path.scale_at(s)) ** 2)  # over the ascending section
        speed = PUBLISHED[sex, YOUNG]
        asked[sex] = speed["descending"][0] * area / speed["ascending"][0]
    assert asked["male"] < 1.1 * DOWN[YOUNG] < 1.14 * DOWN[YOUNG] < asked["female"]


def test_the_abdomen_alone_keeps_its_shares_and_takes_others():
    out = aortic_net().outflow
    assert out == {n: v / 66 for n, v in ORGANS.items()} | {
        "iliac_left": 6.5 / 66,
        "iliac_right": 6.5 / 66,
    }
    out = aortic_net(legs=0.4).outflow
    assert out["iliac_left"] + out["iliac_right"] == pytest.approx(0.4)
    assert all(out[n] == pytest.approx(0.6 * v / 53) for n, v in ORGANS.items())
    for legs in (0.0, 1.0):
        with pytest.raises(ValueError, match="legs"):
            aortic_net(legs=legs)
