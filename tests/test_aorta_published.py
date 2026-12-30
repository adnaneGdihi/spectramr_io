"""The speeds of the healthy and of the dissected aorta against published 4-D flow, one row a level."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from _aorta import body
from spectramr_io import aorta_anatomy as aa
from spectramr_io import aorta_disease as ad
from spectramr_io.vessel_net import Grid, solve
from spectramr_io.vessel_waves import wave_of_groups

SMALL = Grid((4, 4, 4), (0.0, 0.0, 0.0), (2.5, 2.5, 2.5))
#: Mean speed over a segment at its highest over the beat, cm/s, mean and standard deviation in 191 healthy adults (Ramaekers 2024,
#: doi:10.1016/j.jocmr.2024.101083, table 4); at the ages of the columns.
PUBLISHED = {
    ("male", 23.5): {
        "ascending": (64.1, 10.8),
        "arch": (56.7, 7.5),
        "descending": (85.7, 10.3),
        "diaphragm": (94.0, 13.1),
    },
    ("male", 44.5): {
        "ascending": (53.6, 10.2),
        "arch": (47.2, 8.7),
        "descending": (69.3, 8.2),
        "diaphragm": (72.0, 9.1),
    },
    ("male", 65.0): {
        "ascending": (47.0, 8.2),
        "arch": (38.2, 8.4),
        "descending": (55.5, 9.9),
        "diaphragm": (60.4, 10.9),
    },
    ("female", 23.5): {
        "ascending": (55.8, 7.4),
        "arch": (51.8, 8.2),
        "descending": (80.6, 6.2),
        "diaphragm": (87.2, 13.1),
    },
    ("female", 44.5): {
        "ascending": (50.4, 9.2),
        "arch": (45.7, 10.3),
        "descending": (68.3, 9.8),
        "diaphragm": (71.2, 10.0),
    },
    ("female", 65.0): {
        "ascending": (38.4, 6.9),
        "arch": (32.2, 6.5),
        "descending": (46.5, 5.5),
        "diaphragm": (54.2, 7.2),
    },
}


def healthy(**kw):
    return aa.thoracic_net(body(step=5.0, slices=3)[0].record, **kw)


def beat_of_people(net, sex, age):
    """The beat at the output that these people had: their ascending aorta times the speed in it. The other levels are the test."""
    wide = np.interp(age, aa.AGES, aa.CALIBRES[sex]["ascending"][0])
    peak = math.pi * (wide / 20) ** 2 * PUBLISHED[sex, age]["ascending"][0]  # ml/s
    return aa.aortic_speeds(net, output_l_min=peak * float(np.mean(aa.WAVE)) * 60 / 1000)


@lru_cache(maxsize=8)
def speeds(sex, age):
    """The mean speed of each segment at the peak of the beat."""
    net = healthy(sex=sex, age=age)
    flow, mark = solve(net, SMALL, "cpu", profile="plug"), aa.landmarks_mm(net.parts["aorta"])
    beat = beat_of_people(net, sex, age)
    speed, a = flow.unit.norm(dim=0) * beat.systolic_cm_s, flow.cells.along_mm
    first = (mark["ascending"] + mark["arch"]) / 2 + 10  # where the brachiocephalic artery leaves
    cuts = [mark["junction"], first, mark["isthmus"], mark["isthmus"] + 160, mark["isthmus"] + 250]
    names = ("ascending", "arch", "descending", "diaphragm")
    own = flow.cells.part == 0
    return {
        n: float(speed[own & (a > lo) & (a < hi)].mean())
        for n, lo, hi in zip(names, cuts, cuts[1:], strict=False)
    }


def test_the_output_of_the_module_is_that_of_the_men():
    beat, wide = aa.aortic_speeds(healthy()), aa.CALIBRES["male"]["ascending"][0]
    flow = [
        math.pi * (d / 20) ** 2 * PUBLISHED["male", a]["ascending"][0]
        for a, d in zip(aa.AGES, wide, strict=True)
        if ("male", a) in PUBLISHED
    ]
    own = beat.systolic_cm_s * math.pi * (healthy().parts["aorta"].radius_mm / 10) ** 2
    assert own == pytest.approx(np.mean(flow), rel=0.05)


@pytest.mark.parametrize("level", ["ascending", "arch", "descending", "diaphragm"])
@pytest.mark.parametrize(("sex", "age"), PUBLISHED)
def test_the_speed_at_every_level_is_that_of_healthy_adults(sex, age, level):
    mean, sd = PUBLISHED[sex, age][level]
    assert abs(speeds(sex, age)[level] - mean) < 2 * sd


#: At the coeliac artery of 16 people with a dissection (Liu 2018, doi:10.1038/s41598-018-27249-9, table 3), mean and standard deviation in
#: the true and the false lumen: the peak speed in cm/s and the share of the forward flow that comes back.
LUMENS = {"peak": ((112.4, 55.8), (50.8, 11.8)), "back": ((0.045, 0.131), (0.228, 0.245))}
#: Net volume a beat of the false lumen over that of both, there and over all four levels: 12.9 of 45.4 and 9.44 of 29.05 ml.
FALSE_SHARE = (0.28, 0.33)


def lumens(sick, beat):
    """``(peak speed, net flow, share that comes back)`` of the true and the false lumen at 60 % of the flap."""
    flow, said = solve(sick.net, SMALL, "cpu", profile="plug"), sick.record
    side, w = flow.cells.flap.side, np.array(aa.WAVE)
    place = said["from_mm"] + 0.6 * (said["to_mm"] - said["from_mm"])
    here = (flow.cells.part == 0) & ((flow.cells.along_mm - place).abs() < 8)
    mean, swing = flow.unit, flow.by_wave[-1].mean(1)
    out = []
    for k in (1, 2):
        own = here & (side == k)
        down = [-float(v[2][own].sum()) for v in (mean, swing)]
        over = down[0] * w + down[1] * (w - w.mean())
        top = (mean + swing * (1 - w.mean()))[:, own].norm(dim=0).quantile(0.95)
        out.append(
            (
                beat.systolic_cm_s * float(top),
                over.mean(),
                -over.clip(max=0).sum() / over.clip(min=0).sum(),
            )
        )
    return out


@pytest.mark.parametrize("severity", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("disease", ["dissection_a", "dissection_b"])
def test_the_true_lumen_is_fast_and_the_false_one_slow_and_partly_reversed(disease, severity):
    net = healthy()
    true, false = lumens(ad.diseased_aorta(net, disease, severity), aa.aortic_speeds(net))
    for own, (mean, sd) in zip((true, false), LUMENS["peak"], strict=True):
        assert abs(own[0] - mean) < 2 * sd
    for own, (mean, sd) in zip((true, false), LUMENS["back"], strict=True):
        assert abs(own[2] - mean) < 2 * sd
    assert true[0] > 1.5 * false[0]
    assert false[2] > true[2] + 0.1
    assert false[1] / (true[1] + false[1]) == pytest.approx(np.mean(FALSE_SHARE), abs=0.12)


@pytest.mark.parametrize("severity", [0.0, 0.5, 0.8])
@pytest.mark.parametrize("disease", ["dissection_a", "dissection_b"])
def test_no_cell_beside_a_flap_is_faster_than_a_tear_lets_it(disease, severity):
    # 2.5 m/s is above every speed in the 16 people; a leak round the flap or through a branch gave 3 to 8.
    net = healthy()
    sick, beat = ad.diseased_aorta(net, disease, severity).net, aa.aortic_speeds(net)
    flow, waves = solve(sick, SMALL, "cpu", profile="plug"), wave_of_groups(sick, beat, 24)
    parts = flow.by_wave.mean(2)
    top = max(
        float(sum(w * u for w, u in zip(at, parts, strict=True)).norm(dim=0).max())
        for at in waves.T
    )
    assert top < 250
