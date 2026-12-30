"""The joints of a connected body: skin, cord, windpipe, aorta and liver go on from one anatomy into the next, over seeds and breath."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from scipy import ndimage
from spectramr_io import _native
from spectramr_io import body_joints as bj
from spectramr_io.connected_body import STATIONS, Body, render_body

CELL = 2.0
AT = (np.arange(240) + 0.5) * CELL - 240.0 - CELL / 2
DIAPHRAGM, NECK = STATIONS[2].low_mm, STATIONS[3].low_mm
SEEDS, BREATHS = range(1, 7), (0.0, 1.0)


@cache
def sides(seed, z, breath):
    """The labels just below and just above the height ``z``."""
    out = [
        render_body(
            Body(seed), matrix=240, fov_mm=480, field_t=3.0, plane="axial", centre_mm=(0.0, 0.0, z + d), oversample=1, phase=(breath, 0.0)
        )[0]
        for d in (-0.01, 0.01)
    ]  # fmt: skip
    names = out[0].label_names
    return tuple(m.labels.numpy() for m in out), names


def middle(a, code, x):
    """The centre ``(x, y)`` of the largest region of ``code`` between the two ``x``."""
    pieces, n = ndimage.label((a == code) & ((x[0] < AT) & (x[1] > AT))[None])
    assert n, "not drawn"
    big = 1 + int(np.argmax(ndimage.sum(pieces > 0, pieces, range(1, n + 1))))
    rows, cols = np.nonzero(pieces == big)
    return AT[cols].mean(), AT[rows].mean()


@pytest.mark.parametrize("breath", BREATHS)
@pytest.mark.parametrize("z", [DIAPHRAGM, NECK])
def test_the_skin_goes_on(z, breath):
    for seed in SEEDS:
        (a, b), _ = sides(seed, z, breath)
        assert ((a != 0) ^ (b != 0)).sum() < 0.045 * (a != 0).sum(), seed


@pytest.mark.parametrize("breath", BREATHS)
def test_aorta_cava_and_cord_go_on_through_the_diaphragm(breath):
    for seed in SEEDS:
        (a, b), names = sides(seed, DIAPHRAGM, breath)
        for name, x, most in (
            ("blood", (2, 24), 8.0),
            ("blood", (-28, -6), 8.0),
            ("csf", (-20, 20), 5.0),
        ):
            p, q = (middle(v, names.index(name), x) for v in (a, b))
            assert np.hypot(p[0] - q[0], p[1] - q[1]) < most, (seed, name, x, p, q)


@pytest.mark.parametrize("breath", BREATHS)
def test_windpipe_and_cord_go_on_into_the_neck(breath):
    for seed in SEEDS:
        (a, b), names = sides(seed, NECK, breath)
        for name in ("gas", "csf"):
            p, q = (middle(v, names.index(name), (-20, 20)) for v in (a, b))
            assert np.hypot(p[0] - q[0], p[1] - q[1]) < 6.0, (seed, name, p, q)


@pytest.mark.parametrize("breath", BREATHS)
def test_the_liver_and_the_kidneys_go_on_under_the_dome(breath):
    for seed in SEEDS:
        (a, b), names = sides(seed, DIAPHRAGM, breath)
        p, q = (v == names.index("liver") for v in (a, b))
        assert 2 * (p & q).sum() > 0.9 * (p.sum() + q.sum()), seed
        p, q = (
            np.isin(v, [names.index(n) for n in ("renal_cortex", "renal_medulla")]) for v in (a, b)
        )
        assert 2 * (p & q).sum() >= 0.8 * (p.sum() + q.sum()), seed


def test_every_station_breathes_as_deep_as_the_others():
    how: dict[str, Any] = {
        "matrix": 16,
        "fov_mm": 480,
        "field_t": 3.0,
        "plane": "axial",
        "oversample": 1,
    }
    for seed in SEEDS:
        tops = []
        for z in (0.0, 190.0):
            r = [
                render_body(Body(seed), centre_mm=(0.0, 0.0, z), phase=(b, 0.0), **how)[0].record[
                    "stations"
                ]
                for b in BREATHS
            ]
            (name,) = r[0]
            key = "liver_centre_mm" if name == "abdomen" else "diaphragm_top_mm"
            tops.append(np.subtract(r[0][name][key], r[1][name][key])[-1])
        assert tops[0] == pytest.approx(tops[1], abs=1e-6) and tops[0] > 5.0


def outline(width, height, canal):
    y = np.arange(-height + 1.0, height, 2.0)
    half = width * np.sqrt(1 - (y / height) ** 2)
    return bj.Outline(y, -half, half, {"canal": canal} if canal is not None else {})


def moved(joint, side, z, x, y):
    warp = joint.warp(side, z)
    assert warp is not None
    return warp.to_body(x, y)


def test_a_joint_makes_skin_and_canal_meet_and_fades():
    lower, upper = outline(170.0, 110.0, 70.0), outline(150.0, 100.0, 88.0)
    j = bj.joint(0.0, 60.0, 0.5, ("airway", "canal"), lower, upper, (0.0, 10.0))
    assert j.names == ("canal",)
    canal = [moved(j, side, 0.0, 0.0, y + d) for side, y, d in ((0, 70.0, 0.0), (1, 88.0, 10.0))]
    assert canal[0] == pytest.approx(canal[1], abs=1e-9)
    front = [
        moved(j, side, 0.0, 0.0, y + d)[1] for side, y, d in ((0, -110.0, 0.0), (1, -100.0, 10.0))
    ]
    assert front[0] == pytest.approx(front[1], abs=1e-9)
    assert j.warp(0, -60.0) is None and j.warp(1, 60.0) is None and j.warp(1, -5.0) is not None
    near, far = (abs(moved(j, 1, z, 100.0, 0.0)[0] - 100.0) for z in (1.0, 50.0))
    assert near > 3 * far


def test_a_mark_that_one_side_lacks_is_left_out():
    j = bj.joint(
        0.0,
        60.0,
        0.5,
        ("canal",),
        outline(170.0, 110.0, None),
        outline(150.0, 100.0, 88.0),
        (0.0, 0.0),
    )
    assert j.record()["meet"] == ["skin"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_bands_of_a_slice_go_in_few_launches(monkeypatch):
    seen, real = [], _native.gpu_patient_render
    monkeypatch.setattr(
        _native, "gpu_patient_render", lambda *a: (seen.append(len(a[3])), real(*a))[1]
    )
    render_body(
        Body(3), matrix=(96, 96), fov_mm=(960.0, 480.0), field_t=3.0, plane="sagittal",
        centre_mm=(0.0, 0.0, 165.0), device="cuda",
    )  # fmt: skip
    assert sum(seen) > 10 * len(seen)


@pytest.mark.parametrize("seed", [2, 5, 6])
def test_a_cut_that_grazes_the_neck_has_a_smooth_end(seed):
    # Below the joint with the head the neck gets narrower with the height.
    top = STATIONS[4].low_mm
    for x in (-62.0, -60.0, -58.0, 58.0, 60.0, 62.0):
        (cut,) = render_body(
            Body(seed), matrix=(35, 120), fov_mm=(70.0, 240.0), field_t=3.0, plane="sagittal", centre_mm=(x, 20.0, top - 36.0), oversample=1
        )  # fmt: skip
        skin = np.pad(cut.labels.numpy() != 0, ((0, 0), (1, 1)))
        skin = skin[skin.any(1)][1:]  # the first row only touches the skin
        pieces = (np.diff(skin.astype(int), axis=1) == 1).sum(1)
        assert pieces.max() == 1, (x, pieces)
        ends = np.array([[r.argmax(), r[::-1].argmax()] for r in skin])
        steps = np.abs(np.diff(ends, axis=0))[1:]  # there it is round
        assert steps.max() <= 5, (x, steps.max())
