"""Structures drawn on request, and the diseases that change a whole organ or tear a structure of the knee."""

from __future__ import annotations

import zlib
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from _patient import GRIDS, render
from spectramr_io import gpu
from spectramr_io import patient_twin as pt
from spectramr_io.patient_susceptibility import patient_b0
from spectramr_io.patient_volume import render_volume

#: Checksum of the labels of every patient without details, seeds 0 and 7, three slices each.
BEFORE = {
    ("brain", "healthy"): 1453371351,
    ("brain", "multiple_sclerosis"): 3638286555,
    ("brain", "stroke"): 402642716,
    ("brain", "tumour"): 290252898,
    ("knee", "healthy"): 4033296407,
    ("knee", "cartilage_damage"): 3517479974,
    ("heart", "healthy"): 394813816,
    ("heart", "infarct"): 1029503688,
    ("abdomen", "healthy"): 3424422145,
    ("abdomen", "liver_lesion"): 3268483493,
    ("abdomen", "fatty_liver"): 1894620376,
    ("prostate", "healthy"): 2101865713,
    ("prostate", "cancer"): 3268362752,
}  # fmt: skip
NAMES = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def volume(spec, slices, mm, *, matrix=112, fov=None, offset=0, **kw):
    fov = fov or GRIDS[spec.anatomy]["fov_mm"]
    return render_volume(
        spec,
        matrix=matrix,
        fov_mm=fov,
        slices=slices,
        slice_mm=mm,
        field_t=3.0,
        offset=offset,
        **kw,
    )


def ml(stack, *names):
    cell = (
        stack[0].slice_mm
        * stack[0].fov_mm[0]
        / stack[0].pd.shape[0]
        * stack[0].fov_mm[1]
        / stack[0].pd.shape[1]
    )
    codes = torch.tensor([stack[0].label_names.index(n) for n in names])
    return sum(int(torch.isin(m.labels.cpu(), codes).sum()) for m in stack) * cell * 1e-3


@pytest.mark.parametrize("anatomy,pathology", sorted(BEFORE))
def test_a_patient_without_details_is_drawn_as_before(anatomy, pathology):
    fov = {"brain": 224, "knee": 80, "heart": 380, "abdomen": 400, "prostate": 400}[anatomy]
    crc = 0
    for seed in (0, 7):
        for index in (-1, 0, 2):
            spec = pt.PatientSpec(anatomy, pathology, seed)
            maps = pt.render_patient(spec, matrix=128, fov_mm=fov, field_t=3.0, slice_index=index)
            crc = zlib.crc32(maps.labels.numpy().tobytes(), crc)
    assert crc == BEFORE[anatomy, pathology]


@pytest.mark.parametrize("detail,anatomy", pt.list_details())
def test_a_detail_changes_the_patient_and_leaves_its_draws(detail, anatomy):
    plain = pt.PatientSpec(anatomy, "healthy", 4)
    more = pt.PatientSpec(anatomy, "healthy", 4, details=(detail,))
    heights = {
        "brain": (28, 4.0),
        "knee": (16, 3.0),
        "abdomen": (8, 6.0),
        "heart": (48, 3.0),
        "fetus": (24, 6.0),
        "prostate": (12, 6.0),
        "lumbar_spine": (12, 5.0),
        "neck": (16, 6.0),
        "female_pelvis": (12, 6.0),
        "thorax": (28, 10.0),
    }[anatomy]
    a, b = (volume(s, *heights, matrix=128) for s in (plain, more))
    assert any(not torch.equal(x.labels, y.labels) for x, y in zip(a, b, strict=True))
    # A part of a body has the organs of its true shape.
    solid = ["true_shape"] if detail == "joined" and anatomy in ("abdomen", "prostate") else []
    assert b[0].record["details"] == [*solid, detail] and "details" not in a[0].record
    c = volume(more, *heights, matrix=128)
    assert all(torch.equal(x.t1_ms, y.t1_ms) for x, y in zip(b, c, strict=True))
    # A tissue that both have keeps its values.
    for name in ("fat", "muscle", "white_matter", "marrow"):
        x, y = (
            torch.cat([m.t1_ms[m.labels == m.label_names.index(name)] for m in s]) for s in (a, b)
        )
        if len(x) and len(y):
            assert float(x.median()) == pytest.approx(float(y.median()), rel=0.01)


def test_details_are_refused_by_name():
    with pytest.raises(ValueError, match="sinuses"):
        render(pt.PatientSpec("knee", "healthy", 1, details=("sinuses",)))
    with pytest.raises(ValueError, match="wings"):
        render(pt.PatientSpec("brain", "healthy", 1, details=("wings",)))
    one: Any = "gyri"
    with pytest.raises(TypeError, match="tuple of names"):
        render(pt.PatientSpec("brain", "healthy", 1, details=one))


def test_the_sinuses_hold_air_and_bend_the_field_above_them():
    plain, air = (pt.PatientSpec("brain", "healthy", 4, details=d) for d in ((), ("sinuses",)))
    stack = volume(air, 30, 4.0, offset=-10, fov=260)
    said = stack[0].record["air_ml"]
    assert 20 < ml(stack, "gas") < 90 and set(said) >= {
        "frontal_sinus",
        "sphenoid",
        "maxillary_sinus",
        "mastoid",
    }
    how: dict[str, Any] = {
        "matrix": 64,
        "fov_mm": 256,
        "field_t": 3.0,
        "oversample": 1,
        "offset_mm": -32.0,
        "shim": 2,
    }
    a, b = (patient_b0(s, **how) for s in (plain, air))
    head = render(air, matrix=64, fov_mm=256, oversample=1).pd > 0.3
    assert float((b - a)[head].abs().max()) > 40.0


def test_dementia_shrinks_the_hippocampus_and_widens_the_ventricles():
    healthy = pt.PatientSpec("brain", "healthy", 4, details=("hippocampus",))
    a = volume(healthy, 30, 4.0, matrix=160)
    got = [
        volume(pt.PatientSpec("brain", "dementia", 4, severity=s), 30, 4.0, matrix=160)
        for s in (0.3, 0.9)
    ]
    assert ml(a, "ventricle") < ml(got[0], "ventricle") < ml(got[1], "ventricle")
    assert ml(a, "white_matter") > ml(got[1], "white_matter")
    left = [s[0].record["hippocampus_left"] for s in got]
    assert left == pytest.approx([1 - 0.3 * 0.3, 1 - 0.3 * 0.9], abs=0.02)
    assert got[0][0].record["hippocampus_mm3"] > got[1][0].record["hippocampus_mm3"]
    assert all(not bool((m.lesion > 0).any()) for m in got[1])


def test_cardiomyopathies_change_the_wall_and_the_chamber():
    shape = {}
    for name in ("healthy", "hypertrophic_cardiomyopathy", "dilated_cardiomyopathy"):
        maps = render(pt.PatientSpec("heart", name, 4))
        blood, wall = (
            int((maps.labels == maps.label_names.index(n)).sum()) for n in ("blood", "myocardium")
        )
        shape[name] = blood, wall
    assert shape["hypertrophic_cardiomyopathy"][1] > 1.15 * shape["healthy"][1]
    assert shape["hypertrophic_cardiomyopathy"][0] < shape["healthy"][0]
    assert shape["dilated_cardiomyopathy"][0] > 1.2 * shape["healthy"][0]


@pytest.mark.parametrize(
    "pathology,stages,label",
    [("ligament_tear", ("partial", "complete"), "ligament_tear"),
     ("meniscus_tear", ("horizontal", "vertical"), "meniscus_tear")],
)  # fmt: skip
def test_a_tear_lies_in_its_structure(pathology, stages, label):
    seen = []
    for stage in stages:
        spec = pt.PatientSpec("knee", pathology, 4, stage=stage, severity=0.8)
        stack = volume(spec, 21, 3.0, matrix=168)
        code = stack[0].label_names.index(label)
        lesion = torch.stack([m.lesion > 0 for m in stack])
        assert torch.equal(lesion, torch.stack([m.labels == code for m in stack]))
        assert 0 < ml(stack, label) < 6 and stack[0].record["stage"] == stage
        seen.append(lesion)
    assert not torch.equal(*seen)


@pytest.mark.skipif(
    not (gpu.available() and torch.cuda.is_available()), reason="needs a CUDA device"
)
@pytest.mark.parametrize(
    "anatomy,pathology,details,offset",
    [("brain", "healthy", ("sinuses", "gyri", "hippocampus"), -5), ("brain", "dementia", (), -2),
     ("knee", "healthy", ("ligaments", "patellar_cartilage"), 0), ("knee", "ligament_tear", (), 0),
     ("knee", "meniscus_tear", (), 2), ("heart", "hypertrophic_cardiomyopathy", (), 0),
     ("heart", "dilated_cardiomyopathy", (), 0)],
)  # fmt: skip
def test_cuda_draws_the_patient_of_the_cpu(anatomy, pathology, details, offset):
    spec = pt.PatientSpec(anatomy, pathology, 4, details=details)
    how: dict[str, Any] = {"matrix": 128, "offset": offset}
    host = volume(spec, 9, 4.0, **how)
    for a, b in zip(host, volume(spec, 9, 4.0, device="cuda", **how), strict=True):
        for name in NAMES:
            x, y = getattr(a, name), getattr(b, name).cpu()
            unlike = float((x != y).float().mean()) if name in ("labels",) else 0.0
            assert unlike < 1e-4, name
            if name != "labels":
                near = (x - y).abs() <= 2e-4 * x.abs().clamp_min(1.0)
                assert float((~near).float().mean()) < 1e-4, name
