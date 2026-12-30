"""One body from head to pelvis: each anatomy at its height, no step in the skin, one frame for every plane."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import connected_body
from spectramr_io import patient_twin as pt
from spectramr_io.connected_body import PLANES, STATIONS, TOP_MM, Body, render_body
from spectramr_io.demographics import Demographics
from spectramr_io.tissue_ops import tissue_mask

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BODY = Body(3)


def whole(body=BODY, **kw):
    how: dict[str, Any] = {
        "matrix": (240, 120), "fov_mm": (960, 480), "field_t": 3.0, "oversample": 1, "centre_mm": (0.0, 0.0, 165.0),
    }  # fmt: skip
    return render_body(body, **(how | kw))


FIELDS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def at(z, body=BODY, **kw):
    how: dict[str, Any] = {"matrix": 128, "fov_mm": 480, "field_t": 3.0, "plane": "axial"}
    return render_body(body, centre_mm=(0.0, 0.0, z), **(how | kw))[0]


def test_an_axial_slice_is_that_of_the_anatomy():
    for name in ("abdomen", "prostate", "thorax"):
        station = next(s for s in STATIONS if s.anatomy == name)
        alone = pt.render_patient(
            pt.PatientSpec(name, "healthy", 3, details=station.details),
            matrix=128,
            fov_mm=480,
            field_t=3.0,
        )
        for field in FIELDS:
            assert torch.equal(getattr(at(station.at_mm), field), getattr(alone, field)), (
                name,
                field,
            )


def test_a_coronal_field_of_view_holds_the_organs_in_their_order():
    # The neck lies further back than the bladder.
    cuts = whole(centre_mm=(0.0, -10.0, 165.0), slices=3, slice_mm=30.0)
    maps = cuts[0]
    rows = torch.arange(240)
    middle = []
    for organ in ("white_matter", "thyroid", "lung", "liver", "urine"):
        held = torch.stack([tissue_mask(m, organ).any(1) for m in cuts]).any(0)
        assert held.any(), organ
        middle.append(float(rows[held].float().mean()))
    assert middle == sorted(middle)
    assert set(maps.record["stations"]) == {s.anatomy for s in STATIONS}


def test_the_skin_has_no_step_where_two_anatomies_meet():
    for plane, fine in (("coronal", 2.0), ("sagittal", 2.0)):
        (maps,) = whole(matrix=(480, 240), plane=plane)
        width = (maps.labels != 0).sum(1).float() * fine
        for joint in STATIONS[1:]:
            row = round((165.0 + 480.0 - joint.low_mm) / fine)
            near = width[row - 2 : row + 2]
            assert float(near.max() - near.min()) <= 14.0, (plane, joint.anatomy)


def test_the_planes_cut_one_body():
    # The line along x through one point, from an axial and from a coronal slice.
    how: dict[str, Any] = {
        "matrix": 121,
        "fov_mm": 484,
        "field_t": 3.0,
        "oversample": 1,
        "centre_mm": (0.0, 10.0, 40.0),
    }
    cut = {p: render_body(BODY, plane=p, **how)[0].labels for p in PLANES}
    assert torch.equal(cut["axial"][60], cut["coronal"][60])
    assert torch.equal(cut["axial"][:, 60], cut["sagittal"][60])
    assert torch.equal(cut["coronal"][:, 60], cut["sagittal"][:, 60])


def test_nothing_lies_beyond_the_head_and_the_pelvis():
    for z in (TOP_MM + 5, STATIONS[0].low_mm - 5):
        maps = at(z)
        assert not maps.labels.any() and not maps.pd.any() and float(maps.t1_ms.min()) > 0


def test_breath_moves_the_trunk_and_not_the_head():
    rest, full = (whole(phase=(b, 0.0))[0].labels for b in (0.0, 1.0))
    moved = (rest != full).any(1)
    neck = round((165.0 + 480.0 - STATIONS[3].low_mm) / 4)
    assert moved[neck:].any() and not moved[:neck].any()


def test_a_part_may_be_ill_or_aged():
    tumour = replace(pt.PatientSpec("brain", "tumour", 3), demographics=Demographics(60, "male"))
    maps = at(STATIONS[4].at_mm, Body(3, (tumour,)))
    assert int(maps.lesion.sum()) > 0
    assert maps.record["stations"]["brain"]["demographics"]["age_years"] == 60.0
    assert not torch.equal(maps.labels, at(STATIONS[4].at_mm).labels)


@pytest.mark.parametrize(("part", "gone"), [(None, None), ("heart", "thorax")])
def test_a_heart_may_take_the_place_of_the_chest(part, gone):
    body = Body(3, (pt.PatientSpec(part, "infarct", 3, severity=1.0),) if part else ())
    maps = at(190.0, body)
    assert set(maps.record["stations"]) == {part or "thorax"} and ("thorax" in maps.record) == (
        gone is None
    )
    assert bool(maps.lesion.any()) == (part is not None)


@pytest.mark.parametrize(
    "disease", sorted(p for a, p, _ in pt.list_patients() if a == "thorax" and p != "healthy")
)
def test_every_disease_of_the_chest_shows_in_a_body(disease):
    sick = Body(2, (pt.PatientSpec("thorax", disease, 2, severity=0.8),))
    how: dict[str, Any] = {
        "matrix": 96,
        "fov_mm": 480,
        "field_t": 3.0,
        "oversample": 1,
        "plane": "axial",
        "slices": 28,
        "slice_mm": 10.0,
    }
    layers, plain = (render_body(b, centre_mm=(0.0, 0.0, 200.0), **how) for b in (sick, Body(2)))
    lesion, before = (
        torch.stack([m.lesion for m in layers]) > 0,
        torch.stack([m.labels for m in plain]),
    )
    now = torch.stack([m.labels for m in layers])
    assert int(lesion.sum()) > 3
    assert torch.equal(now[~lesion], before[~lesion])


def test_refusals():
    with pytest.raises(ValueError, match="no place in the body"):
        Body(3, (pt.PatientSpec("knee", "healthy", 3),))
    with pytest.raises(ValueError, match="has seed 4"):
        Body(3, (pt.PatientSpec("brain", "healthy", 4),))
    with pytest.raises(ValueError, match="names an anatomy twice"):
        Body(3, (pt.PatientSpec("brain", "healthy", 3),) * 2)
    with pytest.raises(ValueError, match="'heart' takes the place of 'thorax'"):
        Body(3, tuple(pt.PatientSpec(a, "healthy", 3) for a in ("heart", "thorax")))
    with pytest.raises(ValueError, match="fatty liver"):
        Body(3, (pt.PatientSpec("abdomen", "fatty_liver", 3),))
    with pytest.raises(ValueError, match="plane 'oblique'"):
        whole(plane="oblique")
    with pytest.raises(ValueError, match="must be positive"):
        whole(fov_mm=0.0)


@NEEDS
@pytest.mark.parametrize("plane", sorted(PLANES))
def test_cuda_draws_the_body_of_the_cpu(plane):
    host, device = (whole(plane=plane, slices=2, device=d) for d in ("cpu", "cuda"))
    for a, b in zip(host, device, strict=True):
        assert b.pd.device.type == "cuda"
        assert float((a.labels != b.labels.cpu()).float().mean()) < 1e-4
        assert float(((a.pd - b.pd.cpu()).abs() > 1e-4).float().mean()) < 1e-4


def test_joints_are_kept_for_a_body_and_not_for_another():
    spread: Any = [0.05, 0.05, 0.05, 0.05]
    body = Body(3, (pt.PatientSpec("thorax", "healthy", 3, tissue_cv=spread),))
    cut: dict[str, Any] = {"matrix": 24, "fov_mm": 480.0, "field_t": 3.0, "plane": "axial"}
    connected_body._joints.cache_clear()
    first = render_body(body, **cut)[0].record["joints"]
    assert render_body(body, **cut)[0].record["joints"] == first
    assert connected_body._joints.cache_info().misses == 1
    render_body(Body(4), **cut)
    spread[0] = 0.02
    render_body(body, **cut)
    assert connected_body._joints.cache_info().misses == 3
