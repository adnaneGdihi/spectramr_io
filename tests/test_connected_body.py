"""One body from head to pelvis: each anatomy at its height, no step in the skin, one frame for every plane."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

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
    for name in ("abdomen", "prostate", "heart"):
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
    (maps,) = whole(centre_mm=(0.0, -20.0, 165.0))
    rows = torch.arange(240)
    middle = []
    for organ in ("white_matter", "thyroid", "lung", "liver", "urine"):
        held = tissue_mask(maps, organ).any(1)
        assert held.any(), organ
        middle.append(float(rows[held].float().mean()))
    assert middle == sorted(middle)
    assert set(maps.record["stations"]) == {s.anatomy for s in STATIONS}


def test_the_skin_has_no_step_where_two_anatomies_meet():
    for plane, fine in (("coronal", 2.0), ("sagittal", 2.0)):
        (maps,) = whole(matrix=(480, 240), plane=plane)
        width = (maps.labels != 0).sum(1).float() * fine
        for joint in STATIONS[1:4]:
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
    neck = round((165.0 + 480.0 - STATIONS[3].low_mm - 60) / 4)
    assert moved[neck:].any() and not moved[:neck].any()


def test_a_part_may_be_ill_or_aged():
    tumour = replace(pt.PatientSpec("brain", "tumour", 3), demographics=Demographics(60, "male"))
    maps = at(STATIONS[4].at_mm, Body(3, (tumour,)))
    assert int(maps.lesion.sum()) > 0
    assert maps.record["stations"]["brain"]["demographics"]["age_years"] == 60.0
    assert not torch.equal(maps.labels, at(STATIONS[4].at_mm).labels)


def test_refusals():
    with pytest.raises(ValueError, match="no place in the body"):
        Body(3, (pt.PatientSpec("knee", "healthy", 3),))
    with pytest.raises(ValueError, match="has seed 4"):
        Body(3, (pt.PatientSpec("brain", "healthy", 4),))
    with pytest.raises(ValueError, match="names an anatomy twice"):
        Body(3, (pt.PatientSpec("brain", "healthy", 3),) * 2)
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
