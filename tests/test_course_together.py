"""Several diseases in one course, a stroke that reopens, the white-matter disease and the years of a dementia."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_course as pc
from spectramr_io import patient_twin as pt
from spectramr_io.dementia_course import DementiaCourse, dementia_course
from spectramr_io.haemorrhage import insert_haemorrhage
from spectramr_io.stroke_course import REPERFUSED_GROWTH, infarct_size
from spectramr_io.tissue_ops import tissue_mask

FIELDS = ("t1_ms", "t2_ms", "pd", "adc", "labels", "lesion")


def brain(device="cpu", **more: Any):
    spec = pt.PatientSpec("brain", more.pop("pathology", "healthy"), 3, **more)
    return pt.render_patient(spec, matrix=64, fov_mm=224, field_t=3.0, device=device)


def count(maps, *names):
    return int(tissue_mask(maps, *names).sum())


def test_a_tumour_beside_ms_is_the_tumour_alone():
    maps = brain()
    alone = pc.course(maps, [60, 200], kind="tumour", seed=1)
    both = pc.course(
        maps, [60, 200], kind="tumour", seed=1, also=[pc.CourseDisease("multiple_sclerosis")]
    )
    for a, b in zip(alone, both, strict=True):
        assert count(a, "oedema") == count(b, "oedema") > 0
        assert count(b, "ms_lesion", "ms_enhancing") > 0 == count(a, "ms_lesion", "ms_enhancing")
        assert count(a, "ventricle") == count(b, "ventricle")
        listed = b.record["course"]["diseases"]
        assert [d["kind"] for d in listed] == ["tumour", "multiple_sclerosis"]
        assert listed[0]["pushes"] == a.record["course"]["pushes"]


def test_the_seed_decides_and_an_empty_also_changes_nothing():
    maps, also = brain(), [pc.CourseDisease("stroke")]
    a, b = (pc.course(maps, [5], kind="tumour", seed=2, also=also)[0] for _ in range(2))
    assert all(torch.equal(getattr(a, f), getattr(b, f)) for f in FIELDS)
    a = pc.course(maps, [5], kind="stroke", seed=2)[0]
    b = pc.course(maps, [5], kind="stroke", seed=2, also=(), options=pc.StrokeCourse())[0]
    assert all(torch.equal(getattr(a, f), getattr(b, f)) for f in FIELDS)


def test_refusals_of_a_course():
    maps, one = brain(), pc.CourseDisease("stroke")
    wrong: Any = ["stroke"]
    with pytest.raises(ValueError, match="given twice"):
        pc.course(maps, [0], seed=0, kind="stroke", also=[one])
    with pytest.raises(TypeError, match="CourseDisease"):
        pc.course(maps, [0], seed=0, kind="tumour", also=wrong)
    with pytest.raises(ValueError, match="takes no options"):
        pc.course(maps, [0], seed=0, kind="tumour", options=pc.StrokeCourse())
    with pytest.raises(TypeError, match="StrokeCourse"):
        pc.course(maps, [0], seed=0, kind="stroke", options=pc.WhiteMatterCourse())
    with pytest.raises(ValueError, match="rendered stroke"):
        pc.course(maps, [0], seed=0, kind="stroke", options=pc.StrokeCourse(territory="own"))
    wrongs: list[Any] = [{"reopened_day": -1.0}, {"ventricle": 2.0}]
    for bad in wrongs:
        with pytest.raises(ValueError, match="StrokeCourse"):
            pc.StrokeCourse(**bad)


def test_a_reopened_artery_leaves_the_measured_share_of_the_growth():
    closed, opened = infarct_size(5.0)[0], infarct_size(5.0, reopened_day=0.0)[0]
    assert (opened - 1) / (closed - 1) == pytest.approx(REPERFUSED_GROWTH)
    assert pytest.approx(8.12 / 27.85) == REPERFUSED_GROWTH
    assert infarct_size(1.0, reopened_day=2.0) == infarct_size(1.0)


def test_an_infarct_stays_in_its_territory_and_widens_the_ventricle():
    maps = brain()
    options = pc.StrokeCourse(territory="MCA")
    early, late = pc.course(maps, [0, 90], kind="stroke", seed=4, options=options)
    x = tissue_mask(early, "stroke").nonzero()[:, 1]
    middle = (early.pd.shape[1] - 1) / 2
    assert bool((x > middle).all()) or bool((x < middle).all())
    wide = pc.course(maps, [0, 90], kind="stroke", seed=4, options=replace(options, ventricle=0.6))[
        1
    ]
    more = wide.record["course"]["ventricle_area_mm2"]
    cell = (224 / wide.pd.shape[0]) ** 2
    grown = (count(wide, "ventricle") - count(late, "ventricle")) * cell
    assert more > 0 and grown == pytest.approx(more, rel=0.25)


def test_white_matter_disease_grows_at_the_measured_rate_and_only_grows():
    maps = brain()
    states = pc.course(maps, [0, 3652.5, 7305], kind="white_matter_disease", seed=1)
    area = [s.record["course"]["disease_area_mm2"] for s in states]
    cell = (224 / maps.pd.shape[0]) ** 2
    # 0.56 mL a year for 10 years over 36 mm of height.
    assert area[1] - area[0] == pytest.approx(5600 / 36, abs=1.01 * cell)
    masks = [tissue_mask(s, "white_matter_disease") for s in states]
    assert bool((masks[1] | ~masks[0]).all()) and bool((masks[2] | ~masks[1]).all())
    assert not bool((masks[2] & ~tissue_mask(maps, "white_matter")).any())


def test_blood_with_mass_effect_keeps_the_area_of_the_tissue():
    maps = brain()
    y, x = torch.meshgrid(*(torch.arange(n) for n in maps.pd.shape), indexing="ij")
    mask = ((y - 60) ** 2 + (x - 90) ** 2 <= 25) & tissue_mask(maps, "white_matter")
    assert bool(mask.any())
    plain = insert_haemorrhage(maps, mask, age_days=1.0)
    pushed = insert_haemorrhage(maps, mask, age_days=1.0, mass_effect=True)
    assert "added_area_mm2" not in plain.record["inserted"][-1]
    assert pushed.record["inserted"][-1]["added_area_mm2"] > 0
    solid = ("white_matter", "cortical_grey", "deep_grey")
    assert count(pushed, *solid) > count(plain, *solid)


def test_the_years_of_a_dementia():
    spec = pt.PatientSpec("brain", "dementia", 3)
    render = lambda s: pt.render_patient(s, matrix=128, fov_mm=224, field_t=3.0)  # noqa: E731
    states = dementia_course(spec, [0, 2, 4], render)
    sizes = [count(s, "ventricle") for s in states]
    assert sizes[0] < sizes[1] < sizes[2]
    course = DementiaCourse()
    left = [1 - 0.3 * course.severity(t) for t in (0, 1)]
    assert 1 - left[1] / left[0] == pytest.approx(0.0466)
    with pytest.raises(ValueError, match="above 1"):
        dementia_course(spec, [30], render)
    with pytest.raises(ValueError, match="dementia"):
        dementia_course(replace(spec, pathology="healthy"), [0], render)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_gives_the_lesions_of_the_cpu():
    kinds: dict[str, Any] = {"kind": "tumour", "seed": 1, "also": [
        pc.CourseDisease("stroke", options=pc.StrokeCourse(territory="PCA", ventricle=0.5)),
        pc.CourseDisease("white_matter_disease"),
    ]}  # fmt: skip
    cpu, cuda = (pc.course(brain(d), [90], **kinds)[0] for d in ("cpu", "cuda"))
    assert cuda.pd.device.type == "cuda"
    assert float((cpu.labels != cuda.labels.cpu()).double().mean()) < 2e-3
