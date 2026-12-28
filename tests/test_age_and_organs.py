"""Children, organs by age and sex, lungs that thin out, and the parts of a heart and of a fetus."""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import age_tables
from spectramr_io import patient_twin as pt
from spectramr_io.demographics import INTRACRANIAL_ML, Demographics
from spectramr_io.lung_breath import LungBreath
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_ops import tissue_mask

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
FIELDS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
BRAIN = pt.PatientSpec("brain", "healthy", 3)
HEART = pt.PatientSpec("heart", "healthy", 3)
INSIDE = ("cortical_grey", "deep_grey", "white_matter", "cerebellum_brainstem", "csf", "ventricle")


def same(a, b):
    return all(torch.equal(getattr(a, n), getattr(b, n)) for n in FIELDS)


def ml(stack, *names):
    one = stack[0]
    cell = one.slice_mm * math.prod(f / n for f, n in zip(one.fov_mm, one.pd.shape, strict=True))
    return sum(float(tissue_mask(m, *names).sum()) for m in stack) * cell * 1e-3


def head(spec, **kw):
    how: dict[str, Any] = {
        "matrix": 80,
        "fov_mm": 224,
        "slices": 41,
        "slice_mm": 3.0,
        "field_t": 3.0,
    }
    return render_volume(spec, **(how | kw))


def test_a_head_holds_the_volume_of_the_study():
    # The spread of the study is 125 ml in men and 86 ml in women.
    seeds = range(4)
    for sex, spread in (("male", 125.0), ("female", 86.0)):
        who = Demographics(40, sex)
        got = [
            ml(head(pt.PatientSpec("brain", "healthy", s, demographics=who)), *INSIDE)
            for s in seeds
        ]
        assert sum(got) / len(got) == pytest.approx(INTRACRANIAL_ML[sex], abs=spread)


def test_a_child_has_a_smaller_head_that_grows():
    sizes = [
        ml(head(replace(BRAIN, demographics=Demographics(a, "female"))), *INSIDE)
        for a in (0, 1, 5, 18)
    ]
    assert sizes == sorted(sizes)
    for age, got in zip((0, 1, 5), sizes, strict=False):
        assert got / sizes[-1] == pytest.approx(age_tables.child_head(age, "female") ** 3, rel=0.03)
    assert 250 < sizes[0] < 450


def test_the_white_matter_of_a_newborn_is_darker_than_the_grey_in_t1():
    baby, adult = (render(replace(BRAIN, demographics=Demographics(a, "male"))) for a in (0, 30))
    mean = lambda m, f, n: float(getattr(m, f)[tissue_mask(m, n)].mean())  # noqa: E731
    for field in ("t1_ms", "t2_ms"):
        assert mean(baby, field, "white_matter") > mean(baby, field, "cortical_grey")
        assert mean(adult, field, "white_matter") < mean(adult, field, "cortical_grey")
    ratio = mean(baby, "t1_ms", "white_matter") / mean(adult, "t1_ms", "white_matter")
    assert ratio == pytest.approx(2933 / 1126, rel=1e-5)
    assert baby.record["demographics"]["relaxation"].startswith("derived")


def test_a_child_becomes_an_adult_without_a_step():
    assert age_tables.child_head(18, "male") == 1.0 == age_tables.child_head(40, "male")
    assert age_tables.child_head(17.99, "male") == pytest.approx(1.0, abs=1e-3)
    assert max(abs(v - 1) for f in age_tables.child_tissue(17.99).values() for v in f) < 0.01
    left = [age_tables.maturity(a) for a in (0, 0.5, 1, 5, 17)]
    assert left[0] == pytest.approx(1.0) and left == sorted(left, reverse=True)


def test_ageing_is_off_and_starts_at_sixty():
    old = replace(BRAIN, demographics=Demographics(80, "male"))
    on = lambda age: replace(BRAIN, demographics=Demographics(age, "male", ageing=0.05))  # noqa: E731
    a, b = render(old), render(on(80))
    where = tissue_mask(a, "white_matter")
    assert float((b.t1_ms / a.t1_ms)[where].mean()) == pytest.approx(1.10, rel=1e-5)
    assert float((b.t2_ms / a.t2_ms)[where].mean()) == pytest.approx(1.10, rel=1e-5)
    assert same(render(on(50)), render(replace(BRAIN, demographics=Demographics(50, "male"))))
    assert torch.equal(a.t1_ms[tissue_mask(a, "csf")], b.t1_ms[tissue_mask(a, "csf")])


def test_a_heart_has_the_volume_of_its_sex_and_age():
    got = {}
    for sex, want in (("male", 155.0), ("female", 123.0)):
        spec = replace(HEART, demographics=Demographics(45, sex))
        volumes = [
            render(replace(spec, seed=s)).record["heart"]["end_diastolic_ml"] for s in range(40)
        ]
        got[sex] = sum(volumes) / len(volumes)
        assert got[sex] == pytest.approx(want, rel=0.1)
    assert age_tables.heart_scales(65, "male")[0] < age_tables.heart_scales(25, "male")[0]


def test_a_prostate_grows_with_age():
    at = lambda age: render(  # noqa: E731
        pt.PatientSpec("prostate", "healthy", 3, demographics=Demographics(age, "male"))
    ).record["gland_axes_mm"]
    volume = lambda axes: 4 / 3 * math.pi * math.prod(axes) * 1e-3  # noqa: E731
    want = age_tables.prostate_ml(80) / age_tables.prostate_ml(30)
    assert volume(at(80)) / volume(at(30)) == pytest.approx(want, rel=1e-6)
    assert age_tables.prostate_ml(18) == 18.7 and age_tables.prostate_ml(89) == pytest.approx(41.3)


def test_lungs_keep_their_mass_over_a_breath():
    spec = replace(HEART, lungs=LungBreath(2500.0, 500.0))
    rest, full = pt.render_phases(
        spec, [(0.0, 0.0), (1.0, 0.0)], matrix=96, fov_mm=380, field_t=3.0
    )
    density = [float(m.pd[tissue_mask(m, "lung")].mean()) for m in (rest, full)]
    assert density[0] / density[1] == pytest.approx(1.2, rel=1e-5)
    assert same(rest, render(HEART, matrix=96)) or "lungs" in rest.record
    plain = pt.render_patient(HEART, matrix=96, fov_mm=380, field_t=3.0)
    assert same(rest, plain) and "lungs" not in plain.record
    assert full.record["lungs"]["volume_ml"] == 3000.0


def test_the_hippocampus_lies_in_a_slice_that_is_offered():
    spec = replace(BRAIN, details=("hippocampus",))
    reference, held = (render(spec, slice_index=i) for i in (0, -4))
    plain = render_volume(
        BRAIN, matrix=128, fov_mm=224, slices=1, slice_mm=5.0, field_t=3.0, offset=-4
    )[0]
    z = held.record["hippocampus_centre_mm"][2]
    assert abs(z - held.record["slice_z_mm"]) < 5 and torch.equal(
        reference.labels, render(BRAIN).labels
    )
    assert int(tissue_mask(held, "deep_grey").sum()) > int(tissue_mask(plain, "deep_grey").sum())
    with pytest.raises(ValueError, match="slice_index must be in -2..=2"):
        render(BRAIN, slice_index=-4)


def heart(details, phase=(0.0, 0.0), device="cpu"):
    spec = replace(HEART, details=details)
    return render_volume(
        spec,
        matrix=160,
        fov_mm=320,
        slices=48,
        slice_mm=3.0,
        field_t=3.0,
        offset=8,
        phase=phase,
        device=device,
    )


def test_the_atria_hold_their_blood_and_fill_while_the_ventricles_empty():
    plain, rest, late = heart(()), heart(("atria",)), heart(("atria",), (0.0, 1.0))
    said = [s[0].record["atria"] for s in (rest, late)]
    for name in ("left_atrium", "right_atrium"):
        assert said[1][name]["volume_ml"] > 1.8 * said[0][name]["volume_ml"]
    assert ml(rest, "blood") > ml(plain, "blood") + 40


def test_valves_and_coronaries_are_drawn_where_they_belong():
    stack = heart(("valves", "coronary_arteries"))
    plane = stack[0].record["valves"]["plane_mm"]
    held = [m.record["slice_z_mm"] for m in stack if bool(tissue_mask(m, "heart_valve").any())]
    assert held and all(plane - 2 < z < plane + 8 for z in held)
    assert stack[0].record["coronary_lumen_mm"]["left_anterior_descending"] == [3.7, 1.9]
    fine: dict[str, Any] = {"matrix": 320, "fov_mm": 320, "field_t": 3.0}
    a, b = (
        pt.render_patient(replace(HEART, details=d), **fine) for d in ((), ("coronary_arteries",))
    )
    more = tissue_mask(b, "blood") & ~tissue_mask(a, "blood")
    # Two arteries run down the grooves through the middle of the heart.
    assert 5 < float(more.sum()) * 0.25 < 40


def test_a_fetus_has_the_lungs_of_its_week():
    spec = pt.PatientSpec("fetus", "healthy", 3, details=("fetal_organs",))
    stack = render_volume(
        spec, matrix=192, fov_mm=320, slices=70, slice_mm=2.5, field_t=3.0, offset=20
    )
    said, weeks = stack[0].record["fetal_organs_ml"], stack[0].record["gestational_weeks"]
    assert said["lungs"] == pytest.approx(21 * (94 / 21) ** ((weeks - 23) / 17), rel=1e-6)
    for name, label in (
        ("lungs", "fetal_lung"),
        ("liver", "fetal_liver"),
        ("kidneys", "fetal_kidney"),
    ):
        assert ml(stack, label) == pytest.approx(said[name], rel=0.3), name


def test_refusals_name_the_way_out():
    with pytest.raises(ValueError, match="from 18 years"):
        render(pt.PatientSpec("prostate", "healthy", 1, demographics=Demographics(9, "male")))
    with pytest.raises(ValueError, match="needs sex='male'"):
        render(pt.PatientSpec("prostate", "healthy", 1, demographics=Demographics(50, "female")))
    with pytest.raises(ValueError, match="hearts are published"):
        render(replace(HEART, demographics=Demographics(8, "male")))
    with pytest.raises(ValueError, match="no source gives sizes"):
        render(pt.PatientSpec("knee", "healthy", 1, demographics=Demographics(50, "male")))
    with pytest.raises(ValueError, match="both set the size"):
        render(replace(HEART, heart=pt.HeartFunction(), demographics=Demographics(50, "male")))
    with pytest.raises(ValueError, match="share in"):
        Demographics(50, "male", ageing=1.0)
    with pytest.raises(ValueError, match="lungs is a heart option"):
        render(replace(BRAIN, lungs=LungBreath()))
    with pytest.raises(ValueError, match="deeper than the drawn"):
        LungBreath(2500.0, 4000.0)
    with pytest.raises(ValueError, match="unknown tissue 'cheese'"):
        render(replace(BRAIN, tissue_scale=(("cheese", (1.0, 1.0, 1.0, 1.0)),)))
    with pytest.raises(ValueError, match="above T1"):
        render(replace(BRAIN, tissue_scale=(("white_matter", (0.05, 1.0, 1.0, 1.0)),)))


@NEEDS
@pytest.mark.parametrize(
    "spec",
    [
        replace(BRAIN, demographics=Demographics(0.5, "female"), details=("hippocampus",)),
        replace(HEART, details=("atria", "valves", "coronary_arteries"), lungs=LungBreath()),
        pt.PatientSpec("fetus", "healthy", 3, details=("fetal_organs",)),
        pt.PatientSpec("prostate", "healthy", 3, demographics=Demographics(70, "male")),
    ],
    ids=["child", "heart", "fetus", "prostate"],
)
def test_cuda_draws_the_patient_of_the_cpu(spec):
    fov = {"brain": 224, "heart": 380, "fetus": 380, "prostate": 400}[spec.anatomy]
    how: dict[str, Any] = {
        "matrix": 128,
        "fov_mm": fov,
        "slices": 9,
        "slice_mm": 6.0,
        "field_t": 3.0,
        "offset": 2,
    }
    if spec.anatomy != "brain":
        how["phase"] = (1.0, 0.5) if spec.anatomy == "heart" else (1.0, 0.0)
    host, device = (render_volume(spec, device=d, **how) for d in ("cpu", "cuda"))
    for a, b in zip(host, device, strict=True):
        assert float((a.labels != b.labels.cpu()).float().mean()) < 1e-4
        assert float(((a.pd - b.pd.cpu()).abs() > 1e-4).float().mean()) < 1e-4


@NEEDS
def test_cuda_gives_each_phase_its_own_density():
    spec = replace(HEART, lungs=LungBreath())
    for d in ("cpu", "cuda"):
        a, b = pt.render_phases(
            spec, [(0.0, 0.0), (1.0, 0.0)], matrix=64, fov_mm=380, field_t=3.0, device=d
        )
        assert float(a.pd[tissue_mask(a, "lung")].mean()) > float(
            b.pd[tissue_mask(b, "lung")].mean()
        )
