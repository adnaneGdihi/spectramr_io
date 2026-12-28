"""Age and sex against the published volumes, and the patient without them as he was."""

from __future__ import annotations

from dataclasses import replace

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.demographics import Demographics, brain_share, fluid_share
from spectramr_io.heart_filling import Filling
from spectramr_io.patient_motion import Heartbeat
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_ops import tissue_mask

NEEDS = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
FIELDS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")
SPEC = pt.PatientSpec("brain", "healthy", 3)
FLUID = ("csf", "ventricle")
BRAIN = ("cortical_grey", "deep_grey", "white_matter", "cerebellum_brainstem")


def aged(age, sex="female", spec=SPEC):
    return replace(spec, demographics=Demographics(age, sex))


def shares(spec):
    """``(brain, fluid, ventricles)`` cells of a coarse volume of the head."""
    stack = render_volume(spec, matrix=64, fov_mm=224, slices=13, slice_mm=9.0, field_t=3.0)
    count = lambda *names: sum(float(tissue_mask(m, *names).sum()) for m in stack)  # noqa: E731
    return count(*BRAIN), count(*FLUID), count("ventricle")


def test_the_regressions_are_those_of_the_table():
    # The means of the study by decade, 30 to 39 and 70 on, in percent.
    assert brain_share(35, "male") == pytest.approx(87.6, abs=0.8)
    assert brain_share(75, "female") == pytest.approx(82.6, abs=0.8)
    assert fluid_share(75, "male") == pytest.approx(18.3, abs=0.8)
    for sex in ("male", "female"):
        assert brain_share(50, sex) + fluid_share(50, sex) == pytest.approx(100.0, abs=1.0)


def test_the_drawn_brain_shrinks_and_its_ventricles_grow():
    young, old = shares(aged(30)), shares(aged(80))
    share = [b / (b + f) for b, f, _ in (young, old)]
    want = brain_share(80, "female") / brain_share(30, "female")
    # The drawn folds hold fluid too, whose share follows the size of the brain alone.
    assert share[1] / share[0] == pytest.approx(want, abs=0.035) and share[1] < share[0] - 0.03
    grown = fluid_share(80, "female") / fluid_share(30, "female")
    assert old[2] / young[2] == pytest.approx(grown, rel=0.08) and grown > 1.5


def test_the_sexes_differ_by_the_size_of_the_head():
    inside = (*BRAIN, *FLUID)
    he, she = (float(tissue_mask(render(aged(40, s)), *inside).sum()) for s in ("male", "female"))
    assert he / she == pytest.approx((1503 / 1326) ** (2 / 3), rel=0.01)
    record = render(aged(40, "male")).record
    plain = render(SPEC).record
    scale = record["demographics"]["head_scale"]
    assert record["head_semi_axes_mm"] == pytest.approx(
        [v * scale for v in plain["head_semi_axes_mm"]]
    )
    assert (
        record["demographics"]["age_years"] == 40
        and "brb3.3619" in record["demographics"]["volumes"]
    )


def test_the_values_of_the_tissue_are_those_of_every_adult():
    a, b = render(aged(75)), render(SPEC)
    for name in ("white_matter", "cortical_grey"):
        for field in ("t1_ms", "t2_ms"):
            x, y = (getattr(m, field)[tissue_mask(m, name)] for m in (a, b))
            assert float(x.max()) == float(y.max())


def test_a_height_and_an_age_go_together():
    both = replace(aged(60), head_height_cv=0.05)
    own = render(replace(SPEC, head_height_cv=0.05)).record["head_height_scale"]
    record = render(both).record
    assert record["head_height_scale"] == own
    head = record["demographics"]["head_scale"]
    assert record["head_semi_axes_mm"][2] == pytest.approx(92.0 * own * head)


def test_no_demographics_is_the_patient_as_he_was():
    a, b = render(SPEC), render(replace(SPEC, demographics=None))
    assert all(torch.equal(getattr(a, n), getattr(b, n)) for n in FIELDS)
    assert "demographics" not in a.record
    # Every draw is the same: an MS lesion keeps its place in a head of another age.
    ms = pt.PatientSpec("brain", "multiple_sclerosis", 3)
    assert len(render(aged(70, spec=ms)).record["lesions"]) == len(render(ms).record["lesions"])


def test_the_heart_fills_as_published():
    assert Demographics(60, "male").filling() == Filling.published(60, "male")
    assert Heartbeat(900.0, filling=Demographics(60, "male").filling()).filling.early > 0


def test_refusals():
    with pytest.raises(ValueError, match="children and adolescents"):
        Demographics(8, "female")
    with pytest.raises(ValueError, match="up to 85"):
        Demographics(90, "female")
    with pytest.raises(ValueError, match="sex is one of"):
        Demographics(40, "other")
    with pytest.raises(ValueError, match=r"Heartbeat\(filling"):
        render(aged(40, spec=pt.PatientSpec("heart", "healthy", 1)))
    with pytest.raises(ValueError, match="published for ages of 25"):
        Demographics(22, "male").filling()
    with pytest.raises(TypeError, match="is a Demographics"):
        render(replace(SPEC, demographics={"age": 40}))


@NEEDS
def test_cuda_matches_the_cpu():
    a, b = (render(aged(75), device=d) for d in ("cpu", "cuda"))
    assert float((a.labels != b.labels.cpu()).float().mean()) < 1e-4


def test_age_and_diseases_that_act_on_each_other_go_together():
    also = (pt.Disease("tumour"),)
    both = aged(
        75, spec=pt.PatientSpec("brain", "multiple_sclerosis", 3, also=also, interaction="combined")
    )
    got, plain, hides = (
        render(s) for s in (both, replace(both, demographics=None), replace(both, interaction=None))
    )
    assert got.record["demographics"]["age_years"] == 75
    assert got.record["overlap_rule"] == plain.record["overlap_rule"]
    assert (
        "overlap_rule" not in hides.record
        or hides.record["overlap_rule"] != got.record["overlap_rule"]
    )
    # The size is that of the age, the lesions act on each other as they do in any brain.
    fluid = [float(tissue_mask(m, "ventricle").sum()) for m in (got, plain)]
    assert fluid[0] > 1.2 * fluid[1]
    assert not torch.equal(got.t2_ms, hides.t2_ms)
