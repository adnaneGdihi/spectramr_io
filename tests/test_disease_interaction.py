"""Diseases that act on each other: against each disease rendered alone."""

from __future__ import annotations

from dataclasses import replace
from itertools import combinations
from typing import Any

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.disease_interaction import _PUSHING, named_rank
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_ops import tissue_mask

MS = pt.Disease("multiple_sclerosis", severity=0.9)
STROKE = pt.Disease("stroke", stage="acute", hours=3.0)
MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def pair(seed, *also, **kw):
    spec = pt.PatientSpec("brain", "tumour", seed, also=also)
    return [render(s, **kw) for s in (spec, replace(spec, interaction="combined"))]


def test_diseases_that_do_not_meet_are_the_same_to_the_bit():
    hidden, combined = pair(5, STROKE)
    for name in MAPS:
        assert torch.equal(getattr(hidden, name), getattr(combined, name)), name
    assert combined.record["overlap_rule"] != hidden.record["overlap_rule"]


@pytest.mark.parametrize("seed", [0, 1])
def test_the_core_and_the_rim_replace_and_oedema_adds(seed):
    hidden, combined = pair(seed, STROKE, MS)
    solid = tissue_mask(hidden, "tumour_rim", "tumour_core")
    assert torch.equal(solid, tissue_mask(combined, "tumour_rim", "tumour_core"))
    for name in MAPS:
        assert torch.equal(getattr(hidden, name)[solid], getattr(combined, name)[solid]), name
    # What lay under the oedema shows now, in the values of both.
    both = tissue_mask(hidden, "oedema") & tissue_mask(combined, "stroke")
    assert both.sum() > 50
    alone = tissue_mask(combined, "stroke") & tissue_mask(hidden, "stroke")
    assert combined.t2_ms[both].median() > 1.4 * combined.t2_ms[alone].median()
    assert combined.t2_ms[both].median() > hidden.t2_ms[both].median()
    ratio = (combined.adc[both] / hidden.adc[both]).median()
    want = next(r["value"] for r in pt.tissue_table()
                if (r["name"], r["quantity"]) == ("stroke_acute", "adc_ratio"))  # fmt: skip
    assert float(ratio) == pytest.approx(want, rel=0.02)
    fluid = combined.t2_ms[tissue_mask(combined, "csf")].median()
    assert combined.t2_ms[combined.lesion > 0].max() <= fluid


@pytest.mark.parametrize("seed", [1, 4])
def test_a_tumour_pushes_an_infarct_out_of_its_way(seed):
    spec = pt.PatientSpec("brain", "tumour", seed, severity=1.0, also=(STROKE,))
    hidden, combined = (render(s) for s in (spec, replace(spec, interaction="combined")))
    # Outside the tumour nothing overlaps, so the two differ only by what was moved.
    outside = ~tissue_mask(hidden, "tumour_rim", "tumour_core", "oedema")
    before, after = (tissue_mask(m, "stroke") & outside for m in (hidden, combined))
    assert not (before & ~after).any() and (after & ~before).sum() > 20


def test_a_volume_and_a_single_slice_agree():
    spec = pt.PatientSpec("brain", "stroke", 1, also=(MS,), interaction="combined")
    grid: dict[str, Any] = {"matrix": 112, "fov_mm": 224, "field_t": 3.0}
    stack = render_volume(spec, slices=3, slice_mm=5.0, **grid)
    assert torch.equal(stack[1].t2_ms, pt.render_patient(spec, **grid).t2_ms)


def test_the_herniation_of_a_degenerated_disc_has_its_t2():
    seen = set()
    grid: dict[str, Any] = {"matrix": 160, "fov_mm": 200, "field_t": 3.0}
    for seed in range(12):
        spec = pt.PatientSpec("lumbar_spine", "disc_degeneration", seed, severity=0.7, tissue_cv=0.0,
                              also=(pt.Disease("disc_herniation", severity=1.0),))  # fmt: skip
        plain = pt.render_patient(spec, **grid)
        acting = pt.render_patient(replace(spec, interaction="combined"), **grid)
        out = tissue_mask(plain, "disc_herniation")
        of = {d["pathology"]: d for d in plain.record["diseases"]}
        ill = of["disc_herniation"]["disc"] in of["disc_degeneration"]["discs"]
        assert torch.equal(plain.labels, acting.labels) and torch.equal(plain.t1_ms, acting.t1_ms)
        assert torch.equal(plain.t2_ms[~out], acting.t2_ms[~out])
        well = pt.PatientSpec("lumbar_spine", "healthy", seed, tissue_cv=0.0)
        well = pt.render_patient(well, **grid)
        lost, nucleus = (
            tissue_mask(plain, "disc_degenerated"),
            tissue_mask(well, "nucleus_pulposus"),
        )
        if bool(out.any()) and bool(lost.any()) and bool(nucleus.any()):
            seen.add(ill)
            ratio = float(plain.t2_ms[lost][0] / well.t2_ms[nucleus][0]) if ill else 1.0
            assert (ratio < 1) is ill
            got = float(acting.t2_ms[out][0] / plain.t2_ms[out][0])
            assert got == pytest.approx(ratio, rel=1e-4)
    assert True in seen


def test_refusals_name_what_is_wrong():
    for spec, words in (
        (pt.PatientSpec("brain", "tumour", 1, also=(MS,), interaction="mixed"), "unknown interaction"),
        (pt.PatientSpec("brain", "tumour", 1, interaction="combined"), "needs a further disease"),
        (pt.PatientSpec("abdomen", "liver_lesion", 1, also=(pt.Disease("fatty_liver"),),
                        interaction="combined"), "not of 'abdomen'"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=words):
            render(spec)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    a, b = (pair(1, STROKE, MS, device=d)[1] for d in ("cpu", "cuda"))
    assert b.t2_ms.is_cuda and float((a.labels != b.labels.cpu()).float().mean()) < 1e-3
    same = a.labels == b.labels.cpu()
    torch.testing.assert_close(a.t2_ms[same], b.t2_ms.cpu()[same], rtol=1e-4, atol=1e-3)


def pairs(anatomy):
    names = sorted({p for a, p, _ in pt.list_patients() if a == anatomy and p != "healthy"})
    return [(anatomy, a, b) for a, b in combinations(names, 2)]


#: Of these a patient has one.
MASSES = {"meningioma", "subdural_haematoma", "abscess", "metastases", "tumour", "haemorrhage"}


@pytest.mark.parametrize(("anatomy", "a", "b"), [*pairs("brain"), *pairs("lumbar_spine")])
def test_every_pair_is_drawn_by_the_rule_or_refused_by_name(anatomy, a, b):
    spec = pt.PatientSpec(anatomy, a, 2, severity=0.8, also=(pt.Disease(b, severity=0.8),))
    grid: dict[str, Any] = {"matrix": 112, "fov_mm": 160.0, "field_t": 3.0}
    acting = replace(spec, interaction="combined")
    lesions = [bool(pt.LESION_LABELS[n]) for n in (a, b)]
    if anatomy == "lumbar_spine":
        served = {a, b} == {"disc_degeneration", "disc_herniation"}
    else:
        served = all(lesions) and not {a, b} <= MASSES
    if not served:
        with pytest.raises(ValueError, match=f"{a}|{b}"):
            pt.render_patient(acting, **grid)
        return
    plain, maps = pt.render_patient(spec, **grid), pt.render_patient(acting, **grid)
    assert maps.record["overlap_rule"] != plain.record["overlap_rule"]
    assert torch.isfinite(maps.t2_ms).all()
    if not {a, b} & set(_PUSHING):
        assert torch.equal(maps.lesion > 0, plain.lesion > 0)


def test_six_diseases_of_one_brain_find_a_place_and_a_name():
    also = [pt.Disease(n, severity=0.9) for n in ("multiple_sclerosis", "white_matter_disease", "cavernoma", "epilepsy_sclerosis")]
    spec = pt.PatientSpec("brain", "tumour", 2, severity=0.6, also=(*also, STROKE), interaction="combined",
                          details=("true_shape", "sinuses", "hippocampus"))  # fmt: skip
    masks = pt.disease_masks(pt.render_patient(spec, matrix=160, fov_mm=224, field_t=3.0))
    assert len(masks) == 6 and sum(bool(m.any()) for m in masks.values()) >= 4
    brain = {p for a, p, _ in pt.list_patients() if a == "brain" and p != "healthy"}
    assert all(named_rank(label) for p in brain for label in pt.LESION_LABELS[p])


def test_a_slab_that_begins_beside_the_discs_is_drawn():
    spec = pt.PatientSpec("lumbar_spine", "disc_degeneration", 1, severity=1.0, interaction="combined",
                          also=(pt.Disease("disc_herniation", severity=1.0),))  # fmt: skip
    stack = render_volume(spec, matrix=160, fov_mm=200, slices=21, slice_mm=5.0, field_t=3.0)
    assert torch.equal(stack[10].t2_ms, pt.render_patient(spec, matrix=160, fov_mm=200, field_t=3.0).t2_ms)
