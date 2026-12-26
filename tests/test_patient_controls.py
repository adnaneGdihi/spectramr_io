"""The controls of a patient: the spread of its tissue values and several diseases in it."""

from __future__ import annotations

import pytest
import torch
from _patient import render
from spectramr_io import patient_twin as pt
from spectramr_io.lesion_insert import insert_lesion, irregular_mask, random_site
from spectramr_io.patient_course import course
from spectramr_io.patient_volume import render_volume
from spectramr_io.tumour_growth import with_tumour

COMBOS = [
    ("tumour", "stroke"),
    ("multiple_sclerosis", "stroke"),
    ("multiple_sclerosis", "tumour"),
    ("tumour", "stroke", "multiple_sclerosis"),
    ("liver_lesion", "fatty_liver"),
]


def combo(names, seed=4, **kw):
    anatomy = "abdomen" if "fatty_liver" in names else "brain"
    also = tuple(pt.Disease(n) for n in names[1:])
    return pt.PatientSpec(anatomy, names[0], seed, also=also, **kw)


MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def same(a, b):
    return all(torch.equal(getattr(a, n), getattr(b, n)) for n in MAPS)


def spec_names(spec):
    return [spec.pathology, *(d.pathology for d in spec.also)]


@pytest.mark.parametrize("anatomy,pathology,stage", pt.list_patients())
def test_an_unset_spread_is_four_percent(anatomy, pathology, stage):
    spec = pt.PatientSpec(anatomy, pathology, 3, stage=stage)
    unset = render(spec)
    assert "tissue_cv" not in unset.record
    four = render(pt.PatientSpec(anatomy, pathology, 3, stage=stage, tissue_cv=0.04))
    assert same(unset, four)
    assert four.record["tissue_cv"] == [0.04] * 4
    assert four.record["tissue_cv_status"] == "assumption"


def test_the_spread_sets_each_quantity():
    def brain(cv):
        return render(pt.PatientSpec("brain", "healthy", 3, tissue_cv=cv))

    none, t1 = brain(0.0), brain((0.1, 0.0, 0.0, 0.0))
    assert torch.equal(none.t2_ms, t1.t2_ms) and torch.equal(none.pd, t1.pd)
    assert not torch.equal(none.t1_ms, t1.t1_ms)
    white = none.labels == none.label_names.index("white_matter")
    assert float(none.t1_ms[white][0]) == 832.0


@pytest.mark.parametrize(
    "cv,why",
    [
        (-0.1, "zero"),
        (0.5, "zero"),
        (float("nan"), "zero"),
        ((0.3, 0.3, 0.0, 0.0), "above T1"),
        ((0.1, 0.1), "number or"),
    ],
)
def test_a_spread_without_physical_tissue_is_refused(cv, why):
    with pytest.raises(ValueError, match=why):
        render(pt.PatientSpec("brain", "healthy", 0, tissue_cv=cv))


@pytest.mark.parametrize("names", COMBOS, ids="+".join)
def test_each_disease_has_its_own_cells_and_record(names):
    maps = render(combo(names))
    masks = pt.disease_masks(maps)
    assert sorted(masks) == sorted(names)
    assert sorted(d["pathology"] for d in maps.record["diseases"]) == sorted(names)
    assert maps.record["pathology"].split("+") == [d["pathology"] for d in maps.record["diseases"]]
    layer = maps.layers[0] if hasattr(maps, "layers") else maps
    stacked = torch.stack(list(masks.values()))
    assert int(stacked.sum(0).max()) == 1 and all(bool(m.any()) for m in masks.values())
    assert torch.equal(stacked.any(0), layer.lesion > 0)


def test_the_later_disease_wins_an_overlap():
    both = render(combo(("liver_lesion", "fatty_liver")))
    lesion = render(pt.PatientSpec("abdomen", "liver_lesion", 4))
    masks = pt.disease_masks(both)
    assert torch.equal(masks["liver_lesion"], pt.disease_masks(lesion)["liver_lesion"])
    _, fat = both.layers
    assert not bool(fat.pd[masks["liver_lesion"]].any())
    assert bool(fat.pd[masks["fatty_liver"]].all())
    assert both.record["diseases"][0]["pathology"] == "fatty_liver"


def test_the_order_of_the_further_diseases_does_not_matter():
    a = render(combo(("tumour", "stroke", "multiple_sclerosis")))
    b = render(combo(("tumour", "multiple_sclerosis", "stroke")))
    assert same(a, b) and a.record == b.record


def test_the_options_of_a_disease_are_its_own():
    spec = pt.PatientSpec(
        "brain", "tumour", 4, contrast_agent=True,
        also=(pt.Disease("stroke", stage="acute", hours=2.0, territory="PCA", severity=0.5),),
    )  # fmt: skip
    record = render(spec).record
    stroke, tumour = record["diseases"]
    assert (stroke["hours"], stroke["territory"], stroke["severity"]) == (2.0, "PCA", 0.5)
    assert tumour["contrast_agent"] == record["contrast_agent"] == "yes"
    with pytest.raises(ValueError, match="hours is a stroke option"):
        render(
            pt.PatientSpec(
                "brain", "tumour", 4, also=(pt.Disease("multiple_sclerosis", hours=1.0),)
            )
        )


@pytest.mark.parametrize(
    "names,why",
    [
        (("tumour", "tumour"), "twice"),
        (("fatty_liver", "fatty_liver"), "twice"),
        (("healthy", "stroke"), "no other disease"),
        (("stroke", "infarct"), "belongs to anatomy 'heart'"),
    ],
)
def test_diseases_that_make_no_sense_are_refused(names, why):
    with pytest.raises(ValueError, match=why):
        render(combo(names))


def test_a_further_disease_must_be_a_disease():
    with pytest.raises(TypeError, match="Disease"):
        render(pt.PatientSpec("brain", "tumour", 0, also=("stroke",)))


def test_a_volume_holds_every_disease_as_a_body():
    spec = combo(("tumour", "stroke", "multiple_sclerosis"))
    volume = render_volume(spec, matrix=128, fov_mm=224, slices=25, slice_mm=5.0, field_t=3.0)
    shown = {n: [bool(pt.disease_masks(m)[n].any()) for m in volume] for n in spec_names(spec)}
    for name, on in shown.items():
        assert on[12] and not on[0] and not on[-1], name


def test_a_course_and_growth_refuse_several_diseases():
    maps = render(combo(("tumour", "stroke")))
    with pytest.raises(ValueError, match="course: the maps hold several diseases"):
        course(maps, [0.0, 30.0], kind="tumour", seed=0)
    with pytest.raises(ValueError, match="with_tumour: the maps hold several diseases"):
        with_tumour(maps, torch.zeros_like(maps.pd), visible=0.16)


def test_a_lesion_can_still_be_inserted():
    maps = render(combo(("tumour", "stroke")))
    mask = irregular_mask(maps, random_site(maps, 1, "white_matter"), 8.0, seed=1)
    out = insert_lesion(maps, mask, kind="ms_lesion")
    assert bool((out.lesion >= maps.lesion).all()) and len(out.record["inserted"]) == 1
