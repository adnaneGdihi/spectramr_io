"""Severity, hours and territory act on every pathology that reads them, are refused elsewhere, and
a slice away from the lesion has an empty mask."""

from __future__ import annotations

import pytest
import torch
from _patient import GRIDS, render
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

SICK = [(a, p) for a, p, s in pt.list_patients() if p != "healthy"]
SICK = list(dict.fromkeys(SICK))


#: Lesions that need not touch the reference slice.
ANYWHERE = ("gallstones", "haemangioma", "fibroid", "endometrial_cancer")
#: The slice that shows what the reference slice does not.
LOWER = {"epilepsy_sclerosis": -4}


@pytest.mark.parametrize("anatomy,pathology", SICK)
def test_severity_acts(anatomy, pathology):
    def of(severity):
        spec = pt.PatientSpec(anatomy, pathology, 6, severity=severity)
        if pathology not in ANYWHERE:
            return (render(spec, slice_index=LOWER.get(pathology, 0)),)
        n, fov = GRIDS[anatomy]["matrix"], GRIDS[anatomy]["fov_mm"]
        return render_volume(spec, matrix=n, fov_mm=fov, slices=15, slice_mm=12.0, field_t=3.0)

    low, high = of(0.3), of(0.9)
    names = ("t1_ms", "t2_ms", "pd", "labels")
    assert any(
        not torch.equal(getattr(a, n), getattr(b, n))
        for a, b in zip(low, high, strict=True) for n in names
    )  # fmt: skip
    assert low[0].record["severity"] == 0.3


def test_hours_change_the_acute_t2():
    def of(hours):
        spec = pt.PatientSpec("brain", "stroke", 6, stage="acute", hours=hours)
        maps = render(spec)
        return maps.t2_ms[maps.lesion > 0]

    assert float(of(9.0).mean()) > float(of(1.0).mean())


def test_each_territory_places_its_own_lesion():
    masks = []
    for territory in ("ACA", "MCA", "PCA", "vertebrobasilar"):
        spec = pt.PatientSpec("brain", "stroke", 6, territory=territory, severity=0.6)
        maps = render(spec)
        assert maps.record["territory"] == territory and bool((maps.lesion > 0).any())
        masks.append(maps.lesion)
    assert all(not torch.equal(a, b) for i, a in enumerate(masks) for b in masks[i + 1 :])


#: The pathologies with a stage, and some of their stages.
STAGED = {
    "stroke": ("acute", "chronic"),
    "infarct": ("acute", "chronic"),
    "ligament_tear": ("partial", "complete"),
    "meniscus_tear": ("horizontal", "vertical"),
    "dementia": ("temporal", "frontal", "posterior"),
    "haemorrhage": ("hyperacute", "acute", "early_subacute", "late_subacute", "chronic"),
    "subdural_haematoma": ("hyperacute", "acute", "early_subacute", "late_subacute", "chronic"),
    "modic_change": ("type_1", "type_2", "type_3"),
}
#: The pathologies that take contrast agent.
AGENT = ("tumour", "meningioma", "abscess", "metastases")


@pytest.mark.parametrize("anatomy,pathology", SICK)
def test_an_option_the_pathology_does_not_read_is_refused(anatomy, pathology):
    refused = {"contrast_agent": True} if pathology not in AGENT else {}
    if pathology != "stroke":
        refused |= {"hours": 2.0, "territory": "MCA"}
    if pathology not in STAGED:
        refused |= {"stage": "acute"}
    for name, value in refused.items():
        with pytest.raises(ValueError, match=name if name != "stage" else "no stage"):
            render(pt.PatientSpec(anatomy, pathology, 6, **{name: value}))


@pytest.mark.parametrize("anatomy,pathology", [s for s in SICK if s[1] in STAGED])
def test_an_unknown_stage_is_refused_with_the_known_ones(anatomy, pathology):
    with pytest.raises(ValueError, match="unknown stage 'late'; known") as refusal:
        render(pt.PatientSpec(anatomy, pathology, 6, stage="late"))
    assert all(name in str(refusal.value) for name in STAGED[pathology])


def test_a_healthy_patient_takes_no_severity():
    with pytest.raises(ValueError, match="no meaning"):
        render(pt.PatientSpec("brain", "healthy", 6, severity=0.5))


#: Distance from the reference slice, mm, that no lesion of the anatomy reaches.
FAR = {
    "brain": 60.0, "knee": 30.0, "heart": 100.0, "abdomen": 120.0, "prostate": 60.0, "breast": 60.0,
    "lumbar_spine": 60.0, "shoulder": 40.0, "neck": 60.0, "female_pelvis": 100.0, "thorax": 150.0, "hip": 60.0,
}  # fmt: skip
#: These cover a whole organ, joint or hemisphere, or go from the chest to the pelvis.
WHOLE = ("fatty_liver", "cirrhosis", "hydronephrosis", "subdural_haematoma", "osteoarthritis")


@pytest.mark.parametrize("anatomy,pathology", [s for s in SICK if s[1] not in WHOLE])
def test_a_slice_away_from_the_lesion_has_an_empty_mask(anatomy, pathology):
    for seed in range(4):
        spec = pt.PatientSpec(anatomy, pathology, seed, severity=1.0)
        volume = render_volume(spec, **GRIDS[anatomy], slices=3, slice_mm=FAR[anatomy], field_t=3.0)
        for maps in (volume[0], volume[-1]):
            assert not bool((maps.lesion > 0).any())
            assert not bool(pt.disease_masks(maps)[pathology].any())
