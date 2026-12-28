"""Options of a patient that are served apart, in one patient."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io import tissue_fibres as fb
from spectramr_io.brain_iron import IRON_MG_KG, with_iron
from spectramr_io.demographics import Demographics
from spectramr_io.haemorrhage import insert_haemorrhage
from spectramr_io.implant_shapes import implant
from spectramr_io.metal_implant import with_implant
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_ops import tissue_mask
from spectramr_io.tissue_susceptibility import carry_susceptibility

ALL = pt.PatientSpec(
    "brain", "tumour", 1, severity=1.0,
    also=(pt.Disease("stroke", stage="acute", hours=3.0), pt.Disease("multiple_sclerosis", severity=0.9)),
    details=("sinuses", "gyri", "hippocampus"), demographics=Demographics(75, "female"),
    interaction="combined",
)  # fmt: skip
OPTIONS = {"details": (), "demographics": None, "interaction": None}
#: From the face to above the reference slice.
STACK: dict[str, Any] = {
    "matrix": 128,
    "fov_mm": 224,
    "slices": 9,
    "slice_mm": 10.0,
    "field_t": 3.0,
}


def volume(spec, device="cpu"):
    layers = render_volume(spec, **{**STACK, "device": device})
    return torch.stack([m.labels for m in layers]), torch.stack([m.t2_ms for m in layers]), layers


def cells(layers, *names):
    return torch.stack([tissue_mask(m, *names) for m in layers])


def test_the_three_options_work_together():
    labels, t2, layers = volume(ALL)
    record = layers[0].record
    assert record["details"] == ["sinuses", "gyri", "hippocampus"]
    assert record["demographics"]["age_years"] == 75 and "displaces" in record["overlap_rule"]
    for name, off in OPTIONS.items():
        without = volume(replace(ALL, **{name: off}))
        assert not (torch.equal(labels, without[0]) and torch.equal(t2, without[1])), name


def test_lesions_that_interact_leave_the_face_and_its_air():
    # A lesion that moves is sampled as a tissue, which must not be one that the head has.
    both, hidden = (volume(replace(ALL, interaction=rule))[2] for rule in ("combined", None))
    for name in ("muscle", "gas"):
        want = cells(hidden, name)
        assert want.sum() > 20 and torch.equal(cells(both, name), want), name
    marks = [name for names in pt.LESION_LABELS.values() for name in names]
    assert torch.equal(cells(both, *marks), torch.stack([m.lesion for m in both]) > 0)


def test_old_age_and_dementia_widen_the_ventricles_to_a_limit():
    plain = pt.PatientSpec("brain", "healthy", 3)
    ill = replace(plain, pathology="dementia", severity=1.0)
    old = {"demographics": Demographics(85, "male")}
    scale = [
        render(s, matrix=32).record["ventricle_scale"]
        for s in (plain, ill, replace(plain, **old), replace(ill, **old))
    ]
    assert scale[3] == pytest.approx(min(2.7, scale[1] * scale[2] / scale[0]))
    seeds = [replace(ill, seed=s, **old) for s in range(12)]
    wide = [render(s, matrix=32).record["ventricle_scale"] for s in seeds]
    assert max(wide) == pytest.approx(2.7) and min(wide) < 2.7


def test_the_recorded_volumes_follow_the_height_of_the_head():
    spec = pt.PatientSpec("brain", "healthy", 3, details=("sinuses", "hippocampus"))
    a, b = (render(s, matrix=32).record for s in (spec, replace(spec, head_height_cv=0.05)))
    scale = b["head_height_scale"]
    assert scale != 1.0
    assert b["hippocampus_mm3"] == pytest.approx(scale * a["hippocampus_mm3"])
    for name, ml in a["air_ml"].items():
        assert b["air_ml"][name] == pytest.approx(scale * ml), name


def test_iron_names_no_nucleus_in_the_hippocampus():
    spec = pt.PatientSpec("brain", "healthy", 3, details=("hippocampus",))
    before = volume(spec)[2]
    after = with_iron(before)
    left, nuclei = cells(after, "deep_grey"), cells(after, *IRON_MG_KG)
    assert torch.equal(left | nuclei, cells(before, "deep_grey"))
    heights = [m.record["slice_z_mm"] for m in before]
    assert left.sum() > 5 and nuclei.sum() > 50
    assert all(z < -20 for z, one in zip(heights, left, strict=True) if one.any())
    assert all(z > -20 for z, one in zip(heights, nuclei, strict=True) if one.any())


def test_a_named_nucleus_keeps_its_fibres_and_kurtosis():
    maps = render(pt.PatientSpec("brain", "healthy", 3), matrix=48)
    micro = fb.Microstructure()
    a, b = (fb.fibre_truth(m, micro) for m in (maps, with_iron(maps)))
    for name in ("directions", "fractions", "axon_share", "fa", "md", "mk"):
        assert torch.equal(getattr(a, name), getattr(b, name)), name
    assert float(a.mk[tissue_mask(maps, "deep_grey")].min()) > 0


def test_the_fields_of_metal_and_of_blood_add():
    maps = render(pt.PatientSpec("brain", "healthy", 3), matrix=64)
    ny, nx = maps.pd.shape
    mask = torch.zeros_like(maps.labels, dtype=torch.bool)
    mask[ny // 2 - 4 : ny // 2 + 4, nx // 3 - 4 : nx // 3 + 4] = True
    bled = insert_haemorrhage(maps, mask, age_days=2.0)
    clip = implant("aneurysm_clip", (30.0, -20.0, 0.0), metal="titanium")
    blood, metal = carry_susceptibility(bled).b0_hz, with_implant(bled, clip).maps.b0_hz
    assert float(blood.abs().max()) > 5 and float(metal.abs().max()) > 5
    first = with_implant(carry_susceptibility(bled), clip).maps
    last = carry_susceptibility(with_implant(bled, clip).maps)
    for both in (first, last):
        torch.testing.assert_close(both.b0_hz, blood + metal, rtol=1e-5, atol=1e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_draws_the_options_together():
    a, b = volume(ALL), volume(ALL, "cuda")
    same = a[0] == b[0].cpu()
    assert b[1].is_cuda and float((~same).float().mean()) < 1e-3
    torch.testing.assert_close(a[1][same], b[1].cpu()[same], rtol=1e-4, atol=1e-3)
