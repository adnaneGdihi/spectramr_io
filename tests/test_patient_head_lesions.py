"""The masses, haemorrhages and shapes of `late_rows.rs` in a brain: size, place, contrast and what a patient may not have at once."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch
from _patient import coords, label, render
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

SPAN: dict[str, Any] = {
    "matrix": 112,
    "fov_mm": 224,
    "slices": 41,
    "slice_mm": 2.0,
    "field_t": 3.0,
    "oversample": 1,
}


def patient(pathology, severity=0.6, seed=3, **kw):
    return pt.PatientSpec("brain", pathology, seed, severity=severity, **kw)


def cells(spec, *names):
    """Bool ``(z, y, x)`` of the labels ``names`` on 2 mm cells."""
    layers = render_volume(spec, **SPAN)
    known = layers[0].label_names
    return np.isin(torch.stack([m.labels for m in layers]).numpy(), [known.index(n) for n in names])


def ml(mask):
    return mask.sum() * 0.008


@pytest.mark.parametrize(
    "name,labels",
    [
        ("meningioma", ("meningioma",)), ("abscess", ("abscess_rim", "abscess_core")),
        ("cavernoma", ("cavernoma", "cavernoma_rim")), ("metastases", ("metastasis",)),
    ],
)  # fmt: skip
def test_a_worse_lesion_holds_more(name, labels):
    small, large = (ml(cells(patient(name, s), *labels)) for s in (0.2, 0.9))
    assert 0 < small < 0.7 * large


def test_a_ball_has_the_volume_of_its_diameter():
    spec = patient("cavernoma")
    radius = render(spec).record["diameter_mm"] / 2
    held = ml(cells(spec, "cavernoma", "cavernoma_rim"))
    # The lobes reach in by 20 percent, on average by 10.
    assert held == pytest.approx(4 / 3 * np.pi * (0.9 * radius) ** 3 / 1000, rel=0.08)


def test_a_meningioma_sits_on_the_skull_and_pushes_the_brain_not_the_bone():
    spec = patient("meningioma", 0.9)
    maps, before = render(spec), render(pt.PatientSpec("brain", "healthy", 3))
    skull = label(before, "bone") | label(before, "background") | label(before, "fat")
    assert np.array_equal(
        skull, label(maps, "bone") | label(maps, "background") | label(maps, "fat")
    )
    from scipy import ndimage

    mass = label(maps, "meningioma")
    assert (ndimage.binary_dilation(mass, iterations=2) & label(maps, "bone")).any()
    # The white matter keeps most of its area, so it moved and was not only covered.
    left = label(maps, "white_matter").sum() + label(maps, "oedema").sum()
    lost = label(before, "white_matter").sum() - left
    assert lost < 0.75 * mass.sum()


def test_a_subdural_haematoma_is_a_crescent_on_one_side():
    maps = render(patient("subdural_haematoma", 0.6, stage="acute"))
    blood = label(maps, "haemorrhage_acute")
    x = np.nonzero(blood)[1] - (blood.shape[1] - 1) / 2
    side = 1 if maps.record["side"] == "positive_x" else -1
    assert (x * side > 0).all()
    pixel = maps.fov_mm[1] / blood.shape[1]
    middle = blood[blood.shape[0] // 2].sum() * pixel
    assert middle == pytest.approx(maps.record["thickness_mm"], abs=1.5 * pixel)
    high = np.nonzero(blood)[0]
    assert np.ptp(high) * pixel > 6 * maps.record["thickness_mm"]
    assert not (maps.lesion.numpy() > 0)[label(maps, "bone")].any()


def test_water_that_does_not_get_out_widens_the_ventricles_and_closes_the_sulci():
    def of(pathology, severity=None):
        spec = pt.PatientSpec("brain", pathology, 3, severity=severity)
        return (
            ml(cells(spec, "ventricle")),
            ml(cells(spec, "csf")),
            ml(cells(spec, "cortical_grey", "white_matter")),
        )

    (v0, c0, b0), (v1, c1, _), (v2, c2, b2) = (
        of("healthy"),
        of("hydrocephalus", 0.3),
        of("hydrocephalus", 1.0),
    )
    assert v0 < v1 < v2 and v2 > 2.5 * v0
    assert c0 > c1 > c2
    assert b2 > 0.85 * b0


def test_pus_moves_less_than_the_middle_of_a_tumour():
    maps = render(patient("abscess"))
    adc = {
        n: float(maps.adc[torch.from_numpy(label(maps, n))].mean())
        for n in ("abscess_core", "white_matter")
    }
    assert 0.5e-3 < adc["abscess_core"] < 0.75e-3 < 1.1 * adc["white_matter"]
    tumour = render(patient("tumour"))
    assert adc["abscess_core"] < 0.5 * float(
        tumour.adc[torch.from_numpy(label(tumour, "tumour_core"))].mean()
    )


def test_metastases_lie_at_the_border_of_the_grey_matter():
    record = render(patient("metastases", 1.0)).record
    healthy = render(pt.PatientSpec("brain", "healthy", 3))
    assert record["lesion_count"] == len(record["lesions"]) >= 8
    x, y, z = record["lesions"][0]["centre_mm"]
    pixel = healthy.fov_mm[0] / healthy.labels.shape[0]
    j, i = (round(v / pixel + healthy.labels.shape[0] / 2) for v in (y, x))
    around = healthy.labels[j - 6 : j + 7, i - 6 : i + 7].numpy()
    names = {healthy.label_names[n] for n in np.unique(around)}
    assert z == 0 and {"cortical_grey", "white_matter"} <= names


def test_one_hippocampus_is_small_and_bright():
    spec = patient("epilepsy_sclerosis", 0.9)
    sick, whole = ml(cells(spec, "hippocampal_sclerosis")), 0.0
    record = render(spec).record
    volume = record["hippocampus_mm3"] / 1000
    assert sick == pytest.approx(volume, rel=0.35)
    assert record["hippocampus_left"] == pytest.approx(1 - 0.6 * 0.9)
    whole = ml(cells(pt.PatientSpec("brain", "healthy", 3, details=("hippocampus",)), "deep_grey"))
    left = ml(cells(spec, "deep_grey", "hippocampal_sclerosis"))
    # Only one of the two has shrunk.
    assert whole - left == pytest.approx(volume / (1 - 0.54) * 0.54, rel=0.35)


@pytest.mark.parametrize(
    "name,label_of", [("meningioma",) * 2, ("abscess", "abscess_rim"), ("metastases", "metastasis")]
)
def test_agent_shortens_the_t1_of_what_takes_it_up_alone(name, label_of):
    plain, given = (render(patient(name, contrast_agent=a)) for a in (False, True))
    own = torch.from_numpy(label(plain, label_of))
    # 1.5 1/s more.
    more = 1000 / given.t1_ms[own] - 1000 / plain.t1_ms[own]
    assert torch.allclose(more, torch.full_like(more, 1.5), atol=1e-3)
    assert torch.equal(given.t1_ms[~own], plain.t1_ms[~own])


@pytest.mark.parametrize(
    "first,second",
    [("tumour", "meningioma"), ("haemorrhage", "subdural_haematoma"), ("abscess", "metastases")],
)
def test_two_masses_are_refused_by_name(first, second):
    with pytest.raises(ValueError, match=f"a patient has one of tumour, haemorrhage, .*{second}"):
        render(patient(first, also=(pt.Disease(second),)))


def test_two_shapes_of_one_brain_are_refused():
    with pytest.raises(ValueError, match="both set the shape of the brain"):
        render(patient("dementia", also=(pt.Disease("hydrocephalus"),)))


def test_a_mass_moves_the_plaques_of_another_disease():
    also = (pt.Disease("multiple_sclerosis", severity=1.0),)
    maps = render(patient("meningioma", 0.9, also=also, interaction="combined"))
    masks = pt.disease_masks(maps)
    assert masks["meningioma"].any() and masks["multiple_sclerosis"].any()
    alone = render(pt.PatientSpec("brain", "multiple_sclerosis", 3, severity=1.0))
    assert not torch.equal(masks["multiple_sclerosis"], alone.lesion > 0)


@pytest.mark.parametrize("details", [(), ("true_shape",)])
def test_a_subdural_haematoma_stays_above_the_tentorium(details):
    spec = pt.PatientSpec("brain", "subdural_haematoma", 0, severity=1.0, details=details)
    layers = render_volume(spec, matrix=128, fov_mm=224, slices=21, slice_mm=6.0, field_t=3.0)
    blood = np.stack([m.lesion.numpy() > 0 for m in layers])
    z = 6.0 * (np.arange(21) - 10)
    y = coords(layers[0])[0]
    assert blood[z == 0].any() and blood[z == 36].any()
    assert not blood[z < -50].any()
    behind = blood[z == -36][0] & (y > 40)
    assert not behind.any()


def midline(details, pathology, seed, severity=None):
    """x of the middle of the ventricles in the reference slice, mm, and the record."""
    maps = render(pt.PatientSpec("brain", pathology, seed, severity=severity, details=details))
    return coords(maps)[1][label(maps, "ventricle")].mean(), maps.record


@pytest.mark.parametrize("details", [(), ("true_shape",)])
def test_a_subdural_haematoma_shifts_the_midline_by_what_the_record_says(details):
    for severity in (0.3, 0.6, 0.9):
        was, _ = midline(details, "healthy", 1)
        now, record = midline(details, "subdural_haematoma", 1, severity)
        away = 1.0 if record["side"] == "negative_x" else -1.0
        assert away * (now - was) == pytest.approx(record["midline_shift_mm"], abs=0.8)
        # A shift larger than the haematoma is thick was fatal in 10.1186/s12883-015-0479-x.
        assert 0.3 < record["midline_shift_mm"] / record["thickness_mm"] < 1.0


@pytest.mark.parametrize("details", [(), ("true_shape",)])
def test_shift_and_volume_of_a_subdural_haematoma_agree_with_measured_ones(details):
    # 57 patients of 10.1007/s00062-022-01162-1: 0.8 mm for every 10 ml, and 5.6 +- 4.0 mm at the foramen of Monro.
    for severity in (0.4, 0.6, 0.8):
        spec = pt.PatientSpec("brain", "subdural_haematoma", 1, severity=severity, details=details)
        layers = render_volume(spec, matrix=96, fov_mm=224, slices=30, slice_mm=4.0, field_t=3.0)
        cell = 4e-3 * (224 / layers[0].labels.shape[0]) ** 2
        ml = cell * sum(int((m.lesion > 0).sum()) for m in layers)
        shift = layers[0].record["midline_shift_mm"]
        assert 0.5 < 10 * shift / ml < 1.1, (severity, ml, shift)
        assert 1.6 < shift < 9.7


def falx(pathology, seed, severity=None, **options):
    """x of the falx in each row of the reference slice, mm; nan where there is none."""
    spec = pt.PatientSpec("brain", pathology, seed, severity=severity, details=("true_shape",), **options)
    maps = render(spec, matrix=224)
    x = coords(maps)[1]
    on = label(maps, "dura") & (abs(x) < 20) & (abs(coords(maps)[0]) < 60)
    count = on.sum(1)
    return np.where(count > 0, (x * on).sum(1) / np.maximum(count, 1), np.nan), maps.record


@pytest.mark.parametrize("pathology", ["meningioma", "abscess", "tumour", "haemorrhage"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_a_mass_moves_the_falx_by_no_more_than_it_records(pathology, seed):
    options = {"stage": "acute"} if pathology == "haemorrhage" else {}
    was, _ = falx("healthy", seed)
    shifts = []
    for severity in (0.3, 0.6, 0.9):
        now, record = falx(pathology, seed, severity, **options)
        shifts.append(record["midline_shift_mm"])
        # The falx has a gap at the corpus callosum, where the shift may be larger.
        assert np.nanmax(abs(now - was)) < shifts[-1] + 0.7
        assert shifts[-1] < record["displacement_mm"]
    assert shifts == sorted(shifts)
    # Deep in a hemisphere a tumour of 25 mm radius pushes by under 4 mm, and little of it may reach the midline.
    assert shifts[-1] > (0.0 if pathology == "tumour" else 1.0)


def test_an_old_haemorrhage_shifts_nothing():
    _, record = falx("haemorrhage", 0, 0.9, stage="chronic")
    assert record["displacement_mm"] == record["midline_shift_mm"] == 0
