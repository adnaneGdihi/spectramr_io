"""Abdomen, prostate and female pelvis as volumes: organs that end, join and move."""

import numpy as np
import pytest
import torch
from _patient import render
from _torso import KIDNEY, TRUE, body, centre, mask, ml
from scipy import ndimage
from spectramr_io import patient_twin as pt
from spectramr_io.demographics import Demographics


@pytest.mark.parametrize(
    ("anatomy", "names", "long_mm"),
    [
        ("abdomen", ("liver",), (120, 190)),
        ("abdomen", ("spleen",), (75, 140)),
        ("abdomen", KIDNEY, (95, 150)),
        ("abdomen", ("pancreas",), (50, 100)),
        ("prostate", ("prostate_peripheral", "prostate_transition"), (28, 60)),
        ("prostate", ("urine",), (40, 120)),
        ("female_pelvis", ("myometrium", "cervix", "junctional_zone", "endometrium"), (45, 100)),
        ("female_pelvis", ("ovary",), (20, 48)),
    ],
)
@pytest.mark.parametrize("seed", [1, 2])
def test_an_organ_begins_ends_and_changes_smoothly(anatomy, names, long_mm, seed):
    area = mask(body(anatomy, seed=seed), *names).sum((1, 2)).astype(float)
    held = np.nonzero(area)[0]
    assert held[0] > 0 and held[-1] < len(area) - 1, "it goes on beyond the volume"
    assert area[held[0] : held[-1] + 1].all(), "it has a gap"
    assert long_mm[0] <= 4 * len(held) <= long_mm[1]
    assert np.abs(np.diff(area)).max() < 0.5 * area.max()


def test_the_liver_is_domed_above_and_flat_below():
    liver = mask(body("abdomen"), "liver")
    surface = {}
    for name, z in (
        ("top", len(liver) - 1 - liver[::-1].argmax(0)),
        ("bottom", liver.argmax(0)),
    ):
        # The right lobe in front of the kidney.
        rows, cols = np.mgrid[62:84, 48:70]
        inside = liver.any(0)[62:84, 48:70]
        at, height = np.stack([rows, cols, np.ones_like(rows)], -1)[inside], z[62:84, 48:70][inside]
        fit = np.linalg.lstsq(at.astype(float), height.astype(float), rcond=None)[0]
        surface[name] = 4.0 * float(np.std(height - at @ fit))
    assert surface["bottom"] < 2.0 < surface["top"], surface


def test_breathing_carries_each_organ_by_its_share():
    rest, full = body("abdomen", seed=3), body("abdomen", seed=3, breath=1.0)
    down = rest[0].record["breathing_mm"]
    # A share of the excursion, but for what the abdomen's fixed parts cut off.
    for names, share in ((("liver",), 1.0), (KIDNEY, 0.75), (("pancreas",), 0.6)):
        moved = centre(mask(rest, *names), "abdomen") - centre(mask(full, *names), "abdomen")
        assert moved[0] == pytest.approx(share * down, abs=2.0), names
    still = [mask(v, "vertebral_marrow") for v in (rest, full)]
    assert np.array_equal(*still)


def test_a_true_shape_is_the_same_person():
    for anatomy, keys in (
        ("abdomen", ("body_size", "subcutaneous_fat_mm", "breathing_mm")),
        ("prostate", ("body_size", "subcutaneous_fat_mm", "breathing_mm")),
    ):
        plain, true = (render(pt.PatientSpec(anatomy, "healthy", 5, details=d)) for d in ((), TRUE))
        assert [plain.record[k] for k in keys] == [true.record[k] for k in keys]
        assert not torch.equal(plain.labels, true.labels)


def test_the_bones_of_a_pelvis_have_ends():
    # A plain pelvis draws hip cartilage and pubis through the whole volume.
    layers = body("prostate")
    cartilage = mask(layers, "cartilage").any((1, 2))
    assert 40 <= 4 * cartilage.sum() <= 90
    bones, n = ndimage.label(mask(layers, "bone", "marrow", "vertebral_marrow"), np.ones((3, 3, 3)))
    sizes = np.bincount(bones.ravel())[1:]
    assert (sizes > 0.01 * sizes.sum()).sum() <= 6 and n <= 12


def test_the_layers_of_a_uterus_lie_inside_each_other():
    layers = body("female_pelvis", seed=2)
    grown = {
        n: ndimage.binary_dilation(mask(layers, n), np.ones((3, 3, 3)))
        for n in ("endometrium", "junctional_zone")
    }
    outside = ("fat", "urine", "bowel", "muscle")
    assert not (grown["endometrium"] & mask(layers, *outside)).any()
    assert not (grown["junctional_zone"] & mask(layers, "urine", "bowel")).any()
    lining = layers[0].record["endometrium_mm"]
    assert 4 <= lining <= 9


def test_the_gland_of_a_true_shape_keeps_the_volume_of_an_age():
    from spectramr_io.age_tables import prostate_ml

    for age in (20.0, 60.0):
        seen = [
            render(pt.PatientSpec("prostate", "healthy", s, details=TRUE, demographics=Demographics(age, "male")))
            .record["gland_axes_mm"] for s in range(12)
        ]  # fmt: skip
        mean = np.mean([4 / 3 * np.pi * np.prod(a) * 1e-3 for a in seen])
        assert mean == pytest.approx(prostate_ml(age), rel=0.12)


def test_a_true_shape_of_another_anatomy_is_refused():
    with pytest.raises(ValueError, match="'true_shape' belongs to anatomy 'abdomen' or 'prostate'"):
        render(pt.PatientSpec("knee", "healthy", 1, details=TRUE))


def test_the_tissues_have_plausible_volumes():
    layers = body("female_pelvis", seed=1)
    assert 0.5 <= ml(layers, "endometrium") <= 9
    assert 5 <= ml(layers, "cervix") <= 25


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(
    ("anatomy", "pathology"),
    [("abdomen", "cirrhosis"), ("prostate", "benign_hyperplasia"), ("female_pelvis", "fibroid")],
)
def test_the_kernel_draws_the_same(anatomy, pathology):
    spec = pt.PatientSpec(anatomy, pathology, 3, severity=0.8)
    for index in (-1, 0, 2):
        host, card = (render(spec, slice_index=index, device=d) for d in ("cpu", "cuda"))
        assert torch.equal(host.labels, card.labels.cpu())
        for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm"):
            assert torch.equal(getattr(host, name), getattr(card, name).cpu()), name
