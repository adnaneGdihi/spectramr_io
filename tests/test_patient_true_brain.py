"""The detail `true_shape` of a brain: cortex of one thickness, ventricles in one piece, the parts of a head in their order, lesions on it."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pytest
import torch
from _patient import label, render
from scipy import ndimage
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume

TRUE = ("true_shape",)
SPAN: dict[str, Any] = {
    "matrix": 224,
    "fov_mm": 224,
    "slices": 85,
    "slice_mm": 2.0,
    "field_t": 3.0,
    "oversample": 1,
}


@lru_cache(maxsize=2)
def volume(seed=2, pathology="healthy", severity=None, device="cpu"):
    spec = pt.PatientSpec("brain", pathology, seed, severity=severity, details=TRUE)
    return render_volume(spec, **SPAN, device=device)


def cells(layers, *names):
    known = layers[0].label_names
    return np.isin(
        torch.stack([m.labels for m in layers]).cpu().numpy(), [known.index(n) for n in names]
    )


def height(mask):
    """The mean z in mm."""
    return (np.nonzero(mask)[0].mean() - 42) * 2.0


def test_grey_matter_has_the_thickness_that_the_record_says():
    maps = render(pt.PatientSpec("brain", "healthy", 2, details=TRUE), matrix=672)
    pixel = 224 / maps.labels.shape[0]
    grey = label(maps, "cortical_grey")
    # The middle of the ribbon is where the distance to its faces is largest; the slice cuts some folds at an angle.
    depth = ndimage.distance_transform_edt(grey) * pixel
    ridge = depth[(depth == ndimage.maximum_filter(depth, 5)) & (depth > 0.5)]
    assert 2 * np.median(ridge) == pytest.approx(maps.record["cortex_thickness_mm"], rel=0.2)


def test_the_ventricles_are_one_system():
    parts, _n = ndimage.label(cells(volume(), "ventricle"), np.ones((3, 3, 3)))
    sizes = np.sort(np.bincount(parts.ravel())[1:])[::-1]
    assert sizes[0] / sizes.sum() > 0.97, sizes[:5]


def test_the_parts_lie_as_in_a_head():
    layers = volume()
    at = {
        n: height(cells(layers, n))
        for n in ("ventricle", "deep_grey", "cerebellum_brainstem", "vitreous", "spinal_cord")
    }
    assert at["deep_grey"] > at["cerebellum_brainstem"] > at["spinal_cord"]
    assert at["ventricle"] > at["cerebellum_brainstem"] and at["deep_grey"] > at["vitreous"]
    # The tentorium lies over the cerebellum, and brain is on both sides of the falx.
    dura = cells(layers, "dura")
    middle = cells(layers, "cortical_grey", "white_matter")[60]
    assert dura[55:70, :, 108:116].any() and middle[:, :100].any() and middle[:, 124:].any()


def test_slices_follow_each_other_without_a_jump():
    brain = cells(volume(), "cortical_grey", "white_matter", "deep_grey", "cerebellum_brainstem")
    area = brain.sum((1, 2)).astype(float)
    assert (np.abs(np.diff(area)) < 0.17 * area.max()).all()


def test_one_seed_gives_one_brain_and_another_other_folds():
    a, b = (render(pt.PatientSpec("brain", "healthy", 2, details=TRUE)) for _ in range(2))
    c = render(pt.PatientSpec("brain", "healthy", 5, details=TRUE))
    assert torch.equal(a.labels, b.labels) and not torch.equal(a.labels, c.labels)


@pytest.mark.parametrize(
    "name",
    ["tumour", "stroke", "multiple_sclerosis", "meningioma", "metastases", "white_matter_disease"],
)
def test_a_lesion_lies_in_the_brain(name):
    spec = pt.PatientSpec("brain", name, 2, severity=0.8, details=TRUE)
    maps, before = render(spec), render(pt.PatientSpec("brain", "healthy", 2, details=TRUE))
    lesion = maps.lesion.numpy() > 0
    inside = ndimage.binary_dilation(
        sum(label(before, n) for n in ("cortical_grey", "white_matter", "deep_grey", "cerebellum_brainstem", "csf", "ventricle", "dura")) > 0
    )  # fmt: skip
    assert lesion.any() and (lesion & ~inside).sum() == 0


def test_a_stroke_of_the_basilar_artery_lies_in_the_cerebellum():
    spec = pt.PatientSpec(
        "brain", "stroke", 2, severity=0.9, territory="vertebrobasilar", details=TRUE
    )
    layers = render_volume(spec, **SPAN)
    assert height(cells(layers, "stroke")) < -25


def test_dementia_shrinks_this_brain_too():
    def cortex(layers):
        return cells(layers, "cortical_grey").sum()

    sick = volume(2, "dementia", 1.0)
    assert cortex(sick) < 0.93 * cortex(volume())
    assert cells(sick, "ventricle").sum() > 1.3 * cells(volume(), "ventricle").sum()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
def test_the_gpu_draws_the_same_brain():
    host, device = volume(), volume(device="cuda")
    same = [
        float((a.labels == b.labels.cpu()).float().mean())
        for a, b in zip(host, device, strict=True)
    ]
    assert min(same) > 0.9999
