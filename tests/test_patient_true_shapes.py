"""The detail `true_shape` of the lumbar spine and the neck."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy import ndimage
from spectramr_io import patient_susceptibility
from spectramr_io import patient_twin as pt
from spectramr_io.patient_susceptibility import patient_b0
from spectramr_io.patient_volume import render_volume

TRUE = ("true_shape",)


def cells(anatomy, matrix, fov, slices, dz, *, seed=1, pathology="healthy", details=TRUE):
    spec = pt.PatientSpec(anatomy, pathology, seed, details=details)
    layers = render_volume(
        spec, matrix=matrix, fov_mm=fov, slices=slices, slice_mm=dz, field_t=3.0, oversample=1
    )
    names = layers[0].label_names
    labels = torch.stack([m.labels for m in layers]).numpy()
    return lambda *n: np.isin(labels, [names.index(k) for k in n]), layers[0].record


def test_the_sacrum_leans_back_and_the_discs_follow_the_curve():
    _, record = cells("lumbar_spine", 340, 340, 1, 4.0)
    x = np.array([c[0] for c in record["disc_centres_mm"].values()])
    assert 25 < record["sacral_slope_deg"] < 60
    # L3/L4 is far to the front, both ends lie behind.
    assert x.argmin() in (3, 4) and x[0] > x.min() + 8 and x[-1] > x.min() + 8


def test_marrow_of_a_body_is_one_piece():
    at, _ = cells("lumbar_spine", 340, 340, 25, 2.0)
    parts, _n = ndimage.label(at("vertebral_marrow"), np.ones((3, 3, 3)))
    sizes = np.sort(np.bincount(parts.ravel())[1:])[::-1] * 0.002
    assert (sizes[:8] > 12).all(), sizes[:12]


def test_a_nerve_leaves_beside_the_middle():
    at, _record = cells("lumbar_spine", 340, 340, 41, 1.5)
    nerve = at("spinal_cord")
    for k in (20 - 12, 20 + 12):
        _, n = ndimage.label(nerve[k])
        assert n >= 5, "nerves in the foramina, 18 mm from the middle"


def test_the_windpipe_goes_over_into_the_larynx():
    at, record = cells("neck", 200, 200, 59, 2.0)
    air = at("gas")
    parts, _n = ndimage.label(air, np.ones((3, 3, 3)))
    assert np.sort(np.bincount(parts.ravel())[1:])[-1] > 0.98 * air.sum()
    area = air.sum((1, 2))
    folds = round(record["vocal_folds_z_mm"] / 2) + 29
    below = area[15]
    assert area[folds] < 0.5 * below, "the folds are the narrowest place"
    assert below == pytest.approx(np.pi * record["airway_radius_mm"] ** 2, rel=0.1)


def test_a_vertebral_artery_runs_on_each_side():
    at, record = cells("neck", 400, 200, 13, 4.0)
    blood = at("blood")
    x = record["vertebral_artery_x_mm"]
    for side in (-1, 1):
        i = round(side * x / 0.5 + 200)
        assert blood[:, 220:240, i - 2 : i + 3].any((1, 2)).all()


def test_the_vertebrae_of_a_neck_are_apart_with_discs_between():
    at, _record = cells("neck", 200, 200, 101, 1.0)
    bone, disc = (
        at("vertebral_marrow")[:, 112, 100],
        at("nucleus_pulposus", "annulus_fibrosus")[:, 112, 100],
    )
    _, bodies = ndimage.label(bone)
    _, discs = ndimage.label(disc)
    assert 5 <= bodies <= 7 and 5 <= discs <= 7


def test_every_anatomy_has_a_static_field_and_a_reach():
    known = {a for a, _, _ in pt.list_patients()}
    assert known == set(patient_susceptibility.B0) == set(patient_susceptibility.REACH_MM)


def test_the_field_of_a_true_brain_holds_the_neck_below_it(monkeypatch):
    spec = pt.PatientSpec("brain", "healthy", 1, details=("true_shape",))

    def field():
        return patient_b0(spec, matrix=48, fov_mm=224, field_t=3.0, offset_mm=-40.0)

    whole = field()
    # Cut at 60 mm, the head would end in air 20 mm under this slice.
    monkeypatch.delitem(patient_susceptibility.DETAIL_REACH_MM, ("brain", "true_shape"))
    assert float((whole - field()).abs().max()) > 10.0


@pytest.mark.parametrize("anatomy", [a for d, a in pt.list_details() if d == "true_shape"])
def test_a_true_shape_goes_as_far_as_its_anatomy(anatomy):
    def reaches(mm, *details):
        spec = pt.PatientSpec(anatomy, "healthy", 1, details=details)
        try:
            render_volume(spec, matrix=32, fov_mm=300, slices=3, slice_mm=mm, field_t=3.0)
        except ValueError as refused:
            assert "reaches" in str(refused)
            return False
        return True

    assert reaches(100.0, "true_shape") == (anatomy == "brain" or reaches(100.0))
    assert reaches(150.0, "true_shape") == reaches(150.0)
