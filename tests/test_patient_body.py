"""The heart, the abdomen and the prostate: what is drawn, how it moves and what is refused."""

from __future__ import annotations

import numpy as np
import pytest
from _patient import healthy, label, render, spin_echo
from spectramr_io import patient_twin as pt
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_ops import stack

SEEDS = range(12)
SHOWN = {
    "heart": "fat muscle bone marrow csf blood myocardium lung liver",
    "abdomen": "fat muscle bone marrow csf blood liver spleen renal_cortex renal_medulla gas bowel",
    "prostate": "fat muscle bone marrow cartilage gas bowel urine prostate_peripheral "
    "prostate_transition",
}


def centre(maps, name):
    return np.argwhere(label(maps, name)).mean(0) * maps.fov_mm[0] / maps.labels.shape[0]


@pytest.mark.parametrize("anatomy", SHOWN)
@pytest.mark.parametrize("seed", SEEDS)
def test_every_organ_is_drawn_and_nothing_else(anatomy, seed):
    m = render(pt.PatientSpec(anatomy, "healthy", seed))
    found = {m.label_names[i] for i in m.labels.unique().tolist()}
    assert found == {"background", *SHOWN[anatomy].split()}
    assert not m.lesion.any()
    edge = np.concatenate([m.labels.numpy()[k] for k in (0, -1)] + [m.labels.numpy()[:, 0]])
    assert not edge.any(), "the body reaches the edge of the field of view"


@pytest.mark.parametrize(
    ("anatomy", "tissue", "t1", "t2"),
    [
        ("heart", "myocardium", 1230, 46),
        ("abdomen", "liver", 809, 34),
        ("abdomen", "renal_medulla", 1545, 81),
        ("prostate", "prostate_peripheral", 2240, 146),
    ],
)
def test_values_are_the_cited_ones_and_scale_with_the_field(anatomy, tissue, t1, t2):
    spec = pt.PatientSpec(anatomy, "healthy", 4)
    high, low = render(spec), render(spec, field_t=1.5)
    cells = label(high, tissue)
    assert high.t1_ms.numpy()[cells] == pytest.approx(t1, rel=0.081)
    assert high.t2_ms.numpy()[cells] == pytest.approx(t2, rel=0.081)
    slope = {"liver": 0.275, "renal_medulla": 0.275}.get(tissue, 0.4203)
    ratio = low.t1_ms.numpy()[cells] / high.t1_ms.numpy()[cells]
    assert ratio == pytest.approx(0.5**slope, rel=1e-4)
    assert high.record["relaxation_status"] == low.record["relaxation_status"] == "assumption"


@pytest.mark.parametrize(
    ("anatomy", "pathology", "stage", "host"),
    [
        ("heart", "infarct", "acute", "myocardium"),
        ("heart", "infarct", "chronic", "myocardium"),
        ("abdomen", "liver_lesion", None, "liver"),
        ("prostate", "cancer", None, "prostate_peripheral"),
    ],
)
@pytest.mark.parametrize("seed", range(6))
def test_a_lesion_lies_in_its_tissue_and_changes_nothing_else(
    anatomy, pathology, stage, host, seed
):
    m = render(pt.PatientSpec(anatomy, pathology, seed, stage=stage))
    plain = healthy(pt.PatientSpec(anatomy, pathology, seed, stage=stage))
    inside = m.lesion.numpy() > 0
    allowed = label(plain, host) | (label(plain, "blood") if host == "liver" else False)
    assert inside.any() and not (inside & ~allowed).any()
    for name in ("t1_ms", "t2_ms", "pd", "adc", "labels"):
        assert np.array_equal(getattr(m, name).numpy()[~inside], getattr(plain, name)[~inside])


def test_what_each_lesion_looks_like():
    def ratio(anatomy, pathology, b, stage=None):
        spec = pt.PatientSpec(anatomy, pathology, 1, stage=stage, severity=0.6)
        m = render(spec)
        inside = m.lesion.numpy() > 0
        return np.median(spin_echo(m, b)[inside]) / np.median(spin_echo(healthy(spec), b)[inside])

    assert ratio("prostate", "cancer", 0) < 0.6
    # Its short T2 hides the restricted diffusion at b = 1000; at 2000 it is bright.
    at_1000 = ratio("prostate", "cancer", 1000)
    assert 0.7 < at_1000 < 1.2 and ratio("prostate", "cancer", 2000) > 1.5 * at_1000
    assert ratio("abdomen", "liver_lesion", 0) > 1.5
    assert ratio("heart", "infarct", 0, "acute") > 1.1
    chronic = ratio("heart", "infarct", 0, "chronic")
    assert 0.85 < chronic < 1.15, "an old scar has nearly no T2 contrast"


def test_a_fatty_liver_is_water_and_fat_that_add_up():
    spec = pt.PatientSpec("abdomen", "fatty_liver", 2, severity=0.5)
    slab, plain = render(spec), healthy(spec)
    water, fat = slab.layers
    share = slab.record["fat_fraction"] if hasattr(slab, "record") else water.record["fat_fraction"]
    assert share == pytest.approx(0.2)
    liver = label(plain, "liver")
    whole = plain.pd.numpy()
    assert ((water.pd + fat.pd).numpy() / 2) == pytest.approx(whole, rel=1e-5)
    assert fat.pd.numpy()[liver] / 2 == pytest.approx(share * whole[liver], rel=1e-5)
    assert not fat.pd.numpy()[~liver].any()
    assert np.unique(fat.ppm.numpy()[liver]).tolist() == pytest.approx([-3.4], abs=0.3)
    assert water.ppm.numpy()[liver].max() == 0.0
    assert (fat.t1_ms.numpy()[liver] < water.t1_ms.numpy()[liver]).all()
    with pytest.raises(ValueError, match="no volume"):
        render_volume(spec, matrix=32, fov_mm=400, slices=3, slice_mm=5, field_t=3.0)
    with pytest.raises(ValueError, match="pools of one slice"):
        stack(slab, "course")


def test_the_heart_contracts_at_constant_wall_and_the_seed_keeps_its_draws():
    spec = pt.PatientSpec("heart", "healthy", 5)
    grid = {"matrix": 384, "fov_mm": 384}
    rest, squeezed = render(spec, **grid), render(spec, phase=(0.0, 1.0), **grid)
    (endo, epi), (small, outer) = (m.record["lv_radii_mm"] for m in (rest, squeezed))
    assert small == pytest.approx(0.64 * endo)
    assert outer**2 - small**2 == pytest.approx(1.136 * (epi**2 - endo**2))
    assert outer - small > 1.35 * (epi - endo), "the wall thickens"
    assert label(squeezed, "blood").sum() < 0.8 * label(rest, "blood").sum()
    # The same tissue values and body: only the shape follows the phase.
    assert (
        rest.t1_ms[label(rest, "myocardium")]
        .unique()
        .equal(squeezed.t1_ms[label(squeezed, "myocardium")].unique())
    )
    assert np.array_equal(label(rest, "background"), label(squeezed, "background"))


def test_breathing_moves_the_organs_by_their_share_and_not_the_spine():
    spec = pt.PatientSpec("abdomen", "healthy", 3)
    grid = {"matrix": 32, "fov_mm": 400, "slices": 65, "slice_mm": 4.0, "field_t": 3.0}

    def height(name, phase):
        stack = render_volume(spec, phase=phase, oversample=2, **grid)
        area = np.array([label(m, name).sum() for m in stack], float)
        return (area * np.arange(len(area)) * 4.0).sum() / area.sum(), stack

    amplitude = render(spec).record["breathing_mm"]
    assert 6 <= amplitude <= 15
    for name, share in (("spleen", 0.85), ("renal_medulla", 0.75)):
        (out, a), (full, b) = (height(name, (p, 0.0)) for p in (0.0, 1.0))
        assert out - full == pytest.approx(share * amplitude, abs=1.5), name
    assert np.array_equal(label(a[32], "marrow"), label(b[32], "marrow"))


def test_a_lesion_moves_with_its_organ():
    spec = pt.PatientSpec("heart", "infarct", 3, stage="acute", severity=1.0)
    rest, breath = render(spec), render(spec, phase=(1.0, 0.0))
    moved = breath.record["lv_centre_mm"][1] - rest.record["lv_centre_mm"][1]
    assert moved > 1.5
    assert (centre(breath, "infarct") - centre(rest, "infarct"))[0] == pytest.approx(moved, abs=1.5)


def test_refusals_name_the_reason():
    with pytest.raises(ValueError, match="does not move with the breath"):
        render(pt.PatientSpec("knee", "healthy", 0), phase=(0.5, 0.0))
    with pytest.raises(ValueError, match="does not move with the beat"):
        render(pt.PatientSpec("prostate", "healthy", 0), phase=(0.0, 0.5))
    with pytest.raises(ValueError, match=r"beat must be in \[0, 1.5\]"):
        render(pt.PatientSpec("heart", "healthy", 0), phase=(0.0, 1.6))
    with pytest.raises(ValueError, match="stroke|heart"):
        render(pt.PatientSpec("heart", "stroke", 0))
    with pytest.raises(ValueError):
        render(pt.PatientSpec("heart", "healthy", 0), field_t=7.0)
    with pytest.raises(ValueError, match="pixel"):
        render(pt.PatientSpec("prostate", "cancer", 0), matrix=64)
