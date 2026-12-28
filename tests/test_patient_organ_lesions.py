"""The lesions of the breast, the lumbar spine and the shoulder: where they lie, how large they are and what
they change."""

from __future__ import annotations

import numpy as np
import pytest
from _patient import coords, healthy, label, render, spin_echo
from spectramr_io import patient_twin as pt

#: The lesion, its pathology, anatomy and the tissues it may take the place of.
LESIONS = {
    "breast_cancer": ("breast", {"fibroglandular", "fat"}),
    "disc_degeneration": ("lumbar_spine", {"nucleus_pulposus"}),
    "disc_herniation": ("lumbar_spine", {"annulus_fibrosus", "fat", "csf", "spinal_cord"}),
    "cuff_tear": ("shoulder", {"tendon"}),
}
MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def of(anatomy, seed=1, pathology="healthy", **kw):
    return pt.PatientSpec(anatomy, pathology, seed, **kw)


@pytest.mark.parametrize("pathology", LESIONS)
def test_a_lesion_lies_in_its_tissue_and_changes_nothing_else(pathology):
    anatomy, hosts = LESIONS[pathology]
    for seed in range(8):
        spec = of(anatomy, seed, pathology)
        m, plain = render(spec), healthy(spec)
        inside = m.lesion.numpy() > 0
        assert inside.any(), seed
        assert {plain.label_names[i] for i in np.unique(plain.labels.numpy()[inside])} <= hosts
        assert np.array_equal(inside, pt.disease_masks(m)[pathology].numpy())
        for name in MAPS:
            got, was = (getattr(k, name).numpy()[~inside] for k in (m, plain))
            assert np.array_equal(got, was), name


@pytest.mark.parametrize("pathology", LESIONS)
def test_severity_makes_the_lesion_larger(pathology):
    anatomy, _ = LESIONS[pathology]
    area = [
        float(render(of(anatomy, 5, pathology, severity=s)).lesion.sum()) for s in (0.1, 0.5, 1.0)
    ]
    assert area[0] < area[1] < area[2]


@pytest.mark.parametrize("seed", range(10))
def test_a_cancer_of_the_breast_is_a_ball_of_the_recorded_size(seed):
    spec = of("breast", seed, "breast_cancer", severity=1.0)
    m = render(spec, matrix=256)
    y, x = coords(m)
    c, inside = m.record["centre_mm"], m.lesion.numpy() > 0
    radius = m.record["diameter_mm"] / 2
    assert radius == 15.0
    assert np.hypot(x - c[0], y - c[1])[inside].max() <= radius
    pixel = 360 / m.labels.shape[-1]
    assert inside.sum() * pixel**2 == pytest.approx(np.pi * radius**2, rel=0.04)
    # Its T2 is 1.48 times that of the gland and its diffusion slower.
    gland = label(m, "fibroglandular")
    ratio = [np.median(q.numpy()[inside]) / np.median(q.numpy()[gland]) for q in (m.t2_ms, m.adc)]
    assert ratio == pytest.approx([1.48, 0.54], rel=1e-2)


def test_degenerated_discs_are_dark_and_as_many_as_the_severity_says():
    for severity, grade, count, low, high in (
        (0.1, "II to III", 1, 0.56, 0.83),
        (1.0, "IV to V", 4, 0.37, 0.38),
    ):
        spec = of("lumbar_spine", 6, "disc_degeneration", severity=severity)
        m, plain = render(spec), healthy(spec)
        inside, nucleus = m.lesion.numpy() > 0, label(plain, "nucleus_pulposus")
        assert m.record["pfirrmann_grade"] == grade and len(m.record["discs"]) == count
        assert low <= (m.t2_ms.numpy()[inside] / plain.t2_ms.numpy()[inside]).mean() <= high
        y, _ = coords(m)
        centres = {n: c[1] for n, c in m.record["disc_centres_mm"].items()}
        for name, at in centres.items():
            level = nucleus & (np.abs(y - at) < 5)
            assert inside[level].all() if name in m.record["discs"] else not inside[level].any()
        assert np.median(spin_echo(m, 0)[inside]) < 0.85 * np.median(spin_echo(plain, 0)[inside])


def test_a_herniation_narrows_the_canal_by_its_length():
    spec = of("lumbar_spine", 1, "disc_herniation", severity=1.0)
    m, plain = render(spec), healthy(spec)
    y, x = coords(m)
    inside = m.lesion.numpy() > 0
    disc = m.record["disc_centres_mm"][m.record["disc"]]
    row = np.abs(y - m.record["centre_mm"][1]) < 1.0
    canal = [(label(k, "csf") | label(k, "spinal_cord"))[row].sum() for k in (m, plain)]
    assert canal[0] < 0.7 * canal[1]
    assert (x[inside] > disc[0] + 10).all(), "it leaves the disc towards the back"


@pytest.mark.parametrize(("severity", "kind"), [(0.2, "partial"), (0.8, "full thickness")])
def test_a_tear_fills_the_part_of_the_cuff_it_goes_through_with_fluid(severity, kind):
    spec = of("shoulder", 3, "cuff_tear", severity=severity, tissue_cv=0.0)
    m = render(spec, matrix=256)
    y, x = coords(m)
    inside, head = m.lesion.numpy() > 0, m.record["head_centre_mm"]
    r = np.hypot(x - head[0], y - head[1])
    inner = m.record["head_radius_mm"] + m.record["cartilage_mm"] + 0.3
    assert m.record["tear"] == kind and r[inside].min() >= inner - 1e-6
    reach = inner + m.record["depth"] * m.record["cuff_mm"]
    assert r[inside].max() == pytest.approx(reach, abs=0.4)
    assert np.unique(m.t2_ms.numpy()[inside]) == pytest.approx([653.0])
