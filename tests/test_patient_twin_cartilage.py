"""The knee: cartilage thickness against the record, and focal defects."""

from __future__ import annotations

import numpy as np
import pytest
from _patient import coords, healthy, label, render
from spectramr_io import patient_twin as pt

SEEDS = (0, 1, 2, 3, 4)
KNEE = ("background", "fat", "muscle", "marrow", "bone", "cartilage", "meniscus", "fluid")


def spec(seed, pathology="cartilage_damage", **kw):
    return pt.PatientSpec("knee", pathology, seed, **kw)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_healthy_knee_has_its_tissues_and_the_recorded_thickness(seed):
    m = render(spec(seed, "healthy"))
    for name in KNEE:
        assert label(m, name).sum() > 20, name
    assert not m.adc_known and m.adc.abs().sum() == 0 and m.lesion.sum() == 0
    y, x = coords(m)
    cell = m.fov_mm[0] / m.labels.shape[0]
    cartilage = label(m, "cartilage")
    for key, centre, pick in (
        ("femur", "femur_centre_mm", True),
        ("tibia", "tibia_centre_mm", False),
    ):
        cx = m.record[centre][0]
        col = np.argmin(np.abs(x[0] - cx))
        ys = y[:, col][cartilage[:, col]]
        boundary = (
            m.record["femur_centre_mm"][1]
            + m.record["femur_radius_mm"]
            + m.record["femur_cartilage_mm"]
            + 0.3
        )
        ys = ys[ys < boundary] if pick else ys[ys > boundary]
        assert abs(len(ys) * cell - m.record[f"{key}_cartilage_mm"]) <= cell, key
        assert 1.4 <= m.record[f"{key}_cartilage_mm"] <= 2.2


@pytest.mark.parametrize("seed", SEEDS)
def test_defects_replace_cartilage_with_fluid_and_degenerate_around(seed):
    m, h = render(spec(seed, severity=0.8)), healthy(spec(seed))
    damage = label(m, "cartilage_damage")
    assert damage.sum() > 20 and 1 <= m.record["defect_count"] <= 3
    assert np.array_equal(damage, m.lesion.numpy() > 0)
    assert np.all(label(h, "cartilage")[damage])
    for name in ("t1_ms", "t2_ms", "pd", "labels"):
        a, b = getattr(m, name).numpy(), getattr(h, name).numpy()
        assert np.array_equal(a[~damage], b[~damage]), name
    t2 = m.t2_ms.numpy()[damage]
    normal = h.t2_ms.numpy()[label(h, "cartilage")].mean()
    fluid = t2 > 5 * normal
    assert fluid.sum() > 10
    np.testing.assert_allclose(t2[~fluid], 1.33 * normal, rtol=1e-5)
    ratio = m.t1_ms.numpy()[damage][~fluid] / h.t1_ms.numpy()[label(h, "cartilage")].mean()
    assert np.all((ratio >= 1.16 - 1e-4) & (ratio <= 1.24 + 1e-4))


def test_severity_sets_depth_and_width():
    mild, full = (render(spec(0, severity=s)).record["defects"][0] for s in (0.05, 1.0))
    assert mild["depth_fraction"] == pytest.approx(0.2875) and full["depth_fraction"] == 1.0
    assert full["width_mm"] == 20.0 and mild["width_mm"] == pytest.approx(4.8)


def test_knee_refusals():
    with pytest.raises(ValueError, match="needs a pixel of at most 0.7 mm"):
        render(spec(0), matrix=96)
    with pytest.raises(ValueError, match="no cited values at 7 T"):
        render(spec(0), field_t=7.0)
    with pytest.raises(ValueError, match="knee_adc is a knee option"):
        render(pt.PatientSpec("brain", "healthy", 0, knee_adc=True))
    with pytest.raises(ValueError, match="belongs to anatomy 'knee', not 'brain'"):
        render(pt.PatientSpec("brain", "cartilage_damage", 0))
