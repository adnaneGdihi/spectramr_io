"""Tumour: nested compartments with separate labels, mass effect and contrast agent."""

from __future__ import annotations

import numpy as np
import pytest
from _patient import coords, healthy, label, render
from scipy import ndimage
from spectramr_io import patient_twin as pt

SEEDS = (0, 1, 2, 3, 4)


def spec(seed, **kw):
    return pt.PatientSpec("brain", "tumour", seed, **kw)


def radius_from_centre(m):
    y, x = coords(m)
    cx, cy, _ = m.record["centre_mm"]
    return np.hypot(x - cx, y - cy)


@pytest.mark.parametrize("seed", SEEDS)
def test_compartments_nest(seed):
    m = render(spec(seed, severity=0.6))
    core, rim, oedema = (label(m, n) for n in ("tumour_core", "tumour_rim", "oedema"))
    assert core.sum() > 100 and rim.sum() > 100 and oedema.sum() > 50
    assert not (ndimage.binary_dilation(core) & ~(core | rim)).any()
    r = radius_from_centre(m)
    radius = m.record["diameter_mm"] / 2
    assert r[core].max() <= 0.62 * radius and r[rim].max() <= radius
    assert (
        r[oedema].max() <= radius + m.record["oedema_spread_mm"]
        and r[oedema].min() >= 0.85 * radius
    )


@pytest.mark.parametrize("seed", SEEDS)
def test_mass_effect_keeps_tissue_areas_and_stops_before_the_skull(seed):
    m, h = render(spec(seed)), healthy(spec(seed))
    for name in ("bone", "background", "fat"):
        assert np.array_equal(label(m, name), label(h, name)), name
    far = radius_from_centre(m) > m.record["displacement_reach_mm"]
    assert np.array_equal(m.labels.numpy()[far], h.labels.numpy()[far])
    outside = radius_from_centre(m) > m.record["diameter_mm"] / 2 + m.record["oedema_spread_mm"]
    for name in ("cortical_grey", "white_matter", "csf"):
        was, now = label(h, name)[outside].sum(), label(m, name)[outside].sum()
        assert abs(now / was - 1) <= 0.05, (name, was, now)
    assert not np.array_equal(m.labels.numpy()[outside], h.labels.numpy()[outside])


def test_contrast_agent_changes_the_rim_t1_only():
    plain, agent = render(spec(1)), render(spec(1, contrast_agent=True))
    rim = label(plain, "tumour_rim")
    t1a, t1b = plain.t1_ms.numpy(), agent.t1_ms.numpy()
    np.testing.assert_allclose(1000 / t1b[rim], 1000 / t1a[rim] + 1.5, rtol=1e-6)
    assert np.array_equal(t1a[~rim], t1b[~rim])
    assert plain.t2_ms.equal(agent.t2_ms) and plain.labels.equal(agent.labels)


def test_severity_sets_the_diameter():
    assert render(spec(0, severity=1.0)).record["diameter_mm"] == 50.0
    assert render(spec(0, severity=1e-9)).record["diameter_mm"] == pytest.approx(15.0)


def test_severity_does_not_move_a_tumour():
    """The place has room for the largest one, so a course of severities is one tumour."""
    for seed in range(0, 60, 3):
        centres = {
            tuple(render(spec(seed, severity=v), matrix=32).record["centre_mm"])
            for v in (0.05, 0.5, 1.0)
        }
        assert len(centres) == 1, seed
