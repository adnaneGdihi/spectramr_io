"""Stroke: territory, stages, and the closed-form diffusion contrast of contract 4.6."""

from __future__ import annotations

import numpy as np
import pytest
from _patient import coords, healthy, label, render, spin_echo
from spectramr_io import patient_twin as pt

TERRITORIES = ("ACA", "MCA", "PCA", "vertebrobasilar")


def spec(seed=0, stage="acute", **kw):
    return pt.PatientSpec("brain", "stroke", seed, stage=stage, **kw)


@pytest.mark.parametrize("territory", TERRITORIES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_lesion_never_leaves_its_territory(territory, seed):
    for index in range(-2, 3):
        s = spec(seed, "chronic", territory=territory, severity=1.0)
        m, h = render(s, slice_index=index), healthy(s, slice_index=index)
        lesion = label(m, "stroke")
        y, x = coords(m)
        for nx, ny, d in m.record["territory_half_planes"]:
            assert np.all(nx * x[lesion] + ny * y[lesion] <= d + 1e-9)
        hosts = (
            ("cerebellum_brainstem",)
            if territory == "vertebrobasilar"
            else ("cortical_grey", "deep_grey", "white_matter")
        )
        assert np.all(np.isin(h.labels.numpy()[lesion], [h.label_names.index(n) for n in hosts]))
        if index == 0:
            assert lesion.sum() > 100
            side = 1 if m.record["side"] == "positive_x" else -1
            assert np.all(side * x[lesion] > 0)


def mirrored(seed, stage, **kw):
    """(signal ratio at b=0, at b=1000, ADC ratio): lesion over mirrored white matter."""
    s = spec(seed, stage, territory="MCA", **kw)
    m, h = render(s), healthy(s)
    cells = label(m, "stroke") & label(h, "white_matter")
    rows, cols = np.nonzero(cells)
    other = 2 * int(m.labels.shape[1] / m.oversample // 2 * m.oversample + 1) - 1 - cols
    keep = (other >= 0) & (other < m.labels.shape[1])
    host = np.zeros_like(cells)
    host[rows[keep], other[keep]] = True
    host &= label(m, "white_matter")
    assert cells.sum() > 100 and host.sum() > 50
    s0, s1 = spin_echo(m, 0.0), spin_echo(m, 1000.0)
    estimate = np.log(s0[cells] / s1[cells]) / 1000.0
    np.testing.assert_allclose(estimate, m.adc.numpy()[cells], rtol=1e-6)
    host_adc = np.log(s0[host].mean() / s1[host].mean()) / 1000.0
    return (
        s0[cells].mean() / s0[host].mean(),
        s1[cells].mean() / s1[host].mean(),
        estimate.mean() / host_adc,
    )


@pytest.mark.parametrize("seed", range(6))
def test_acute_at_3_h_shows_at_high_b_and_hardly_at_b0(seed):
    b0, b1000, adc = mirrored(seed, "acute", hours=3.0)
    assert 0.95 <= b0 <= 1.12 and b1000 >= 1.3
    assert adc == pytest.approx(0.58, rel=0.05)


@pytest.mark.parametrize("seed", range(6))
def test_chronic_and_subacute_are_shine_through_told_apart_by_adc(seed):
    b0, b1000, adc = mirrored(seed, "chronic")
    assert b0 >= 1.5 and b1000 > 1.1 and adc >= 1.3
    b0, b1000, adc = mirrored(seed, "subacute")
    assert b0 > 1.25 and b1000 > 1.25 and adc == pytest.approx(1.0, rel=0.05)


def test_acute_t2_grows_with_the_hours():
    early, late = (mirrored(0, "acute", hours=h)[0] for h in (1.0, 9.0))
    assert late > early + 0.08


def test_stages_hours_and_territories_are_refused_by_name():
    for kw, match in (
        ({"stage": "hyperacute"}, "unknown stage 'hyperacute'"),
        ({"stage": "chronic", "hours": 2.0}, "hours applies to the acute stage"),
        ({"hours": 12.0}, "must be in 0..=9"),
        ({"territory": "AICA"}, "unknown territory 'AICA'"),
    ):
        with pytest.raises(ValueError, match=match):
            render(spec(**{"stage": "acute", **kw}))
    with pytest.raises(ValueError, match="belongs to anatomy 'brain', not 'knee'"):
        render(pt.PatientSpec("knee", "stroke", 0))


def test_unset_fields_are_drawn_from_the_seed():
    records = [render(pt.PatientSpec("brain", "stroke", s)).record for s in range(16)]
    assert {r["stage"] for r in records} == {"acute", "subacute", "chronic"}
    assert {r["territory"] for r in records} == set(TERRITORIES)
