"""The patient twin: healthy anatomies, determinism, value status and refusals."""

from __future__ import annotations

import numpy as np
import pytest
from _patient import coords, label, render
from spectramr_io import patient_twin as pt

SEEDS = (0, 1, 2, 3)
BRAIN = (
    "background",
    "fat",
    "bone",
    "csf",
    "cortical_grey",
    "deep_grey",
    "white_matter",
    "ventricle",
    "cerebellum_brainstem",
)


def spec(anatomy="brain", pathology="healthy", seed=0, **kw):
    return pt.PatientSpec(anatomy, pathology, seed, **kw)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_healthy_brain_has_every_tissue_and_no_lesion(seed):
    m = render(spec(seed=seed))
    for name in BRAIN:
        assert label(m, name).sum() > 20, name
    assert m.lesion.sum() == 0 and m.adc_known and m.simulated
    assert m.record["simulated"] == "SIMULATED"
    assert m.labels.shape == (256, 256) and m.t1_ms.dtype.is_floating_point


def test_one_seed_gives_identical_bits_and_seeds_differ():
    a, b, c = render(spec(seed=5)), render(spec(seed=5)), render(spec(seed=6))
    for name in ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion"):
        assert getattr(a, name).equal(getattr(b, name)), name
    assert a.record == b.record and a.record != c.record
    assert not a.labels.equal(c.labels) and not a.t2_ms.equal(c.t2_ms)


@pytest.mark.parametrize("field_t", [3.0, 1.5])
def test_healthy_values_stay_within_two_deviations_of_the_cited_value(field_t):
    cited = {
        (r["name"], r["quantity"]): r["value"] for r in pt.tissue_table() if r["field_t"] == field_t
    }
    for seed in SEEDS:
        m = render(spec(seed=seed), field_t=field_t)
        for name, row in (
            ("white_matter", "white_matter"),
            ("cortical_grey", "cortical_grey"),
            ("csf", "csf"),
        ):
            cells = label(m, name)
            for q, got in (("t1", m.t1_ms), ("t2", m.t2_ms), ("pd", m.pd)):
                ratio = got.numpy()[cells] / cited[row, q]
                assert np.all(np.abs(ratio - 1) <= 0.0801), (name, q, ratio.min(), ratio.max())
        adc = m.adc.numpy()[label(m, "white_matter")] * 1e3
        assert np.all(np.abs(adc / cited["white_matter", "adc"] - 1) <= 0.0801)


def test_every_value_has_a_status_and_a_cited_value_a_reference():
    rows = pt.tissue_table()
    assert {r["status"] for r in rows} == {"source", "derived", "assumption"}
    assert all(bool(r["reference"]) == (r["status"] != "assumption") for r in rows)


def test_slices_differ_and_stay_on_the_grid():
    a, b = render(spec(), slice_index=-2), render(spec(), slice_index=2)
    assert not a.labels.equal(b.labels)
    y, x = coords(a)
    head = ~label(a, "background")
    assert np.abs(x[head]).max() < 90 and np.abs(y[head]).max() < 110


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"anatomy": "liver"}, "unknown anatomy 'liver'"),
        ({"pathology": "gout"}, "unknown pathology 'gout'"),
        ({"stage": "acute"}, "takes no stage"),
        ({"hours": 2.0}, "hours is a stroke option"),
        ({"territory": "MCA"}, "territory is a stroke option"),
        ({"contrast_agent": True}, "contrast_agent is a tumour option"),
        ({"severity": 0.5}, "severity has no meaning"),
    ],
)
def test_refusals_by_name(kw, match):
    args = {"anatomy": "brain", "pathology": "healthy", "seed": 0, **kw}
    with pytest.raises(ValueError, match=match):
        pt.render_patient(pt.PatientSpec(**args), matrix=64, fov_mm=224, field_t=3.0)


def test_field_slice_and_grid_refusals():
    with pytest.raises(ValueError, match="no cited values at 14 T"):
        render(spec(), field_t=14.0)
    with pytest.raises(ValueError, match="slice_index must be in -2..=2"):
        render(spec(), slice_index=3)
    with pytest.raises(ValueError, match="must be positive"):
        render(spec(), oversample=0)


@pytest.mark.parametrize(
    ("field_t", "white", "status"),
    [
        (0.006, "extrapolated", "extrapolated"), (0.064, "source", "derived"),  # CSF: interpolated
        (0.3, "derived", "derived"), (7.0, "source", "source"), (11.7, "extrapolated", "extrapolated"),
    ],
)  # fmt: skip
def test_t1_and_t2_follow_the_field_and_the_record_says_how_they_are_known(field_t, white, status):
    table = {(r["name"], r["quantity"]): r for r in pt.tissue_table(field_t)}
    m = render(spec(seed=2), field_t=field_t)
    assert m.record["relaxation_status"] == status
    assert table["white_matter", "t1"]["status"] == white
    inside = m.labels == m.label_names.index("white_matter")
    for name in ("t1", "t2"):
        value = getattr(m, f"{name}_ms")[inside].median().item()
        assert value == pytest.approx(table["white_matter", name]["value"], rel=0.081)
    ratios = [r for (_, q), r in table.items() if q.endswith("ratio")]
    assert ratios and {r["status"] for r in ratios} == {"assumption"}


def test_an_unsupported_device_raises_by_name():
    with pytest.raises(NotImplementedError, match="render_patient"):
        pt.render_patient(spec(), matrix=16, fov_mm=224, field_t=3.0, device="meta")


@pytest.mark.parametrize(
    ("anatomy", "pathology", "name", "values"),
    [
        ("brain", "tumour", "white_matter", (818.57428, 81.268791, 0.72967869)),
        ("brain", "tumour", "tumour_core", (1964.5782, 528.24713, 0.87561440)),
        ("knee", "cartilage_damage", "cartilage", (1069.6564, 37.052052, 0.82147324)),
        ("knee", "cartilage_damage", "cartilage_damage", (1272.3032, 49.279228, 0.82147324)),
    ],
)
def test_tissues_added_later_leave_the_drawn_values_alone(anatomy, pathology, name, values):
    """Recorded before the heart, abdomen and prostate were added: their draws come last."""
    m = render(pt.PatientSpec(anatomy, pathology, 7))
    got = [np.median(q.numpy()[label(m, name)]) for q in (m.t1_ms, m.t2_ms, m.pd)]
    assert got == pytest.approx(values, rel=1e-6)
