"""Multiple sclerosis: count and sites of the record, and where the lesions lie."""

from __future__ import annotations

import numpy as np
import pytest
from _patient import coords, healthy, label, render
from scipy import ndimage
from spectramr_io import patient_twin as pt

SEEDS = (0, 1, 2, 3, 4, 5)


def spec(seed, **kw):
    return pt.PatientSpec("brain", "multiple_sclerosis", seed, **kw)


def inside(maps, lesion, z):
    """The cells of one record lesion on the slice at ``z``."""
    y, x = coords(maps)
    cx, cy, cz = lesion["centre_mm"]
    c, s = np.cos(lesion["angle_rad"]), np.sin(lesion["angle_rad"])
    u = ((x - cx) * c + (y - cy) * s) / (lesion["long_axis_mm"] / 2)
    v = ((y - cy) * c - (x - cx) * s) / (lesion["short_axis_mm"] / 2)
    return u * u + v * v + ((z - cz) / (lesion["short_axis_mm"] / 2)) ** 2 <= 1.0


@pytest.mark.parametrize("seed", SEEDS)
def test_every_listed_lesion_is_drawn_and_nothing_else_is(seed):
    first = render(spec(seed))
    listed = first.record["lesions"]
    assert first.record["lesion_count"] == len(listed) and 3 <= len(listed) <= 20
    assert {r["site"] for r in listed} == {"periventricular", "juxtacortical", "infratentorial"}
    assert all(3.0 <= r["long_axis_mm"] <= 15.0 for r in listed)
    drawn = 0
    for index in range(-2, 3):
        m = render(spec(seed), slice_index=index)
        lesion = label(m, "ms_lesion")
        union = np.zeros_like(lesion)
        for row in listed:
            cells = inside(m, row, 5.0 * index)
            union |= cells
            if row["centre_mm"][2] == 5.0 * index:
                assert (cells & lesion).sum() >= 3, row
                drawn += 1
        assert not (lesion & ~union).any()
        assert ndimage.label(lesion)[1] >= sum(r["centre_mm"][2] == 5.0 * index for r in listed)
    assert drawn == len(listed)
    assert label(first, "ms_lesion").any()


@pytest.mark.parametrize("seed", SEEDS)
def test_sites_touch_what_they_are_named_for(seed):
    listed = render(spec(seed)).record["lesions"]
    for row in listed:
        index = int(row["centre_mm"][2] / 5)
        m = render(spec(seed), slice_index=index)
        own = inside(m, row, 5.0 * index) & label(m, "ms_lesion")
        near = ndimage.binary_dilation(own, iterations=3)
        if row["site"] == "periventricular":
            assert (near & label(m, "ventricle")).any(), row
        elif row["site"] == "juxtacortical":
            assert (near & label(m, "cortical_grey")).any(), row
        else:
            assert (near & label(m, "cerebellum_brainstem")).any(), row


def test_severity_sets_count_and_load():
    mild, heavy = (render(spec(0, severity=s)).record for s in (0.05, 1.0))
    assert mild["lesion_count"] == 4 and heavy["lesion_count"] == 20
    assert heavy["lesion_volume_mm3"] > 5 * mild["lesion_volume_mm3"]


def test_only_lesion_cells_differ_from_the_healthy_patient_and_hold_the_cited_ratios():
    m = render(spec(2))
    h = healthy(spec(2))
    lesion = m.lesion.numpy() > 0
    for name in ("t1_ms", "t2_ms", "pd", "adc", "labels"):
        a, b = getattr(m, name).numpy(), getattr(h, name).numpy()
        assert np.array_equal(a[~lesion], b[~lesion]), name
    white = label(h, "white_matter")
    cells = lesion & white
    for name, ratio in (("t1_ms", 1.54), ("t2_ms", 1.27), ("pd", 1.23), ("adc", 1.65)):
        got = getattr(m, name).numpy()[cells].mean() / getattr(h, name).numpy()[white].mean()
        assert got == pytest.approx(ratio, rel=1e-4), name


def test_a_coarse_pixel_is_refused():
    with pytest.raises(ValueError, match="multiple_sclerosis needs a pixel of at most 2 mm"):
        render(spec(0), matrix=96)
