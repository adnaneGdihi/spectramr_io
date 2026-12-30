"""The thinnest subdural haematomas: a thin layer that hardly moves the midline, and the drawn range as it was."""

from __future__ import annotations

from itertools import pairwise

import pytest

torch = pytest.importorskip("torch")

from _patient import render
from spectramr_io import patient_twin as pt


def haematoma(severity, details=()):
    maps = render(
        pt.PatientSpec("brain", "subdural_haematoma", 1, severity=severity, details=details)
    )
    return (
        maps.record["thickness_mm"],
        maps.record["midline_shift_mm"],
        int((maps.lesion > 0).sum()),
    )


@pytest.mark.parametrize("details", [(), ("true_shape",)])
def test_the_thinnest_is_thin_and_grows(details):
    rows = [haematoma(s, details) for s in (0.001, 0.02, 0.05, 0.099, 0.1, 0.2)]
    for smaller, larger in pairwise(rows):
        assert smaller[0] < larger[0] and smaller[1] < larger[1] and smaller[2] <= larger[2]
    thick, shift, cells = rows[1]
    assert thick < 3.0 and shift < 1.6 and cells > 0
    assert rows[0][0] == pytest.approx(2.0, abs=0.1) and 0.9 < rows[0][1] < 1.2
    # No step where the drawn range begins.
    assert rows[4][0] - rows[3][0] < 0.1


@pytest.mark.parametrize("severity", [0.1, 0.5, 0.9, 1.0])
def test_the_drawn_range_keeps_its_thickness(severity):
    assert haematoma(severity)[0] == 5.0 + 15.0 * severity
    drawn = render(pt.PatientSpec("brain", "subdural_haematoma", 3)).record
    assert 0.1 <= drawn["severity"] <= 0.9
    assert drawn["thickness_mm"] == 5.0 + 15.0 * drawn["severity"]
