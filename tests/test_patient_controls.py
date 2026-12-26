"""The controls of a patient: the between-patient spread of the tissue values."""

from __future__ import annotations

import pytest
import torch
from _patient import render
from spectramr_io import patient_twin as pt

MAPS = ("t1_ms", "t2_ms", "pd", "adc", "ppm", "labels", "lesion")


def same(a, b):
    return all(torch.equal(getattr(a, n), getattr(b, n)) for n in MAPS)


@pytest.mark.parametrize("anatomy,pathology,stage", pt.list_patients())
def test_an_unset_spread_is_four_percent(anatomy, pathology, stage):
    spec = pt.PatientSpec(anatomy, pathology, 3, stage=stage)
    unset = render(spec)
    assert "tissue_cv" not in unset.record
    four = render(pt.PatientSpec(anatomy, pathology, 3, stage=stage, tissue_cv=0.04))
    assert same(unset, four)
    assert four.record["tissue_cv"] == [0.04] * 4
    assert four.record["tissue_cv_status"] == "assumption"


def test_the_spread_sets_each_quantity():
    def brain(cv):
        return render(pt.PatientSpec("brain", "healthy", 3, tissue_cv=cv))

    none, t1 = brain(0.0), brain((0.1, 0.0, 0.0, 0.0))
    assert torch.equal(none.t2_ms, t1.t2_ms) and torch.equal(none.pd, t1.pd)
    assert not torch.equal(none.t1_ms, t1.t1_ms)
    white = none.labels == none.label_names.index("white_matter")
    assert float(none.t1_ms[white][0]) == 832.0


@pytest.mark.parametrize(
    "cv,why",
    [
        (-0.1, "zero"),
        (0.5, "zero"),
        (float("nan"), "zero"),
        ((0.3, 0.3, 0.0, 0.0), "above T1"),
        ((0.1, 0.1), "number or"),
    ],
)
def test_a_spread_without_physical_tissue_is_refused(cv, why):
    with pytest.raises(ValueError, match=why):
        render(pt.PatientSpec("brain", "healthy", 0, tissue_cv=cv))
