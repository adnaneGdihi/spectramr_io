"""Chests, abdomens and pelves. The checks are those of ``_validation``."""

import pytest
from _validation import cases, check_disease, check_organs, check_scan, people

ANATOMIES = ("heart", "abdomen", "prostate", "breast", "fetus", "thorax")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("person", people(*ANATOMIES))
def test_organs_have_a_human_size_and_place(person, seed):
    check_organs(person, seed)


@pytest.mark.parametrize(("person", "pathology", "stage"), cases(*ANATOMIES))
def test_a_patient_has_the_disease_and_scans(person, pathology, stage):
    check_disease(person, pathology, stage)
    check_scan(person, pathology, stage)
