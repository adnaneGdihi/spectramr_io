"""Chests, abdomens and pelves. The checks are those of ``_validation``."""

import pytest
from _validation import cases, check_disease, check_organs, check_scan, people

ANATOMIES = ("heart", "abdomen", "prostate", "breast", "fetus")


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("person", people(*ANATOMIES))
def test_organs_have_a_human_size_and_place(person, seed):
    check_organs(person, seed)


@pytest.mark.parametrize(("person", "pathology", "stage"), cases(*ANATOMIES))
def test_a_disease_changes_the_patient_and_marks_its_lesion(person, pathology, stage):
    check_disease(person, pathology, stage)


@pytest.mark.parametrize(("person", "pathology", "stage"), cases(*ANATOMIES))
def test_a_scan_gives_back_the_t2_of_the_patient(person, pathology, stage):
    check_scan(person, pathology, stage)
