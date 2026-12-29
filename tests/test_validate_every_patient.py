"""No patient of the library escapes the validation."""

from importlib import import_module
from pathlib import Path

import pytest
from _validation import NO_VOLUME, PEOPLE, volume
from spectramr_io import patient_twin as pt


def test_every_anatomy_is_checked_in_one_file():
    files = {p.stem for p in Path(__file__).parent.glob("test_validate_*.py")} - {
        Path(__file__).stem
    }
    checked = [a for name in sorted(files) for a in import_module(name).ANATOMIES]
    assert len(checked) == len(set(checked))
    known = {a for a, _, _ in pt.list_patients()}
    assert known == set(checked), "add a row to _validation.PEOPLE and the anatomy to a test file"
    assert known == {p.anatomy for p in PEOPLE}
    assert all(p.organs for p in PEOPLE)


@pytest.mark.parametrize("pathology", NO_VOLUME)
def test_what_is_left_out_still_has_no_volume(pathology):
    anatomy = next(a for a, p, _ in pt.list_patients() if p == pathology)
    person = next(p for p in PEOPLE if p.anatomy == anatomy)
    with pytest.raises(ValueError, match="it has no volume"):
        volume(person, pathology)
