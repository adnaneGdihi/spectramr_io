"""No patient of the library escapes the validation."""

import ast
from pathlib import Path

from _validation import NO_VOLUME, PEOPLE
from spectramr_io import patient_twin as pt


def _checked():
    """The anatomies that the ``test_validate_*.py`` files name."""
    out = []
    for path in sorted(Path(__file__).parent.glob("test_validate_*.py")):
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "ANATOMIES":
                out += ast.literal_eval(node.value)
    return out


def test_every_anatomy_is_checked_in_one_file():
    checked = _checked()
    assert len(checked) == len(set(checked))
    drawn = {a for a, _, _ in pt.list_patients()}
    assert drawn == set(checked), "add a row to _validation.PEOPLE and the anatomy to a test file"
    assert drawn == {p.anatomy for p in PEOPLE}
    assert all(p.organs for p in PEOPLE)


def test_what_is_left_out_exists():
    assert set(NO_VOLUME) <= {p for _, p, _ in pt.list_patients()}
