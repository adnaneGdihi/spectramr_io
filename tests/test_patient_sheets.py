"""The drawn patients against stored small pictures, so that a change of an organ is seen and looked at.

After a wanted change: ``python ci/patient_sheets.py OUT``, look at the pictures, then ``python ci/patient_sheets.py --bless``.
"""

import numpy as np
import pytest
from _validation import PEOPLE, drawn
from _views import SMALL, VIEWS, every, sections

#: The share of cells that may differ: folds go through the ``libm`` of the machine.
SLACK = 0.002


@pytest.fixture(scope="module")
def stored():
    with np.load(VIEWS) as file:
        return dict(file)


def named(view, names):
    """``view`` with the names of its labels, which may have moved in the list."""
    return np.append(np.asarray(names, dtype="U40"), "")[np.where(view == 255, len(names), view)]


@pytest.mark.parametrize(
    ("key", "person", "pathology", "stage"), [pytest.param(*e, id=e[0]) for e in every()]
)
def test_a_patient_looks_as_it_did(stored, key, person, pathology, stage):
    assert key in stored, "a new patient: look at its sheet, then bless"
    layers = drawn(person, pathology, stage)
    now = named(sections(layers, SMALL), layers[0].label_names)
    changed = (now != named(stored[key], stored["names"])).mean()
    assert changed <= SLACK, f"{changed:.1%} of the cells changed: look at the sheet, then bless"


def test_nothing_is_stored_that_is_no_patient(stored):
    assert set(stored) == {"names", *(e[0] for e in every())}


def test_a_moved_organ_is_seen():
    person = next(p for p in PEOPLE if p.anatomy == "abdomen")
    view = sections(drawn(person, "healthy", None), SMALL)
    assert (view != np.roll(view, 1, -1)).mean() > 10 * SLACK
