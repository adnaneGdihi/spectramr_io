"""A lesion of one disease that another pushes keeps its own size, also when it lies where the push begins."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import _native
from spectramr_io.patient_course import CourseDisease, course
from spectramr_io.patient_twin import PatientSpec, render_patient
from spectramr_io.tissue_ops import displace, opened, tissue_mask


def test_a_lesion_in_a_growing_tumour_is_not_drawn_larger():
    """Seed 26 has a multiple sclerosis lesion near the seed of its tumour."""
    maps = render_patient(
        PatientSpec("brain", "healthy", 26), matrix=160, fov_mm=224.0, field_t=3.0, oversample=1
    )
    days, name = (0.0, 180.0, 365.0), "multiple_sclerosis"
    both = course(maps, days, kind="tumour", seed=26, also=[CourseDisease(name)])
    alone = course(maps, days, kind=name, seed=_native.derive_seed(26, "course_also", [name]))
    cell = (224 / 160) ** 2
    for a, b in zip(both, alone, strict=True):
        got, own = (float(tissue_mask(m, "ms_lesion").sum()) * cell for m in (a, b))
        # A lesion under the tumour is replaced, and one outside is moved to within a cell of its edge.
        assert got <= 1.1 * own + 4 * cell


@pytest.mark.parametrize("anatomy, size", [("brain", 120.0)])
def test_the_opened_room_is_where_no_tissue_came(anatomy, size):
    maps = render_patient(
        PatientSpec(anatomy, "healthy", 1), matrix=128, fov_mm=224.0, field_t=3.0, oversample=1
    )
    middle = (60.0, 64.0)
    room = opened(maps, middle, size)
    assert float(room.sum()) * (224 / 128) ** 2 == pytest.approx(size, rel=0.15)
    assert not opened(maps, middle, -size).any()
    # Every cell of the room repeats the centre, so its label is that of the centre.
    moved = displace(maps, middle, size)
    assert (moved.labels[room] == maps.labels[60, 64]).all()
