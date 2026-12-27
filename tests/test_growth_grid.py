"""One patient at several resolutions: sampling conserves the content, and growth on the fixed grid
does not follow the scan's matrix. A seed given in cells, the planted bug, does."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.growth_grid import GRID_MM, cell_average, grid_cells, sample_maps
from spectramr_io.lesion_insert import random_site
from spectramr_io.patient_course import course
from spectramr_io.tumour_growth import grow_tumour

FOV = 240.0
#: Object grids of 1, 1.875 and 3.75 mm; the coarsest is the one compared on.
GRIDS = (240, 128, 64)
COARSE = 64


def brain(cells):
    return pt.render_patient(
        pt.PatientSpec("brain", "healthy", 3),
        matrix=cells, fov_mm=FOV, field_t=3.0, oversample=1,
    )  # fmt: skip


def dice(a, b):
    return float(2 * (a & b).sum() / (a.sum() + b.sum()).clamp_min(1))


def test_averaging_keeps_the_total_and_never_copies_the_nearest_cell():
    x = torch.zeros(64, 64)
    x[20:41, 11:30] = 1.0
    for shape in ((32, 32), (24, 40)):
        assert cell_average(x, shape).mean() == pytest.approx(float(x.mean()), rel=1e-5)
    step = torch.tensor([[0.0, 0.0, 1.0, 1.0]]).repeat(4, 1)
    fine = cell_average(step, (16, 16))[0]
    assert ((fine > 0.05) & (fine < 0.95)).sum() >= 2  # a nearest cell copy has none
    assert cell_average(x, x.shape).equal(x)
    assert grid_cells(FOV) == 240 and grid_cells(224.0, 2.0) == 112


def test_sampled_maps_mix_tissue_at_the_edge_by_proton_density():
    maps = brain(128)
    out = sample_maps(maps, (32, 32), oversample=1)
    edge = (out.pd > 0.05) & (cell_average((maps.pd == 0).float(), (32, 32)) > 0.3)
    assert edge.any() and (out.t1_ms[edge] > 200).all()  # empty cells do not pull T1 to 0
    assert out.record["growth_grid_mm"] == pytest.approx(FOV / 128)


def grown(cells_of_the_scan, *, plant=False):
    """The lesion on the coarsest grid for a scan of ``cells_of_the_scan``."""
    fine = brain(cells_of_the_scan if plant else grid_cells(FOV, GRID_MM))
    site = random_site(fine, 5, "white_matter")
    (u,) = grow_tumour(fine, site, (300.0,))
    seen = cell_average(u, (cells_of_the_scan,) * 2) if not plant else u
    return cell_average(seen, (COARSE, COARSE)) > 0.16


def test_one_patient_is_one_tumour_at_every_resolution():
    got = [grown(cells) for cells in GRIDS]
    # Sampling twice (to the scan's grid, then to 3.75 mm) moves only cells cut by the outline.
    assert all(dice(got[0], other) > 0.95 for other in got[1:])


def test_the_planted_cell_unit_bug_fails_the_same_tolerance():
    got = [grown(cells, plant=True) for cells in GRIDS]
    assert min(dice(got[0], other) for other in got[1:]) < 0.8


def test_a_course_on_the_fixed_grid_keeps_its_lesions_at_every_resolution():
    fine = brain(grid_cells(FOV))
    for kind, day in (("multiple_sclerosis", 200.0), ("stroke", 10.0)):
        (state,) = course(fine, (day,), kind=kind, seed=4)
        got = [
            sample_maps(sample_maps(state, (n, n)), (COARSE, COARSE)).lesion > 0.25 for n in GRIDS
        ]
        assert got[0].any() and all(dice(got[0], other) > 0.9 for other in got[1:])


def test_random_site_follows_the_grid_it_is_given():
    places = [torch.tensor(random_site(brain(n), 5, "white_matter")) * FOV / n for n in (240, 128)]
    assert float((places[0] - places[1]).norm()) > 10  # hence the fixed grid
