"""A tumour that the maps hold: it starts from its labels, does not recede untreated, and dies slowly."""

from __future__ import annotations

import math
from dataclasses import replace
from itertools import pairwise

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_course as pc
from spectramr_io import patient_twin as pt
from spectramr_io.heterogeneous_growth import HeterogeneousGrowth
from spectramr_io.patient_treatments import Chemotherapy, Radiotherapy, Surgery
from spectramr_io.patient_volume import render_volume
from spectramr_io.tissue_ops import tissue_mask, without_lesion
from spectramr_io.tumour_growth import COMPARTMENTS, DENSITY_KNOTS, GrowthParams
from spectramr_io.tumour_start import held_density

GRID = {"matrix": 112, "oversample": 1}


def patient(seed, **kw):
    return render(pt.PatientSpec("brain", "tumour", seed), **{**GRID, **kw})


def area(maps, *names):
    return int((tissue_mask(maps, *names) if names else maps.lesion >= 0.5).sum())


@pytest.mark.parametrize("seed", range(8))
def test_an_untreated_tumour_grows_and_keeps_every_compartment(seed):
    maps = patient(seed)
    sizes = [
        (area(m), area(m, "tumour_rim", "tumour_core"), area(m, "tumour_core"))
        for m in (maps, *pc.course(maps, [0, 1, 15, 60, 180], kind="tumour", seed=seed))
    ]
    assert sizes[0] == sizes[1]  # day 0 is the patient
    for before, after in pairwise(sizes[1:]):
        assert all(b >= a for a, b in zip(before, after, strict=True))
    assert sizes[3][0] > 1.03 * sizes[0][0]


@pytest.mark.parametrize("growth", [None, HeterogeneousGrowth()])
def test_the_density_agrees_with_the_labels(growth):
    maps = patient(1)
    knots = DENSITY_KNOTS if growth is None else (0.0, 0.16, growth.rim, growth.core)
    u = held_density(maps, without_lesion(maps), None, knots)
    for k, low in enumerate(knots[1:]):
        assert torch.equal(u >= low, tissue_mask(maps, *COMPARTMENTS[k:]))


def test_the_density_outside_falls_off_as_the_tail_of_a_front():
    maps = render(pt.PatientSpec("brain", "healthy", 0), **GRID)
    white = maps.label_names.index("white_matter")
    x = (
        torch.arange(112)[None].expand(112, 112) * 2.0
    )  # a straight edge in uniform tissue, 2 mm cells
    flat = replace(
        maps,
        labels=torch.where(x < 60, maps.label_names.index("oedema"), white).to(torch.uint8),
        lesion=(x < 60).float(),
    )
    p = GrowthParams(rho=0.012, d_grey=0.24, d_white=0.24)
    u = held_density(flat, without_lesion(flat), p)[56]
    # The decay of the difference equation D (u- - 2 u + u+) / h^2 = rho u.
    step = math.acosh(1 + p.rho * 4 / (2 * p.d_white))
    assert float(u[35] / u[36]) == pytest.approx(math.exp(step), rel=0.05)


def test_a_day_does_not_depend_on_later_days():
    maps = patient(4)
    both = [Radiotherapy(start_day=5), Surgery(day=40)]
    short = pc.course(maps, [10, 30], kind="tumour", seed=0, treatment=both)
    long = pc.course(maps, [10, 30, 60, 200], kind="tumour", seed=0, treatment=both)
    for a, b in zip(short, long, strict=False):
        assert torch.equal(a.t2_ms, b.t2_ms) and torch.equal(a.labels, b.labels)


def test_dead_tissue_clears_slowly_after_radiotherapy():
    maps, days = patient(4), [0, 40, 60, 90, 365]
    states = pc.course(maps, days, kind="tumour", seed=0, treatment=Radiotherapy())
    dead = [s.record["course"]["necrotic_area_mm2"] for s in states]
    assert dead[0] == 0 and dead[1] > dead[2] > dead[4] == 0
    start = area(maps)
    assert area(states[2]) > 0.5 * start
    gone = pc.course(
        maps, days[:3], kind="tumour", seed=0, treatment=Radiotherapy(clearance_days=0)
    )
    assert (
        area(gone[2]) < 0.3 * area(states[2])
        and "necrotic_area_mm2" not in gone[2].record["course"]
    )


def test_killed_cells_leave_with_their_time_constant():
    maps, still = patient(4), GrowthParams(rho=1e-9, d_grey=1e-9, d_white=1e-9)
    beam = Radiotherapy(fractions=1, dose_gy=10.0, alpha_per_gy=0.2, clearance_days=30.0)
    states = pc.course(maps, [0, 30], kind="tumour", seed=0, treatment=beam, params=still)
    # Where the start is 1, the living hold `s` and the dead `(1 - s) exp(-t / 30)`.
    added = [s.record["course"]["added_area_mm2"] for s in states]
    start = float(held_density(maps, without_lesion(maps), still).sum()) * 4.0
    s = beam.survival
    want = 0.5 * start * (s + (1 - s) * math.exp(-1) - 1)
    assert added[0] == pytest.approx(0.0, abs=0.02 * start)
    assert added[1] == pytest.approx(want, rel=0.03)


def test_a_drug_and_a_knife_reach_the_held_tumour():
    maps = patient(4)
    drug = Chemotherapy(kill_per_day=0.2, cycles=2)
    free, treated = (
        pc.course(maps, [40], kind="tumour", seed=0, treatment=t)[0] for t in (None, drug)
    )
    assert area(treated) < 0.8 * area(free)
    cut = pc.course(maps, [30], kind="tumour", seed=0, treatment=Surgery(day=10))[0]
    assert area(cut, "tumour_rim", "tumour_core") < 0.2 * area(maps, "tumour_rim", "tumour_core")


def test_a_stack_does_not_recede_either():
    spec = pt.PatientSpec("brain", "tumour", 4)
    stack = render_volume(
        spec, matrix=64, fov_mm=224, slices=5, slice_mm=5.0, field_t=3.0, oversample=1
    )
    states = [stack, *pc.course(stack, [0, 15, 60], kind="tumour", seed=0)]
    sizes = [sum(area(m) for m in s) for s in states]
    assert sizes[0] == sizes[1] <= sizes[2] <= sizes[3]


@pytest.mark.parametrize("days", [-1.0, float("nan"), float("inf")])
def test_a_clearance_that_is_no_time_is_refused(days):
    with pytest.raises(ValueError, match="clearance_days"):
        Radiotherapy(clearance_days=days)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    def states(device):
        return pc.course(
            patient(4, device=device), [0, 30, 60], kind="tumour", seed=0, treatment="radiotherapy"
        )

    for a, b in zip(states("cpu"), states("cuda"), strict=True):
        assert b.t2_ms.is_cuda
        assert float((a.labels != b.labels.cpu()).float().mean()) < 2e-3
        same = a.labels == b.labels.cpu()
        torch.testing.assert_close(a.t2_ms[same], b.t2_ms.cpu()[same], rtol=1e-2, atol=1e-1)
