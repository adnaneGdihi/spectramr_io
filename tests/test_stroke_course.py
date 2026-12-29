"""The size of an infarct over time against the two studies it comes from, and the CSF that takes its place."""

from __future__ import annotations

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import patient_twin as pt
from spectramr_io.patient_course import course
from spectramr_io.patient_volume import render_volume
from spectramr_io.stroke_course import infarct_size
from spectramr_io.tissue_ops import displace, tissue_mask

SPEC = pt.PatientSpec("brain", "stroke", 9, stage="acute", hours=3.0, territory="MCA", severity=0.5)
DAYS = [0, 1, 5, 30, 90]


def patient(**kw):
    return render(SPEC, **{"matrix": 112, **kw})


def test_the_sizes_are_those_of_the_studies():
    # 19.3 mL at first, then 34.3, 18.6 and 15.9 mL; a fifth and a third of the expansion is swelling.
    for day, ml in ((5, 34.3), (30, 18.6), (90, 15.9), (400, 15.9)):
        assert infarct_size(day)[1] == pytest.approx(ml / 19.3, abs=0.01)
    for day, swelling in ((1, 0.20), (5, 0.36)):
        grown, size = infarct_size(day)
        assert (size - grown) / (size - 1) == pytest.approx(swelling, abs=0.01)
    assert infarct_size(30, 2)[1] == pytest.approx(infarct_size(30)[1] ** (2 / 3))


def test_an_infarct_grows_swells_and_contracts():
    maps = patient()
    start = float((maps.lesion >= 0.5).sum())
    for day, state in zip(DAYS, course(maps, DAYS, kind="stroke", seed=0), strict=True):
        got = float((state.lesion >= 0.5).sum()) / start
        assert got == pytest.approx(infarct_size(day, 2)[1], rel=0.06), day


def test_csf_widens_where_tissue_is_lost():
    maps = patient()
    start, *_, late = course(maps, DAYS, kind="stroke", seed=0)
    fluid = [int(tissue_mask(m, "csf", "ventricle").sum()) for m in (start, late)]
    cavity, lost = late.record["course"]["cavity_cells"], -late.record["course"]["added_area_mm2"]
    assert lost > 0 and fluid[1] - fluid[0] - cavity > 0.2 * lost
    skull = tissue_mask(maps, "bone", "fat", "background")
    assert torch.equal(late.labels[skull], maps.labels[skull])


def test_a_day_does_not_depend_on_later_days():
    a = course(patient(), [3], kind="stroke", seed=0)[0]
    b = course(patient(), [3, 90], kind="stroke", seed=0)[0]
    assert torch.equal(a.t2_ms, b.t2_ms) and torch.equal(a.labels, b.labels)


def test_an_infarct_in_a_stack_follows_the_volumes():
    stack = render_volume(SPEC, matrix=112, fov_mm=224, slices=13, slice_mm=4.0, field_t=3.0,
                          oversample=1)  # fmt: skip
    start = sum(float((m.lesion >= 0.5).sum()) for m in stack)
    for day, state in zip([5, 90], course(stack, [5, 90], kind="stroke", seed=0), strict=True):
        got = sum(float((m.lesion >= 0.5).sum()) for m in state) / start
        assert got == pytest.approx(infarct_size(day)[1], rel=0.12)


def test_what_is_pulled_off_the_skull_leaves_csf():
    maps = patient()
    n = maps.pd.shape[0]
    pulled = displace(maps, (n / 2, n / 2), -1500.0)
    border = tissue_mask(maps, "bone")
    beside = torch.nn.functional.max_pool2d(border[None].float(), 3, 1, 1)[0] > 0
    beside &= ~tissue_mask(maps, "bone", "fat", "background")
    assert beside.any() and tissue_mask(pulled, "csf")[beside].float().mean() > 0.95


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    a, b = (course(patient(device=d), DAYS, kind="stroke", seed=0) for d in ("cpu", "cuda"))
    for x, y in zip(a, b, strict=True):
        assert y.t2_ms.is_cuda and float((x.labels != y.labels.cpu()).float().mean()) < 2e-3
