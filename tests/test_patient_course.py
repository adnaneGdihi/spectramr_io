"""Disease courses: log-kill and growth against closed forms, the area the mass effect keeps, the
infarct's time course, MS lesions, refusals."""

from __future__ import annotations

import math
import warnings

import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import lesion_insert as li
from spectramr_io import patient_course as pc
from spectramr_io import patient_treatments as pt_
from spectramr_io import patient_twin as pt
from spectramr_io import stroke_course, tissue_ops
from spectramr_io.measured_maps import table_value
from spectramr_io.tumour_growth import GrowthParams, grow_tumour

#: Cells that hardly move: what is left is the reaction and the treatment.
STILL = 1e-12


def healthy(device="cpu"):
    return render(pt.PatientSpec("brain", "healthy", 0), device=device)


def site_of(maps):
    return li.random_site(maps, 4, "white_matter")


def still(maps, days, rho=STILL, **kw):
    p = GrowthParams(rho=rho, d_grey=STILL, d_white=STILL)
    return grow_tumour(maps, site_of(maps), days, p, **kw)


def test_chemotherapy_is_a_log_kill_of_the_days_it_is_on():
    maps = healthy()
    drug = pt_.Chemotherapy(kill_per_day=0.05, cycles=2, on_days=5, cycle_days=28)
    out = still(maps, [0.0, 40.0], rates=drug.rates())
    cell = site_of(maps)
    assert float(out[1][cell] / out[0][cell]) == pytest.approx(math.exp(-0.05 * 10), rel=1e-5)


def test_growth_under_kill_follows_the_logistic_solution():
    maps = healthy()
    rho, k, t = 0.1, 0.04, 60.0
    seed = torch.full(maps.pd.shape, 0.05)
    u = still(maps, [t], rho=rho, initial=seed, rates=[(0.0, t, k)])[0]
    r, cap = rho - k, (rho - k) / rho
    want = cap * 0.05 / (0.05 + (cap - 0.05) * math.exp(-r * t))
    assert float(u[site_of(maps)]) == pytest.approx(want, rel=0.01)


def test_radiotherapy_leaves_the_linear_quadratic_survival():
    rt = pt_.Radiotherapy(fractions=10, alpha_per_gy=0.03, alpha_beta_gy=10.0, dose_gy=2.0)
    maps = healthy()
    events = [(d, lambda u: (u * rt.survival, None)) for d in rt.days()]
    out = still(maps, [0.0, 30.0], events=events)
    cell = site_of(maps)
    # Day 0 already holds the first fraction.
    want = math.exp(-9 * (0.03 * 2 + 0.003 * 4))
    assert float(out[1][cell] / out[0][cell]) == pytest.approx(want, rel=1e-4)
    assert rt.days()[:6] == [0, 1, 2, 3, 4, 7]


def test_treatment_shrinks_and_surgery_leaves_a_fluid_cavity():
    maps = healthy()
    days = [600.0, 660.0]
    free = pc.course(maps, days, kind="tumour", seed=3)
    drugs = [pt_.Radiotherapy(start_day=600), pt_.Chemotherapy(start_day=600)]
    treated = pc.course(maps, days, kind="tumour", treatment=drugs, seed=3)
    assert treated[1].lesion.sum() < 0.8 * free[1].lesion.sum()
    cut = pc.course(maps, days, kind="tumour", treatment=pt_.Surgery(day=630), seed=3)
    assert torch.equal(cut[0].t2_ms, free[0].t2_ms)
    cavity = li.tissue_mask(cut[1], "csf") & (free[1].lesion > 0)
    assert cavity.sum() > 20 and cut[1].t1_ms[cavity].min() > 3000
    assert [t["name"] for t in cut[1].record["course"]["treatment"]] == ["surgery"]


def test_a_surgery_says_what_it_removed_and_warns_of_nothing():
    maps = healthy()
    days, surgery = [290.0, 600.0], pt_.Surgery(day=300)
    with pytest.warns(UserWarning, match="day 300 removes nothing"):
        kept = pc.course(maps, days, kind="tumour", treatment=surgery, seed=3)
    # The growth steps to the day of the surgery, so the free one visits it too.
    free = pc.course(maps, [290.0, 300.0, 600.0], kind="tumour", seed=3)
    assert free[2].lesion.sum() > 0 and torch.equal(kept[1].t2_ms, free[2].t2_ms)
    assert "surgery" not in kept[0].record["course"]
    assert kept[1].record["course"]["surgery"] == [{"day": 300.0, "removed_area_mm2": 0.0}]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cut = pc.course(maps, days[1:], kind="tumour", treatment=pt_.Surgery(day=600), seed=3)
    (done,) = cut[0].record["course"]["surgery"]
    dense = grow_tumour(maps, li.random_site(maps, 3, "white_matter"), days[1:])[0] >= 0.8
    assert done["removed_area_mm2"] == pytest.approx(float(dense.sum()) * (224 / 256) ** 2)


def test_mass_effect_keeps_the_area_of_tissue_outside_and_moves_it_out():
    maps = healthy()
    centre = (100.0, 100.0)
    y, x = (torch.arange(256) - 100.0)[:, None], (torch.arange(256) - 100.0)[None]
    disc = (y - 30) ** 2 + x**2 < 15**2
    marked = tissue_ops.fill(maps, disc, {}, "marked")
    grown = tissue_ops.displace(marked, centre, 600.0)
    got = li.tissue_mask(grown, "marked")
    assert float(got.sum()) == pytest.approx(float(disc.sum()), rel=0.03)

    def mean_r(mask):
        return float((y**2 + x**2).sqrt()[mask].mean()) * 224 / 256

    r = mean_r(disc)
    assert mean_r(got) - r == pytest.approx(math.sqrt(r**2 + 600 / math.pi) - r, abs=0.5)
    skull = li.tissue_mask(maps, "bone", "fat", "background")
    assert torch.equal(grown.t1_ms[skull], maps.t1_ms[skull])


def test_an_infarct_falls_pseudonormalises_and_cavitates():
    maps = healthy()
    zero, day, ten, late = pc.course(maps, [0, 1, 10, 180], kind="stroke", seed=5)
    core = zero.lesion > 0.99
    host = maps.adc[core]
    assert core.sum() > 150 and torch.allclose(zero.adc, maps.adc) and maps.lesion.sum() == 0
    assert float((day.adc[core] / host).median()) == pytest.approx(0.58, rel=0.01)
    assert float((ten.adc[core] / host).median()) == pytest.approx(1.0, rel=0.01)
    assert float((ten.t2_ms[core] / maps.t2_ms[core]).median()) == pytest.approx(1.55, rel=0.01)
    cavity = li.tissue_mask(late, "csf") & core
    assert float(cavity.sum() / (zero.lesion >= 0.5).sum()) == pytest.approx(0.3, abs=0.05)
    assert float(late.t1_ms[cavity].median()) == pytest.approx(
        table_value("csf", "t1", 3.0), rel=0.1
    )


def test_ms_lesions_appear_enhance_and_shrink():
    maps = healthy()
    start, early, late = pc.course(maps, [0, 20, 500], kind="multiple_sclerosis", seed=2)
    assert start.lesion.sum() == 0 and torch.equal(start.t2_ms, maps.t2_ms)
    enhancing = li.tissue_mask(early, "ms_enhancing")
    assert enhancing.sum() > 0 and li.tissue_mask(late, "ms_lesion").sum() > 0
    first = late.record["course"]["lesions"][0]
    peak = pc.course(maps, [28], kind="multiple_sclerosis", seed=2)[0]
    top = peak.record["course"]["lesions"][0]["radius_mm"]
    assert not first["enhancing"] and first["radius_mm"] == pytest.approx(0.6 * top, rel=0.01)


@pytest.mark.parametrize("kind", ["tumour", "stroke"])
def test_a_lesion_the_maps_hold_is_where_the_course_starts(kind):
    maps = healthy()
    mask = li.irregular_mask(maps, site_of(maps), 12.0, seed=1)
    held = li.insert_lesion(maps, mask, kind="tumour_rim", edge_mm=0)
    out = pc.course(held, [0], kind=kind, seed=0)[0]
    assert float(((out.lesion >= 0.5) & mask).sum() / mask.sum()) > 0.9


def test_courses_are_seeded_simulated_and_refuse_by_name():
    maps = healthy()
    a, b, c = (pc.course(maps, [90], kind="tumour", seed=s)[0] for s in (1, 1, 2))
    assert torch.equal(a.t2_ms, b.t2_ms) and not torch.equal(a.t2_ms, c.t2_ms)
    assert a.record["course"]["simulated"] == "SIMULATED" and a.simulated
    with pytest.raises(ValueError, match="unknown kind 'abscess'"):
        pc.course(maps, [1], kind="abscess", seed=0)
    with pytest.raises(ValueError, match="unknown treatment 'protons'"):
        pc.course(maps, [1], kind="tumour", treatment="protons", seed=0)
    with pytest.raises(ValueError, match="takes no treatment"):
        pc.course(maps, [1], kind="stroke", treatment="surgery", seed=0)
    with pytest.raises(ValueError, match="ascending"):
        pc.course(maps, [2, 1], kind="tumour", seed=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("kind", sorted(pc.KINDS))
def test_cuda_matches_the_cpu(kind):
    a = pc.course(healthy(), [40], kind=kind, seed=7)[0]
    b = pc.course(healthy("cuda"), [40], kind=kind, seed=7)[0]
    assert b.t2_ms.is_cuda
    torch.testing.assert_close(a.t2_ms, b.t2_ms.cpu(), rtol=1e-3, atol=1e-2)
    assert float((a.labels != b.labels.cpu()).float().mean()) < 1e-3


def test_the_radius_of_a_stroke_is_not_a_draw_of_the_next_patient(monkeypatch):
    radii, shape = [], stroke_course.irregular_mask
    monkeypatch.setattr(
        stroke_course,
        "irregular_mask",
        lambda m, site, r, **kw: radii.append(r) or shape(m, site, r, **kw),
    )
    maps = healthy()
    for seed in range(3):
        pc.course(maps, (1.0,), kind="stroke", seed=seed)
    first = [torch.rand((), generator=torch.Generator().manual_seed(s)).item() for s in range(5)]
    assert len(set(radii)) == 3 and all(10.0 <= r <= 25.0 for r in radii)
    assert not {round(10.0 + 15.0 * u, 4) for u in first} & {round(r, 4) for r in radii}
