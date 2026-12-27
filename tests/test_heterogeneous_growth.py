"""Heterogeneous tumour growth: the constant case, one patient at two grids, levels, satellites."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
ndimage = pytest.importorskip("scipy.ndimage")

from spectramr_io.growth_grid import sample_maps
from spectramr_io.growth_step import Step, advance
from spectramr_io.heterogeneous_growth import (
    REDRAWS,
    HeterogeneousGrowth,
    first_visible,
    grow_heterogeneous,
    tissue_density,
)
from spectramr_io.measured_maps import measured_brain
from spectramr_io.patient_course import course
from spectramr_io.tumour_growth import DENSITY_KNOTS, grow_tumour

N = 64


def brain(n=N, device="cpu"):
    ones = torch.ones(n, n, device=device)
    return measured_brain(
        t1_ms=ones * 800.0,
        t2_ms=ones * 70.0,
        pd=ones * 0.7,
        brain=torch.ones(n, n, dtype=torch.bool, device=device),
        field_t=3.0,
        fov_mm=(128.0, 128.0),
        slice_mm=5.0,
    )


def test_without_spread_it_is_the_fisher_kpp_tumour():
    flat = HeterogeneousGrowth(sigma_d=0.0, sigma_r=0.0, satellites=0.0)
    (want,) = grow_tumour(brain(), (32, 32), (230.0,))
    (got,) = grow_heterogeneous(brain(), (32, 32), (230.0,), growth=flat, seed=3)
    assert torch.allclose(got, want, atol=1e-5)
    (spread,) = grow_heterogeneous(brain(), (32, 32), (230.0,), seed=3)
    assert float((spread - want).abs().max()) > 0.1


def test_one_seed_is_one_tumour_on_both_grids_and_another_seed_is_not():
    def lesion(n, seed):
        maps = brain(128)
        maps = sample_maps(maps, (n, n), oversample=1) if n != 128 else maps
        site = (n // 2, n // 2)
        (u,) = grow_heterogeneous(maps, site, (400.0,), seed=seed)
        return torch.nn.functional.avg_pool2d(u[None], n // 64)[0] > 0.16

    def dice(a, b):
        return float(2 * (a & b).sum() / (a.sum() + b.sum()))

    assert dice(lesion(128, 5), lesion(64, 5)) > 0.93
    assert dice(lesion(128, 5), lesion(128, 6)) < 0.85


def test_levels_move_onto_the_knots_and_back():
    growth = HeterogeneousGrowth()
    at = torch.tensor([0.0, 0.16, growth.rim, growth.core, 1.0])
    want = torch.tensor([*DENSITY_KNOTS, 1.0])
    assert torch.allclose(tissue_density(at, growth), want, atol=1e-6)
    u = torch.linspace(0, 1, 101)
    back = tissue_density(tissue_density(u, growth), growth, inverse=True)
    assert torch.allclose(back, u, atol=1e-5)


def test_satellites_add_pieces():
    def pieces(satellites):
        growth = HeterogeneousGrowth(
            sigma_d=0.0,
            sigma_r=0.0,
            satellites=satellites,
            satellite_mm=30.0,
            satellite_amplitude=1.0,
        )
        return sum(
            ndimage.label(
                grow_heterogeneous(brain(), (32, 32), (150.0,), growth=growth, seed=s)[0].numpy()
                > 0.16
            )[1]
            for s in range(8)
        )

    assert pieces(0.0) == 8 and pieces(3.0) > 14


def test_the_course_grows_it_with_treatment_and_only_a_tumour():
    growth = HeterogeneousGrowth()
    args = {"kind": "tumour", "seed": 9, "treatment": "chemotherapy"}
    plain = course(brain(), (200.0, 400.0), **args)
    given = course(brain(), (200.0, 400.0), growth=growth, **args)
    again = course(brain(), (200.0, 400.0), growth=growth, **args)
    assert torch.equal(given[1].t2_ms, again[1].t2_ms)
    assert not torch.equal(given[1].lesion, plain[1].lesion)
    assert given[1].record["course"]["growth"]["rim"] == growth.rim
    with pytest.raises(ValueError, match="takes no growth"):
        course(brain(), (1.0,), kind="stroke", seed=1, growth=growth)


def _planted(maps, day, visible):
    """The first seed whose first draw stays below ``visible`` and a later draw does not."""
    growth = HeterogeneousGrowth(satellites=0.0)
    for seed in range(100):

        def grow(draw, seed=seed):
            return grow_heterogeneous(maps, (32, 32), (day,), growth=growth, seed=seed, draw=draw)

        if float(tissue_density(grow(0)[0], growth).max()) < visible:
            return seed, grow, growth
    raise AssertionError("no seed is invisible at its first draw")


def test_an_invisible_tumour_is_redrawn_and_a_visible_one_is_not():
    _, grow, growth = _planted(brain(), 200.0, 0.35)
    densities, draw = first_visible(grow, growth, 0.35)
    assert 0 < draw <= REDRAWS and float(tissue_density(densities[0], growth).max()) >= 0.35
    assert float(tissue_density(grow(0)[0], growth).max()) < 0.35
    assert first_visible(grow, growth, 1e-3)[1] == 0
    assert first_visible(grow, growth, 2.0, start=3)[1] == 3 + REDRAWS  # never visible


def test_the_course_redraws_a_tumour_that_no_visit_would_show():
    growth = HeterogeneousGrowth(satellites=0.0)
    drawn = []
    for seed in range(60):
        (now,) = course(brain(), (60.0,), kind="tumour", seed=seed, growth=growth)
        drawn.append(now.record["course"]["redraws"])
        assert now.lesion.any() or drawn[-1] == REDRAWS
    assert max(drawn) > 0 and min(drawn) == 0


@pytest.mark.parametrize("bad", [{"rim": 0.1}, {"length_d": 0.0}, {"satellite_amplitude": 1.5}])
def test_numbers_out_of_range_are_refused(bad):
    with pytest.raises(ValueError, match="out of range"):
        HeterogeneousGrowth(**bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_matches_the_cpu():
    growth = HeterogeneousGrowth(satellites=2.0, sigma_fine=0.5)
    (cpu,) = grow_heterogeneous(brain(), (32, 32), (200.0,), growth=growth, seed=4)
    (gpu,) = grow_heterogeneous(brain(device="cuda"), (32, 32), (200.0,), growth=growth, seed=4)
    assert gpu.device.type == "cuda" and torch.allclose(cpu, gpu.cpu(), atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("kill, rate_u", [(False, 0.0), (False, 0.01), (True, 0.0)])
def test_the_field_kernel_matches_the_torch_steps(kill, rate_u):
    gen = torch.Generator().manual_seed(1)
    u = torch.rand(3, 16, 20, generator=gen)
    faces = (torch.rand(3, 15, 20), torch.rand(3, 16, 19), torch.rand(2, 16, 20))
    rate = 0.02 * torch.rand(3, 16, 20, generator=gen)
    fields = {
        "rho": rate,
        "rho_u": torch.full_like(rate, rate_u) if rate_u else None,
        "gain": torch.exp(rate - 0.05) if kill else 0.0,
        "crowding": rate / 2 if kill else 0.0,
    }

    def step(device):
        moved = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in fields.items()}
        return Step(20, 0.1, kill=kill, zsteps=2, **moved)

    cpu = advance(u, faces, step("cpu"))
    gpu = advance(u.cuda(), tuple(f.cuda() for f in faces), step("cuda"))
    assert torch.allclose(cpu, gpu.cpu(), rtol=0, atol=1e-6)
