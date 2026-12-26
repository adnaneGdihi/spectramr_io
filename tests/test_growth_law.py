"""A growth law tabulated over the density: ones are Fisher-KPP, and the kernel matches the torch steps."""

from __future__ import annotations

import pytest
import torch
from spectramr_io.growth_step import Step, advance
from spectramr_io.patient_course import course
from spectramr_io.patient_twin import PatientSpec, render_patient
from spectramr_io.tumour_growth import GrowthLaw, grow_tumour


def brain(n=64, device="cpu"):
    spec = PatientSpec("brain", "healthy", 2)
    return render_patient(spec, matrix=n, fov_mm=192.0, field_t=3.0, oversample=1, device=device)


def law(rate=1.0, diffusion=1.0, n=65, device="cpu"):
    return GrowthLaw(
        torch.full((n,), rate, device=device), torch.full((n,), diffusion, device=device)
    )


def site(maps):
    white = maps.labels == maps.label_names.index("white_matter")
    return tuple(white.nonzero()[len(white.nonzero()) // 2].tolist())


def test_a_law_of_ones_is_fisher_kpp():
    maps = brain()
    at = site(maps)
    (plain,) = grow_tumour(maps, at, (200.0,))
    (tabled,) = grow_tumour(maps, at, (200.0,), law=law())
    assert torch.allclose(plain, tabled, atol=2e-3)


@pytest.mark.parametrize("changed", [{"rate": 2.0}, {"diffusion": 0.2}])
def test_each_table_changes_the_tumour(changed):
    maps = brain()
    at = site(maps)
    (base,) = grow_tumour(maps, at, (200.0,), law=law())
    (other,) = grow_tumour(maps, at, (200.0,), law=law(**changed))
    assert not torch.allclose(base, other, atol=1e-2)


def test_the_course_takes_a_law_and_only_a_tumour_does():
    maps = brain()
    states = course(maps, (0.0, 200.0), kind="tumour", seed=3, law=law(diffusion=0.5))
    assert states[1].record["course"]["growth"] == "a law tabulated over u"
    with pytest.raises(ValueError, match="takes no growth law"):
        course(maps, (0.0, 10.0), kind="stroke", seed=3, law=law())


def test_a_table_that_is_not_one_is_refused():
    maps = brain()
    with pytest.raises(ValueError, match="GrowthLaw"):
        grow_tumour(maps, site(maps), (10.0,), law=law(diffusion=-1.0))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("decay, rate_u", [(1.0, 0.0), (0.97, 0.01)])
def test_the_law_kernel_matches_the_torch_steps(decay, rate_u):
    gen = torch.Generator().manual_seed(1)
    u = torch.rand(3, 16, 20, generator=gen)
    faces = (torch.rand(3, 15, 20), torch.rand(3, 16, 19), torch.rand(2, 16, 20))
    rate = 0.02 * torch.rand(3, 16, 20, generator=gen)
    tables = (3 * torch.rand(65, generator=gen), 2 * torch.rand(65, generator=gen))

    def step(device):
        rho_u = torch.full_like(rate, rate_u).to(device) if rate_u else None
        moved = tuple(t.to(device) for t in tables)
        return Step(20, 0.1, rate.to(device), False, decay, 0.0, 2, rho_u, moved)

    cpu = advance(u, faces, step("cpu"))
    gpu = advance(u.cuda(), tuple(f.cuda() for f in faces), step("cuda"))
    assert torch.allclose(cpu, gpu.cpu(), rtol=0, atol=2e-6)
