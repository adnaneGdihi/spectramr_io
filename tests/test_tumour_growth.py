"""Measured maps and the growth PDE: known solutions, borders, bounds and refusals."""

from __future__ import annotations

import math
from dataclasses import replace

import pytest

torch = pytest.importorskip("torch")

from spectramr_io.measured_maps import LABELS, measured_brain
from spectramr_io.tumour_growth import GrowthParams, grow_tumour, with_tumour

N = 128


def brain(t1=800.0, **change):
    ones = torch.ones(N, N)
    fields = {"t1_ms": ones * t1, "t2_ms": ones * 70.0, "pd": ones * 0.7} | change
    return measured_brain(
        **fields,
        brain=torch.ones(N, N, dtype=torch.bool),
        field_t=3.0,
        fov_mm=(128.0, 128.0),
        slice_mm=5.0,
    )


def test_t1_sets_the_class_and_the_class_sets_the_adc():
    t1 = torch.full((N, N), 800.0)
    t1[:, 40:80], t1[:, 80:] = 1330.0, 4000.0
    maps = brain(t1_ms=t1)
    assert [LABELS[int(maps.labels[0, x])] for x in (0, 60, 100)] == [
        "white_matter",
        "cortical_grey",
        "csf",
    ]
    assert maps.adc[0, 0] < maps.adc[0, 60] < maps.adc[0, 100]


def test_diffusion_alone_conserves_cells_and_spreads_at_2dt():
    p = GrowthParams(rho=1e-12, d_white=0.5)
    first, last = grow_tumour(brain(), (64, 64), (0.0, 60.0), p)
    assert last.sum() == pytest.approx(float(first.sum()), rel=1e-4)
    x2 = (torch.arange(N) - 64.0)[None] ** 2
    spread = [float((u * x2).sum() / u.sum()) for u in (first, last)]
    assert spread[1] - spread[0] == pytest.approx(2 * 0.5 * 60, rel=1e-3)


def test_the_front_approaches_the_fisher_speed():
    p = GrowthParams(rho=0.05, d_white=0.3)
    early, late = grow_tumour(brain(), (64, 64), (250.0, 350.0), p)
    radius = [math.sqrt(float((u > 0.5).sum()) / math.pi) for u in (early, late)]
    speed = 2 * math.sqrt(0.05 * 0.3)
    # The planar speed is an upper limit: curvature and the Bramson delay slow a round front.
    assert 0.8 * speed < (radius[1] - radius[0]) / 100 < speed


def test_no_cells_cross_csf_and_density_stays_in_range():
    t1 = torch.full((N, N), 800.0)
    t1[:, 70:72] = 4000.0
    u = grow_tumour(brain(t1_ms=t1), (64, 60), (600.0,), GrowthParams(rho=0.05))[0]
    assert (u[:, 70:] == 0).all() and u.min() >= 0 and u.max() <= 1 + 1e-6 and u[64, 60] > 0.99


def test_tissue_follows_density_and_is_untouched_without_cells():
    maps = brain()
    u = torch.zeros(N, N)
    u[0, :4] = torch.tensor([0.1, 0.16, 0.8, 0.95])
    out = with_tumour(maps, u, visible=0.16)
    assert out.t2_ms[0, :4].tolist() == sorted(out.t2_ms[0, :4].tolist())
    assert out.t2_ms[0, 3] == pytest.approx(70 * 6.5, rel=1e-4)
    assert out.lesion[0, :5].tolist() == [0, 1, 1, 1, 0]
    for name in ("t1_ms", "t2_ms", "pd", "adc"):
        assert torch.equal(getattr(out, name)[1:], getattr(maps, name)[1:])


def test_the_thread_count_is_left_as_it_was():
    before = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        grow_tumour(brain(), (64, 64), (5.0,))
        assert torch.get_num_threads() == 3
    finally:
        torch.set_num_threads(before)


def test_refusals():
    maps = brain()
    with pytest.raises(ValueError, match="not in white or grey"):
        grow_tumour(replace(maps, labels=torch.zeros_like(maps.labels)), (64, 64), (1.0,))
    with pytest.raises(ValueError, match="ascending"):
        grow_tumour(maps, (64, 64), (2.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        GrowthParams(rho=0.0)
    with pytest.raises(ValueError, match="not finite"):
        brain(t1_ms=torch.full((N, N), float("nan")))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    maps = brain()
    device = {k: v.cuda() for k, v in vars(maps).items() if isinstance(v, torch.Tensor)}
    a = grow_tumour(maps, (64, 64), (100.0,))[0]
    b = grow_tumour(replace(maps, **device), (64, 64), (100.0,))[0]
    torch.testing.assert_close(a, b.cpu(), rtol=1e-4, atol=1e-6)


def stack_brain(slices=48, cells=48, mm=2.0):
    """A block of white matter."""
    from spectramr_io.tissue_ops import stack

    ones = torch.ones(cells, cells)
    plane = measured_brain(
        t1_ms=ones * 800.0,
        t2_ms=ones * 70.0,
        pd=ones * 0.7,
        brain=ones > 0,
        field_t=3.0,
        fov_mm=(cells * mm, cells * mm),
        slice_mm=mm,
    )
    return stack([plane] * slices, "test")[0]


def test_the_front_of_a_ball_approaches_the_fisher_speed_from_below():
    """A spherical front of Fisher-KPP moves at 2 sqrt(D rho) - 2 D / r."""
    p = GrowthParams(rho=0.05, d_white=0.3)
    early, late = grow_tumour(stack_brain(), (24, 24, 24), (200.0, 260.0), p)
    radius = [(0.75 * float((u > 0.5).sum()) * 8 / math.pi) ** (1 / 3) for u in (early, late)]
    planar = 2 * math.sqrt(0.05 * 0.3)
    curved = planar - 2 * 0.3 / (sum(radius) / 2)
    speed = (radius[1] - radius[0]) / 60
    assert 0.85 * curved < speed < planar, (speed, curved, planar, radius)


def test_no_cells_cross_a_fluid_layer_between_slices():
    block = stack_brain(slices=16, cells=16)
    labels = block.labels.clone()
    labels[9:11] = LABELS.index("csf")
    u = grow_tumour(replace(block, labels=labels), (4, 8, 8), (400.0,), GrowthParams(rho=0.05))[0]
    assert (u[9:] == 0).all() and u[4, 8, 8] > 0.99 and u[8].max() > 0.5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu_on_a_stack():
    maps = stack_brain(slices=16, cells=32)
    device = {k: v.cuda() for k, v in vars(maps).items() if isinstance(v, torch.Tensor)}
    a = grow_tumour(maps, (8, 16, 16), (150.0,))[0]
    b = grow_tumour(replace(maps, **device), (8, 16, 16), (150.0,))[0]
    torch.testing.assert_close(a, b.cpu(), rtol=1e-4, atol=1e-6)
