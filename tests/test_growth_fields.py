"""Coefficient fields of the growth PDE: the constant case, a closed form, bounds and refusals."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from spectramr_io.measured_maps import measured_brain
from spectramr_io.tumour_growth import GrowthFields, GrowthParams, grow_tumour

N = 64


def brain(device="cpu"):
    ones = torch.ones(N, N, device=device)
    t1 = ones * 800.0
    t1[:, 48:] = 4000.0  # CSF
    return measured_brain(
        t1_ms=t1,
        t2_ms=ones * 70.0,
        pd=ones * 0.7,
        brain=torch.ones(N, N, dtype=torch.bool, device=device),
        field_t=3.0,
        fov_mm=(128.0, 128.0),
        slice_mm=5.0,
    )


def fields(rate=0.012, rate_u=0.0, scale=1.0, device="cpu"):
    ones = torch.ones(N, N, device=device)
    return GrowthFields(ones * scale, ones * rate, ones * rate_u)


def test_constant_fields_are_the_constant_rate():
    days = (90.0, 230.0)  # not a whole number of steps, where a float32 rate adds one
    plain = grow_tumour(brain(), (32, 24), days)
    given = grow_tumour(brain(), (32, 24), days, fields=fields())
    for a, b in zip(plain, given, strict=True):
        assert torch.allclose(a, b, atol=1e-6)


def test_uniform_density_follows_the_rate_that_depends_on_u():
    maps = brain()
    start = torch.full((N, N), 0.2)
    (u,) = grow_tumour(maps, (0, 0), (60.0,), initial=start, fields=fields(0.02, 0.03))

    def slope(v):
        return (0.02 + 0.03 * v) * v * (1 - v)

    v, h = 0.2, 0.01
    for _ in range(6000):
        a = slope(v)
        b = slope(v + h * a / 2)
        c = slope(v + h * b / 2)
        v += h * (a + 2 * b + 2 * c + slope(v + h * c)) / 6
    # The centre is far from the CSF wall, so it sees no flux.
    assert float(u[32, 16]) == pytest.approx(v, abs=1.5e-2)  # first-order steps of about 3 days


def test_densities_stay_in_range_and_no_cell_enters_a_wall():
    gen = torch.Generator().manual_seed(0)
    wild = GrowthFields(
        torch.exp(2 * torch.randn(N, N, generator=gen)),
        0.2 * torch.randn(N, N, generator=gen),
        0.2 * torch.randn(N, N, generator=gen),
    )
    (u,) = grow_tumour(brain(), (32, 24), (80.0,), fields=wild)
    assert float(u.min()) >= 0 and float(u.max()) <= 1
    assert float(u[:, 48:].abs().max()) == 0
    (none,) = grow_tumour(brain(), (0, 0), (80.0,), initial=torch.zeros(N, N), fields=wild)
    assert float(none.abs().max()) == 0


def test_faster_diffusion_reaches_further():
    reach = [
        float((grow_tumour(brain(), (32, 16), (500.0,), fields=fields(scale=s))[0] > 0.16).sum())
        for s in (0.5, 2.0)
    ]
    assert reach[1] > 1.5 * reach[0] > 0


@pytest.mark.parametrize(
    "bad, message",
    [
        ({"scale": 0.0}, "positive"),
        ({"rate": math.nan}, "finite"),
    ],
)
def test_bad_fields_are_refused(bad, message):
    with pytest.raises(ValueError, match=message):
        grow_tumour(brain(), (32, 24), (10.0,), fields=fields(**bad))


def test_fields_refuse_treatment_and_another_grid():
    with pytest.raises(ValueError, match="do not combine"):
        grow_tumour(brain(), (32, 24), (10.0,), rates=((0, 5, 0.1),), fields=fields())
    ones = torch.ones(N // 2, N // 2)
    with pytest.raises(ValueError, match="not on the maps"):
        grow_tumour(brain(), (32, 24), (10.0,), fields=GrowthFields(ones, ones, ones))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_fields_match_the_cpu():
    args = {"rate": 0.02, "rate_u": 0.01, "scale": 1.5}
    (cpu,) = grow_tumour(brain(), (32, 24), (90.0,), GrowthParams(), fields=fields(**args))
    (gpu,) = grow_tumour(brain("cuda"), (32, 24), (90.0,), fields=fields(device="cuda", **args))
    assert torch.allclose(cpu, gpu.cpu(), atol=1e-5)
