"""Tensors against the scalar ADC, uptake against numerical integration of the model."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from _patient import render

torch = pytest.importorskip("torch")

from spectramr_io import lesion_insert as li
from spectramr_io import patient_twin as pt
from spectramr_io import tissue_micro as tm


def brain(pathology="healthy", device="cpu", **kw):
    return render(pt.PatientSpec("brain", pathology, 3, **kw), device=device)


def linear(*direction, b=1000.0):
    v = torch.tensor(direction, dtype=torch.float32)
    v = v / v.norm()
    return b * torch.outer(v, v)


def test_the_average_over_directions_is_the_scalar_adc():
    maps = brain()
    d = tm.diffusion_tensor(maps, seed=1)
    axes = [tm.adc_along(d, linear(*v)) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    torch.testing.assert_close(sum(axes) / 3, maps.adc, rtol=1e-5, atol=1e-9)
    torch.testing.assert_close(tm.adc_along(d, torch.eye(3) * 300), maps.adc, rtol=1e-5, atol=1e-9)


def test_white_matter_is_anisotropic_and_fluid_is_not():
    maps = brain()
    values = torch.linalg.eigvalsh(tm.diffusion_tensor(maps, seed=1).double())
    for name, k in (("white_matter", 0.5), ("csf", 0.0)):
        cells = li.tissue_mask(maps, name)
        ratio = values[cells] / maps.adc[cells][:, None]
        want = torch.tensor([1 - k, 1 - k, 1 + 2 * k], dtype=torch.float64)
        torch.testing.assert_close(ratio.mean(0), want, rtol=1e-4, atol=1e-4)


def test_the_fibre_field_is_smooth_and_seeded():
    maps = brain()
    a, b, c = (tm.diffusion_tensor(maps, seed=s) for s in (1, 1, 2))
    assert torch.equal(a, b) and not torch.equal(a, c)
    unit = a / maps.adc.clamp_min(1e-9)[..., None, None]
    white = li.tissue_mask(maps, "white_matter")
    inside = white[:, 1:] & white[:, :-1]
    step = (unit[:, 1:] - unit[:, :-1]).abs().amax((-1, -2))[inside]
    assert float(step.median()) < 0.1
    assert float(unit[white][:, 0, 0].max() - unit[white][:, 0, 0].min()) > 0.3


def test_adc_along_refusals():
    d = tm.diffusion_tensor(brain(), seed=0)
    with pytest.raises(ValueError, match="positive trace"):
        tm.adc_along(d, torch.zeros(3, 3))
    with pytest.raises(ValueError, match="adc_known is false"):
        tm.diffusion_tensor(replace(brain(), adc_known=False), seed=0)


@pytest.mark.parametrize(("ktrans", "ve", "vp"), [(0.25, 0.3, 0.05), (0.005, 0.2, 0.0)])
def test_tissue_concentration_is_the_convolution(ktrans, ve, vp):
    t = 10.0
    tau = np.linspace(0, t, 200_001)
    cp = 0.1 * (3.99 * np.exp(-0.144 * tau) + 4.78 * np.exp(-0.0111 * tau))
    integral = np.trapezoid(cp * np.exp(-ktrans / ve * (t - tau)), tau)
    got = tm.tissue_concentration(t, 0.1, ktrans, ve, vp)
    assert got == pytest.approx(vp * cp[-1] + ktrans * integral, rel=1e-6)


def test_uptake_shortens_t1_and_t2_of_leaky_tissue_only():
    maps = brain("tumour")
    out = tm.uptake(maps, 5.0, 0.1)
    rim = li.tissue_mask(maps, "tumour_rim")
    conc = tm.tissue_concentration(5.0, 0.1, *tm.PERMEABILITY["tumour_rim"])
    for before, after, r in ((maps.t1_ms, out.t1_ms, 3.5), (maps.t2_ms, out.t2_ms, 4.9)):
        rate = 1000 / after[rim] - 1000 / before[rim]
        torch.testing.assert_close(rate, torch.full_like(rate, r * conc), rtol=1e-3, atol=1e-4)
    csf = li.tissue_mask(maps, "csf")
    assert torch.equal(out.t1_ms[csf], maps.t1_ms[csf])
    assert torch.equal(tm.uptake(maps, 5.0, 0.0).t1_ms, maps.t1_ms)
    assert out.record["uptake"]["simulated"] == "SIMULATED"
    with pytest.raises(ValueError, match="already hold contrast"):
        tm.uptake(out, 1.0)
    with pytest.raises(ValueError, match="already hold contrast"):
        tm.uptake(brain("tumour", contrast_agent=True), 1.0)
    with pytest.raises(ValueError, match="negative"):
        tm.uptake(maps, -1.0)


def test_relaxivity_follows_the_field():
    assert tm.relaxivity(1.5) == pytest.approx((3.6, 4.3)) and tm.relaxivity(0.064) == (4.3, 5.5)
    assert tm.relaxivity(7.0) == (3.3, 5.0)
    mid = tm.relaxivity(math.sqrt(1.5 * 3.0))
    assert mid == pytest.approx((3.55, 4.6))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_matches_the_cpu():
    a, b = brain("tumour"), brain("tumour", device="cuda")
    da, db = tm.diffusion_tensor(a, 4), tm.diffusion_tensor(b, 4)
    assert db.is_cuda
    torch.testing.assert_close(da, db.cpu(), rtol=1e-4, atol=1e-8)
    torch.testing.assert_close(
        tm.uptake(a, 3.0).t1_ms, tm.uptake(b, 3.0).t1_ms.cpu(), rtol=1e-4, atol=1e-3
    )
