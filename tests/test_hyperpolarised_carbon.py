"""Hyperpolarised pyruvate: its kinetics in closed form, magnetisation that does not come back, and the rate that a scan gives."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from spectramr_io import hyperpolarised_carbon as hc
from spectramr_io import patient_twin as pt
from spectramr_io.nuclei import CARBON
from spectramr_io.scanner_twin import ScannerCondition
from test_spectroscopy import DEVICES, uniform

SCANNER = ScannerCondition(3.0, 4, coil_seed=1)


def brain(device="cpu"):
    spec = pt.PatientSpec("brain", "tumour", 1, tissue_cv=0.0)
    maps = pt.render_patient(spec, matrix=32, fov_mm=224.0, field_t=3.0, device=device)
    return replace(maps, slice_mm=15.0)


def pooled(series):
    """The true rate of each voxel, weighted by the pyruvate in it."""
    pool = lambda t: torch.nn.functional.avg_pool2d(t[None, None], 4)[0, 0]  # noqa: E731
    weight = series.magnetisation[0].sum(0)
    return pool(series.kpl * weight) / pool(weight).clamp_min(1e-12), pool(weight)


def test_the_kinetics_against_the_closed_form():
    """Without excitations and delivery ends: two exponentials after a short bolus."""
    bolus = hc.Bolus(peak_mm_s=1.0, arrival_s=0.0, peak_s=0.01, shape=2.0, polarisation=1.0)
    p = hc.CarbonProtocol(frames=5, interval_s=5.0, start_s=1.0, flip_deg=(1e-6, 1e-6, 1e-6))
    got = np.zeros((3, p.frames))
    for i, step in enumerate(hc._intervals(p, bolus, np.array([[0.03], [0.005], [1.0]]), 3000)):
        got[:, i] = np.dot(step[:, :3, 0], got[:, i - 1] if i else np.zeros(3)) + step[:, 3, 0]
    loss, r = 1 / 30 + 0.035, 1 / 25
    for i in range(1, 5):
        t = 5.0 * i
        assert float(got[0, i] / got[0, 0]) == pytest.approx(math.exp(-loss * t), rel=1e-4)
        want = got[1, 0] * math.exp(-r * t)
        want += 0.03 * got[0, 0] * (math.exp(-r * t) - math.exp(-loss * t)) / (loss - r)
        assert float(got[1, i]) == pytest.approx(float(want), rel=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_every_excitation_uses_some_up(device):
    """No conversion, no relaxation: the frames fall by the cosine of the flip that B1 leaves."""
    maps = uniform("white_matter", device)
    p = hc.CarbonProtocol(frames=4, start_s=5.0, interval_s=1.0, t1_s=(1e9, 1e9, 1e9), flip_deg=(30.0, 30.0, 30.0))  # fmt: skip
    bolus = hc.Bolus(arrival_s=0.0, peak_s=0.05)
    rates = {"white_matter": hc.Rates(0.0, 0.0, 1.0)}
    out = hc.acquire_carbon(maps, replace(SCANNER, b1_scale=0.8), p, noise_seed=None, bolus=bolus, rates=rates, steps=300)  # fmt: skip
    size = out.kspace[0].abs().amax((1, 2, 3))
    want = math.cos(math.radians(24.0))
    torch.testing.assert_close(size[1:] / size[:-1], torch.full_like(size[1:], want), rtol=1e-3, atol=0)  # fmt: skip
    assert not out.kspace[1:].any()


def test_the_signal_is_the_polarisation_over_that_of_water():
    maps = uniform()
    p = hc.CarbonProtocol(frames=3, te_ms=30.0, flip_deg=(90.0, 30.0, 30.0))
    out = hc.acquire_carbon(maps, ScannerCondition(3.0, 1, coil_seed=None), p, noise_seed=None)
    # The transform is orthonormal: unit density gives 16 at the centre of 16 x 16.
    k0 = out.kspace[0, 0, 0].abs().max() / 16
    thermal = 6.62607e-34 * CARBON.gamma_mhz_t * 3e6 / (2 * 1.380649e-23 * 310.15)
    want = float(out.magnetisation[0, 0, 32, 32]) / 110_000 / thermal * CARBON.ratio
    assert float(k0) == pytest.approx(want * math.exp(-30 / 300), rel=0.02)


@pytest.mark.parametrize("device", DEVICES)
def test_the_rate_comes_back(device):
    p = hc.CarbonProtocol()
    clean = hc.acquire_carbon(brain(device), SCANNER, p, noise_seed=None)
    truth, weight = pooled(clean)
    there = weight > 0.2 * weight.max()
    error = (hc.fit_kpl(clean) / truth - 1)[there]
    assert float(error.median().abs()) < 0.03
    assert float(error.abs().quantile(0.9)) < 0.25
    noisy = hc.acquire_carbon(brain(device), SCANNER, p, noise_seed=2)
    assert float((hc.fit_kpl(noisy) / truth - 1)[there].median().abs()) < 0.1
    again = hc.acquire_carbon(brain(device), SCANNER, p, noise_seed=2)
    assert torch.equal(again.kspace, noisy.kspace)
    assert clean.record["rates"]["tumour_rim"]["status"] == "source"


def test_refusals():
    body = pt.render_patient(pt.PatientSpec("abdomen", "healthy", 1), matrix=32, fov_mm=380.0, field_t=3.0)  # fmt: skip
    for make, match in (
        (lambda: hc.acquire_carbon(body, SCANNER, hc.CarbonProtocol(), noise_seed=None), "no rates are held for .*liver"),
        (lambda: hc.acquire_carbon(brain(), SCANNER, hc.CarbonProtocol(), noise_seed=None, rates={"cheese": hc.Rates(0, 0, 0)}), "no tissue"),
        (lambda: hc.CarbonProtocol(frames=2), "3 frames"),
        (lambda: hc.CarbonProtocol(flip_deg=(0.0, 1.0, 1.0)), "flips are in"),
        (lambda: hc.Bolus(polarisation=2.0), "polarisation"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            make()


def test_a_voxel_without_signal_leaves_the_others():
    p = hc.CarbonProtocol()
    ny, nx = p.matrix
    image = torch.zeros((3, p.frames, 1, ny, nx), dtype=torch.complex64)
    image[:, :, 0, ny // 2, nx // 2] = 1.0
    k = torch.fft.fftshift(torch.fft.fft2(torch.fft.ifftshift(image, dim=(-2, -1))), dim=(-2, -1))
    # The transform of one point is flat, so that its inverse is exactly zero elsewhere.
    series = hc.CarbonSeries(k, None, None, p)
    rate = hc.fit_kpl(series)
    assert bool(rate[ny // 2, nx // 2].isfinite()) and int(rate.isfinite().sum()) == 1
