"""``nlinv`` and ``enlive`` on real M4Raw against the fully sampled reconstruction, with BART's
stored ``nlinv`` beside it, the batch rules, the refusals and, on CUDA, the host.

The bilinear model leaves a scale and a phase of the image free, so images are compared after the
best factor.
"""

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, line_mask, m4raw
from spectramr_io import solvers

GOLDENS = Path(
    os.environ.get("SPECTRAMR_SOLVER_GOLDENS", Path(__file__).parent / "goldens" / "solvers")
)
METHODS = ["nlinv", "enlive"]


def scaled_error(x, ref):
    x, ref = (t.to(torch.complex128).flatten() for t in (x, ref))
    a = torch.vdot(x, ref) / torch.vdot(x, x)
    return float((a * x - ref).norm() / ref.norm())


def data_residual(r, k, mask):
    """``||M F(sum_m c_m rho_m) - y|| / ||y||`` in complex128, from the outputs alone."""
    image, maps = r.image, r.outputs["maps"]
    image = image.reshape(-1, 1, *image.shape[-2:]).to(torch.complex128)
    maps = maps.reshape(image.shape[0], -1, *maps.shape[-2:]).to(torch.complex128)
    x = (maps * image).sum(0)
    f = torch.fft.fft2(torch.fft.ifftshift(x, dim=(-2, -1)), norm="ortho")
    diff = mask * (torch.fft.fftshift(f, dim=(-2, -1)) - k)
    return float(diff.norm() / (mask * k).norm())


def magnitude_error(x, ref):
    return scaled_error(x.abs(), ref.abs())


@pytest.fixture(scope="module")
def slice_of():
    k, _ = m4raw()
    mask = line_mask(256, 2, 24)
    return k[0] * mask, mask


@pytest.fixture(scope="module")
def golden():
    """An M4Raw slice at R = 2 with 24 centre lines, and BART's ``nlinv -i 8 -S`` of it."""
    if not (GOLDENS / "inputs.npz").exists():
        pytest.skip(f"no solver goldens at {GOLDENS}")
    d, out = np.load(GOLDENS / "inputs.npz"), np.load(GOLDENS / "bart_outputs.npz")
    k = torch.from_numpy(d["kspace"].copy()).to(torch.complex64)
    mask = torch.from_numpy(d["mask_grappa_r2"].copy()).float()
    full = fft2c(k, inverse=True).abs().square().sum(0).sqrt()
    zero = fft2c(k * mask, inverse=True).abs().square().sum(0).sqrt()
    return k * mask, mask, full, magnitude_error(zero, full), torch.from_numpy(out["nlinv_grappa_r2"])


def combined(image):
    return image.abs().square().sum(0).sqrt() if image.dim() == 3 else image.abs()


@pytest.mark.parametrize("name", METHODS)
def test_it_beats_zero_filling_on_the_golden_slice(golden, name):
    k, mask, full, zero, bart = golden
    r = solvers.solve(name, k, mask=mask, newton_steps=11)
    err = magnitude_error(combined(r.image), full)
    print(
        f"{name}, 11 steps: {err:.4f} against the full RSS (zero filled {zero:.4f}, BART 8 steps "
        f"{magnitude_error(bart, full):.4f}), data residual {float(r.info['data_residual']):.4f}"
    )
    assert err < zero
    assert float(r.info["data_residual"]) == pytest.approx(data_residual(r, k, mask), rel=1e-3)
    maps = r.outputs["maps"]
    power = maps.abs().square().sum(-3)
    torch.testing.assert_close(power, torch.ones_like(power), atol=1e-4, rtol=0)


# SPEC 5.3 pulls towards (rho, coils) = (1, 0), BART towards 0: a torch model of the iteration gives
# BART's image with the second and this solver's with the first, so this one is about a step behind.
@pytest.mark.xfail(strict=True, reason="at SPEC's default of 8 steps: 0.135, zero filled 0.114")
def test_nlinv_at_the_default_beats_zero_filling(golden):
    k, mask, full, zero, _ = golden
    assert magnitude_error(solvers.solve("nlinv", k, mask=mask).image, full) < zero


def test_enlive_has_two_image_and_map_sets(golden):
    k, mask, *_ = golden
    r = solvers.solve("enlive", k, mask=mask)
    h, w = mask.shape
    assert r.image.shape == (2, h, w) and r.outputs["maps"].shape == (2, k.shape[0], h, w)


@pytest.mark.parametrize("name", METHODS)
def test_an_item_without_data_is_not_a_success(name, slice_of):
    k, mask = slice_of
    crop = k[:, 96:160, 96:160].contiguous()
    r = solvers.solve(name, torch.stack([crop, crop * 0]), mask=mask[..., 96:160])
    assert r.status() == ["max_iter", "no_signal"]
    assert torch.isfinite(r.image).all() and not r.image[1].any()


@pytest.mark.parametrize("name", METHODS)
def test_a_batch_item_equals_it_alone(name, slice_of):
    k, mask = slice_of
    crop = k[:, 96:160, 96:160].contiguous()
    both = torch.stack([crop, crop.flip(-1)])
    sub = mask[..., 96:160]
    together = solvers.solve(name, both, mask=sub).image
    for i in range(2):
        alone = solvers.solve(name, both[i], mask=sub).image
        assert scaled_error(together[i], alone) < 1e-6


def test_refusals(slice_of):
    k, mask = slice_of
    with pytest.raises(ValueError, match="nlinv: estimates|does not read maps|maps"):
        solvers.solve("nlinv", k, mask=mask, maps=torch.ones_like(k))
    with pytest.raises(ValueError, match="requires mask"):
        solvers.solve("nlinv", k)
    with pytest.raises(ValueError, match="newton_steps must be"):
        solvers.solve("nlinv", k, mask=mask, newton_steps=0)
    with pytest.raises(ValueError, match="map_sets"):
        solvers.solve("nlinv", k, mask=mask, map_sets_=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", METHODS)
def test_cuda_matches_the_host(name, slice_of):
    k, mask = slice_of
    for lead in ((), (2,)):
        data = k.expand(*lead, *k.shape).contiguous()
        host = solvers.solve(name, data, mask=mask)
        dev = solvers.solve(name, data.cuda(), mask=mask.cuda())
        err = scaled_error(dev.image.cpu(), host.image)
        print(f"{name} {lead}: CUDA against the host {err:.2e}")
        assert err < 5e-3
        assert dev.status() == host.status()
        for key in ("iterations", "data_residual"):
            torch.testing.assert_close(dev.info[key].cpu(), host.info[key], rtol=1e-2, atol=1e-6)
