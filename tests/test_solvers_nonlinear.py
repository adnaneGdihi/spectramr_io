"""``nlinv`` and ``enlive`` on real M4Raw against the fully sampled reconstruction and BART's
``nlinv``, the batch rules, the refusals and, on CUDA, the host.

BART runs when ``$BART_TOOLBOX_PATH`` names a build. The bilinear model leaves a scale and a phase
of the image free, so images are compared after the best complex factor.
"""

import os
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _solver_problems import fft2c, line_mask, m4raw
from spectramr_io import solvers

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
    full = fft2c(k, inverse=True).abs().square().sum(1).sqrt()[0]
    return k[0] * mask, mask, full


def test_nlinv_on_m4raw_against_full_sampling_and_bart(slice_of):
    k, mask, full = slice_of
    r = solvers.solve("nlinv", k, mask=mask, newton_steps=9)
    image, maps = r.image, r.outputs["maps"]
    zero = fft2c(k, inverse=True).abs().square().sum(0).sqrt()
    ours = magnitude_error(image.reshape(256, 256), full)
    plain = magnitude_error(zero, full)
    print(
        f"nlinv against the fully sampled RSS: {ours:.4f} (zero filled {plain:.4f}), "
        f"data residual {float(r.info['data_residual']):.4f}"
    )
    assert ours < plain
    assert float(r.info["data_residual"]) == pytest.approx(data_residual(r, k, mask), rel=1e-3)
    power = maps.abs().square().sum(-3)
    assert torch.allclose(power, torch.ones_like(power), atol=1e-4)

    root = os.environ.get("BART_TOOLBOX_PATH")
    if not root:
        pytest.skip("BART_TOOLBOX_PATH not set")
    sys.path.append(f"{root}/python")
    from bart import bart

    y = np.ascontiguousarray(k.numpy().transpose(1, 2, 0)[:, :, None, :])
    ref = bart(1, "nlinv -i 9 -S", y)
    assert bart.ERR == 0, bart.stderr
    ref = torch.from_numpy(np.ascontiguousarray(np.squeeze(ref)))
    err = scaled_error(image.reshape(256, 256), ref)
    print(
        f"nlinv against BART nlinv: {err:.4f} (magnitude {magnitude_error(image.reshape(256, 256), ref):.4f}); "
        f"BART against the fully sampled RSS {magnitude_error(ref, full):.4f}"
    )
    assert magnitude_error(ref, full) < plain


def test_enlive_gives_two_image_and_map_sets(slice_of):
    k, mask, full = slice_of
    r = solvers.solve("enlive", k, mask=mask, newton_steps=9)
    image, maps = r.image, r.outputs["maps"]
    assert image.shape == (2, 256, 256) and maps.shape[-4:] == (2, 4, 256, 256)
    combined = image.abs().square().sum(0).sqrt()
    zero = fft2c(k, inverse=True).abs().square().sum(0).sqrt()
    ours = magnitude_error(combined, full)
    second = float(image[1].norm() / image[0].norm())
    print(f"enlive against the fully sampled RSS: {ours:.4f}; second set / first {second:.4f}")
    assert ours < magnitude_error(zero, full)
    assert float(r.info["data_residual"]) == pytest.approx(data_residual(r, k, mask), rel=1e-3)


@pytest.mark.parametrize("name", METHODS)
def test_an_item_without_data_is_not_a_success(name, slice_of):
    k, mask, _ = slice_of
    crop = k[:, 96:160, 96:160].contiguous()
    r = solvers.solve(name, torch.stack([crop, crop * 0]), mask=mask[..., 96:160])
    assert r.status() == ["max_iter", "breakdown"]
    assert torch.isfinite(r.image).all() and not r.image[1].any()


@pytest.mark.parametrize("name", METHODS)
def test_a_batch_item_equals_it_alone(name, slice_of):
    k, mask, _ = slice_of
    crop = k[:, 96:160, 96:160].contiguous()
    both = torch.stack([crop, crop.flip(-1)])
    sub = mask[..., 96:160]
    together = solvers.solve(name, both, mask=sub).image
    for i in range(2):
        alone = solvers.solve(name, both[i], mask=sub).image
        assert scaled_error(together[i], alone) < 1e-6


def test_refusals(slice_of):
    k, mask, _ = slice_of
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
    k, mask, _ = slice_of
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
