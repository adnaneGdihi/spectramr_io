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
from _solver_problems import bart_run, fft2c, line_mask, m4raw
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


def phase_error(x, ref):
    """``||p x - ref|| / ||ref||`` with ``p`` the one global phase that minimises it."""
    x, ref = (torch.as_tensor(t).to(torch.complex128).flatten() for t in (x, ref))
    p = torch.vdot(x, ref)
    return float((p / p.abs() * x - ref).norm() / ref.norm())


#: Both reconstructions are float32; a P100 and a host measure below 5e-6 against BART.
TO_BART = 1e-5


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
    bart = torch.from_numpy(out["nlinv_grappa_r2"].copy())
    return k * mask, mask, full, magnitude_error(zero, full), bart


def combined(image):
    return image.abs().square().sum(0).sqrt() if image.dim() == 3 else image.abs()


@pytest.mark.parametrize("name", METHODS)
def test_it_beats_zero_filling_on_the_golden_slice(golden, name):
    k, mask, full, zero, bart = golden
    r = solvers.solve(name, k, mask=mask)
    err = magnitude_error(combined(r.image), full)
    print(
        f"{name}: {err:.4f} against the full RSS (zero filled {zero:.4f}, BART nlinv "
        f"{magnitude_error(bart, full):.4f}), data residual {float(r.info['data_residual']):.4f}"
    )
    assert float(r.info["data_residual"]) == pytest.approx(data_residual(r, k, mask), rel=1e-3)
    power = r.outputs["maps"].abs().square().sum(-3)
    torch.testing.assert_close(power, torch.ones_like(power), atol=1e-4, rtol=0)
    assert err < zero


def test_nlinv_is_bart_nlinv_on_the_golden_slice(golden):
    k, mask, *_, bart = golden
    image = solvers.solve("nlinv", k, mask=mask).image
    whole, magnitude = phase_error(image, bart), phase_error(image.abs(), bart.abs())
    print(f"nlinv against bart nlinv -i 8 -S: complex {whole:.3e}, magnitude {magnitude:.3e}")
    assert whole < TO_BART and magnitude < TO_BART


def test_enlive_is_bart_nlinv_with_two_maps(golden):
    """At 8 steps BART's second set is empty, as ours: both sets start at rho = 1 with no coils, so
    their first updates are equal and Gram-Schmidt removes the second. It grows from rounding only,
    so no later step is compared."""
    k, mask, *_ = golden
    data = k.numpy().transpose(1, 2, 0)[:, :, None, :]
    sets = np.squeeze(bart_run(1, "nlinv -i 8 -m 2 -S -U", data))
    combined_bart = np.squeeze(bart_run(1, "nlinv -i 8 -m 2 -S", data))
    image = solvers.solve("enlive", k, mask=mask).image
    first = phase_error(image[0], np.ascontiguousarray(sets[..., 0]))
    rss = phase_error(combined(image), np.ascontiguousarray(np.abs(combined_bart)))
    second = [float(np.linalg.norm(sets[..., 1]) / np.linalg.norm(sets[..., 0]))]
    second.append(float(image[1].norm() / image[0].norm()))
    print(
        f"enlive against bart nlinv -m 2: set 1 complex {first:.3e}, combined magnitude {rss:.3e}, "
        f"set 2 over set 1: BART {second[0]:.1e}, ours {second[1]:.1e}"
    )
    assert first < TO_BART and rss < TO_BART
    assert max(second) < 1e-6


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
    for data in (k, torch.stack([k, (0.3 - 0.8j) * k.flip(-1)])):
        lead = data.shape[:-3]
        host = solvers.solve(name, data, mask=mask)
        dev = solvers.solve(name, data.cuda(), mask=mask.cuda())
        err = scaled_error(dev.image.cpu(), host.image)
        print(f"{name} {lead}: CUDA against the host {err:.2e}")
        assert err < 5e-3
        assert dev.status() == host.status()
        for key in ("iterations", "data_residual"):
            torch.testing.assert_close(dev.info[key].cpu(), host.info[key], rtol=1e-2, atol=1e-6)
