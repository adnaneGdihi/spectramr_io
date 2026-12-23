"""``nlinv`` on real M4Raw against the fully sampled reconstruction, with BART's
stored ``nlinv`` beside it, the batch rules, the refusals and, on CUDA, the host.

The bilinear model leaves a scale and a phase of the image free, so images are compared after the
best factor.
"""

import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from _golden import GOLDENS
from _lowrank_problems import fft2c_double
from _solver_problems import fft2c, line_mask, m4raw, rel, synthetic
from spectramr_io import solvers

SOLVER_GOLDENS = Path(os.environ.get("SPECTRAMR_SOLVER_GOLDENS", GOLDENS / "solvers"))
METHODS = ["nlinv", "jsense", "enlive"]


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
    diff = mask * (fft2c_double(x) - k)
    return float(diff.norm() / (mask * k).norm())


def phase_error(x, ref):
    """``||p x - ref|| / ||ref||`` with ``p`` the one global phase that minimises it."""
    x, ref = (torch.as_tensor(t).to(torch.complex128).flatten() for t in (x, ref))
    p = torch.vdot(x, ref)
    return float((p / p.abs() * x - ref).norm() / ref.norm())


#: Both reconstructions are float32; a host measures below 1e-6 against BART at 8 steps.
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
    if not (SOLVER_GOLDENS / "inputs.npz").exists():
        pytest.skip(f"no solver goldens at {SOLVER_GOLDENS}")
    d, out = np.load(SOLVER_GOLDENS / "inputs.npz"), np.load(SOLVER_GOLDENS / "bart_outputs.npz")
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
    if name == "enlive":
        fit = (r.outputs["maps"] * r.image[:, None]).sum(0).abs().square().sum(0).sqrt()
        torch.testing.assert_close(
            r.outputs["coil_rss"], fit, rtol=1e-4, atol=1e-4 * float(fit.max())
        )
        both = magnitude_error(r.outputs["coil_rss"], full)
        print(f"enlive coil_rss: {both:.4f} against the full RSS")
        assert both < zero


def test_nlinv_is_bart_nlinv_on_the_golden_slice(golden):
    k, mask, *_, bart = golden
    image = solvers.solve("nlinv", k, mask=mask).image
    whole, magnitude = phase_error(image, bart), phase_error(image.abs(), bart.abs())
    print(f"nlinv against bart nlinv -i 8 -S: complex {whole:.3e}, magnitude {magnitude:.3e}")
    assert whole < TO_BART and magnitude < TO_BART


@pytest.mark.parametrize(("h", "w"), [(64, 48), (56, 40)])
def test_the_image_does_not_follow_the_rounding(h, w):
    """A global phase changes every rounding and nothing else. Without reorthogonalisation the last
    step's CG (12 to 16 iterations) lost conjugacy in float32 and moved the image by up to 4e-3."""
    k, _ = synthetic(items=3, coils=5, h=h, w=w)
    mask = line_mask(w, 2, 8)
    a = solvers.solve("nlinv", k, mask=mask).image
    b = solvers.solve("nlinv", k * complex(0.6, 0.8), mask=mask).image
    for x, y in zip(a, b, strict=True):
        assert scaled_error(y, x) < 5e-5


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


# The bounds of docs/solvers.md by the number of Gauss-Newton steps.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize(("steps", "bound"), [(8, 5e-5), (11, 1e-4)])
@pytest.mark.parametrize("name", ["nlinv"])
def test_cuda_matches_the_host(name, steps, bound, slice_of):
    k, mask = slice_of
    for data in (k, torch.stack([k, (0.3 - 0.8j) * k.flip(-1)])):
        lead = data.shape[:-3]
        host = solvers.solve(name, data, mask=mask, newton_steps=steps)
        dev = solvers.solve(name, data.cuda(), mask=mask.cuda(), newton_steps=steps)
        err = scaled_error(dev.image.cpu(), host.image)
        print(f"{name} {lead} {steps} steps: CUDA against the host {err:.2e}")
        assert err < bound
        assert dev.status() == host.status()
        for key in ("iterations", "data_residual"):
            torch.testing.assert_close(dev.info[key].cpu(), host.info[key], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize(("sets", "steps"), [(2, 8), (2, 11), (3, 11)])
def test_no_map_set_of_enlive_follows_the_rounding(golden, sets, steps):
    """With equal starting images only rounding told the sets apart: the second moved by 1e-2."""
    k, mask = golden[:2]
    kw = {"mask": mask, "sets": sets, "newton_steps": steps}
    a = solvers.solve("enlive", k, **kw)
    b = solvers.solve("enlive", k * complex(0.6, 0.8), **kw)
    assert a.image.shape == (sets, *k.shape[-2:])
    assert a.outputs["maps"].shape == (sets, *k.shape)
    moved = [scaled_error(y.abs(), x.abs()) for x, y in zip(a.image, b.image, strict=True)]
    size = [float(x.abs().norm()) for x in a.image]
    print(f"enlive {sets} sets {steps} steps: moved {moved}, sizes {size}")
    assert all(m < 2e-4 for m in moved) and all(n > 1e-2 * size[0] for n in size)
    for scale in (1e-6, 1e6):
        s = solvers.solve("enlive", k * scale, **kw).image / scale
        assert scaled_error(s, a.image) < 1e-4
    with pytest.raises(ValueError, match="sets must be 2 or 3"):
        solvers.solve("enlive", k, mask=mask, sets=4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_enlive_cuda_matches_the_host(slice_of):
    k, mask = slice_of
    data = torch.stack([k, (0.3 - 0.8j) * k.flip(-1)])
    host = solvers.solve("enlive", data, mask=mask)
    dev = solvers.solve("enlive", data.cuda(), mask=mask.cuda())
    err = scaled_error(dev.image.cpu(), host.image)
    print(f"enlive: CUDA against the host {err:.2e}")
    assert err < 1e-4


def polynomial_problem(h=48, w=40):
    """Coil images of a smooth object under maps that are quadratics, fully sampled."""
    y, x = torch.meshgrid(torch.linspace(-1, 1, h), torch.linspace(-1, 1, w), indexing="ij")
    maps = torch.stack([1 + 0.5 * x, 1 - 0.5 * x, 1 + 0.4j * y, 0.8 - 0.3 * x * y + 0.2j * y * y])
    truth = torch.exp(-3 * (x**2 + y**2)) + 0.5 * ((x - 0.2) ** 2 + y**2 < 0.1).float()
    coils = (maps * truth).to(torch.complex64)
    return fft2c(coils), coils


def test_jsense_recovers_polynomial_maps_from_full_sampling():
    k, coils = polynomial_problem()
    mask = torch.ones(1, k.shape[-1])
    r = solvers.solve("jsense", k, mask=mask, poly_order=2, centre=12, outer_iterations=30)
    got = r.outputs["maps"] * r.image
    print(
        f"jsense coil images {rel(got, coils):.2e}, residual {float(r.info['data_residual']):.2e}"
    )
    assert rel(got, coils) < 2e-3 and float(r.info["data_residual"]) < 2e-3
    for scale in (1e-6, 1e6):
        s = solvers.solve(
            "jsense", k * scale, mask=mask, poly_order=2, centre=12, outer_iterations=30
        )
        assert rel(s.outputs["maps"] * s.image / scale, got) < 1e-4
    with pytest.raises(ValueError, match="poly_order must be at most 8"):
        solvers.solve("jsense", k, mask=mask, poly_order=9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_jsense_cuda_matches_the_host(slice_of):
    k, mask = slice_of
    for data in (k, torch.stack([k, (0.3 - 0.8j) * k.flip(-1)])):
        host = solvers.solve("jsense", data, mask=mask)
        dev = solvers.solve("jsense", data.cuda(), mask=mask.cuda())
        err = scaled_error(dev.image.cpu(), host.image)
        print(f"jsense {tuple(data.shape)}: CUDA against the host {err:.2e}")
        assert err < 1e-3
        torch.testing.assert_close(
            dev.info["data_residual"].cpu(), host.info["data_residual"], rtol=1e-3, atol=1e-6
        )


def interleaved(k, accel=4, centre=24, frames=4):
    """``frames`` of one slice, each with every ``accel``-th line from its own offset."""
    w = k.shape[-1]
    mask = torch.zeros(frames, 1, 1, w)
    for t in range(frames):
        mask[t, ..., t % accel :: accel] = 1
    mask[..., (w - centre) // 2 : (w + centre) // 2] = 1
    return k[None] * mask, mask


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_nlinv_temporal_cuda_matches_the_host(slice_of):
    data, mask = interleaved(slice_of[0])
    host = solvers.solve("nlinv_temporal", data, mask=mask)
    dev = solvers.solve("nlinv_temporal", data.cuda(), mask=mask.cuda())
    err = scaled_error(dev.image.cpu(), host.image)
    print(f"nlinv_temporal: CUDA against the host {err:.2e}")
    assert err < 5e-5


def test_nlinv_temporal_beats_frame_by_frame_on_a_static_series():
    k = m4raw()[0][0]
    data, mask = interleaved(k)
    full = fft2c(k, inverse=True).abs().square().sum(0).sqrt()
    r = solvers.solve("nlinv_temporal", data, mask=mask)
    assert r.image.shape == (4, *full.shape) and r.outputs["maps"].shape == data.shape
    assert r.status() == ["max_iter"]
    alone = solvers.solve("nlinv_temporal", data, mask=mask, temporal_damping=0).image
    held = [magnitude_error(f, full) for f in r.image]
    free = [magnitude_error(f, full) for f in alone]
    print(f"nlinv_temporal per frame {held}; frame by frame {free}")
    assert abs(held[0] - free[0]) < 1e-6 and all(
        h < f for h, f in zip(held[1:], free[1:], strict=True)
    )
    for t in (0, 3):
        single = solvers.solve("nlinv", data[t], mask=mask[t]).image
        assert magnitude_error(alone[t], single) < 2e-2
    for scale in (1e-6, 1e6):
        scaled = solvers.solve("nlinv_temporal", data * scale, mask=mask).image / scale
        assert scaled_error(scaled, r.image) < 1e-5


def test_nlinv_temporal_takes_each_frame_s_mask():
    k = m4raw()[0][0][:, 96:160, 96:160].contiguous()
    data, mask = interleaved(k, accel=3, centre=12, frames=3)
    assert len({tuple(m.flatten().tolist()) for m in mask}) == 3
    # Frames of one norm, so that the series' scale is each frame's own.
    data = data / torch.linalg.vector_norm(data, dim=(1, 2, 3), keepdim=True)
    for device in ["cpu"] + ["cuda"] * torch.cuda.is_available():
        d, m = data.to(device), mask.to(device)
        series = solvers.solve("nlinv_temporal", d, mask=m, temporal_damping=0).image
        for t in range(3):
            alone = solvers.solve("nlinv", d[t], mask=m[t]).image
            assert rel(series[t].cpu(), alone.cpu()) < 1e-4, (device, t)
            other = solvers.solve("nlinv", d[t], mask=m[(t + 1) % 3]).image
            assert rel(series[t].cpu(), other.cpu()) > 1e-2, (device, t)


def test_nlinv_temporal_items_and_refusals():
    k = m4raw()[0][0][:, 96:160, 96:160].contiguous()
    data, mask = interleaved(k, accel=2, centre=12, frames=3)
    both = torch.stack([data, data.flip(-1)])
    mask = mask[None]
    together = solvers.solve("nlinv_temporal", both, mask=mask).image
    for i in range(2):
        alone = solvers.solve("nlinv_temporal", both[i], mask=mask[0]).image
        assert scaled_error(together[i], alone) < 1e-6
    if torch.cuda.is_available():
        dev = solvers.solve("nlinv_temporal", both.cuda(), mask=mask.cuda()).image
        err = scaled_error(dev.cpu(), together)
        print(f"nlinv_temporal: CUDA against the host {err:.2e}")
        assert err < 5e-5
    with pytest.raises(ValueError, match="requires mask"):
        solvers.solve("nlinv_temporal", data)
    with pytest.raises(ValueError, match="temporal_damping"):
        solvers.solve("nlinv_temporal", data, mask=mask[0], temporal_damping=-1)
    with pytest.raises(ValueError, match="frame"):
        solvers.solve("nlinv_temporal", k, mask=mask[0, 0])
